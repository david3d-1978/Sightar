# Verify ComfyUI TE nvfp4_awq weights against official bf16 TE shard 1.
# Discriminates fp4 nibble order, scale semantics; q_proj layer0 has no AWQ
# pre_quant_scale so it can be compared directly against ground truth.
import _bootstrap
import sys
import torch
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, str(_bootstrap.ROOT / "services/video"))
from vidu_s3_nvfp4.quant_backends import swizzle_32_4_4, nvfp4_quantize_ref

COMFY = r'C:\ComfyUI_Data\models\text_encoders\qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors'
OFFICIAL = str(_bootstrap.ROOT / "checkpoints/official-te-shard1/model-00001-of-00014.safetensors")

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64)


def unpack(packed_u8, swap):
    lo = (packed_u8 & 0x0F).long()
    hi = (packed_u8 >> 4).long()
    if swap:
        lo, hi = hi, lo
    n, half = packed_u8.shape
    out = torch.empty((n, half * 2), dtype=torch.float64)
    for idx, codes in ((0, lo), (1, hi)):
        mag = E2M1[codes & 0x7].reshape(n, half)
        sign = torch.where((codes & 0x8) != 0, -1.0, 1.0)
        out[:, idx::2] = mag * sign
    return out


def relerr(a, b):
    return ((a.to(torch.float64) - b.to(torch.float64)).norm() / b.to(torch.float64).norm()).item()


def main():
    cf = safe_open(COMFY, framework='pt')
    of = safe_open(OFFICIAL, framework='pt')

    print('== TE nvfp4 format verification (layer 0 q_proj, no AWQ scale) ==')
    stem = 'model.layers.0.self_attn.q_proj'
    packed = cf.get_tensor(stem + '.weight')          # U8 [8192, 2560]
    bs = cf.get_tensor(stem + '.weight_scale')        # F8E4M3 [8192, 320]
    g = cf.get_tensor(stem + '.weight_scale_2')       # F32 scalar
    print('packed', tuple(packed.shape), packed.dtype, '| scales', tuple(bs.shape), bs.dtype, '| global', g.item())

    official_key = 'model.language_model.layers.0.self_attn.q_proj.weight'
    w_ref = of.get_tensor(official_key).to(torch.float64)  # [8192, 5120]
    print('official', tuple(w_ref.shape), w_ref.dtype)

    bsd = bs.float().to(torch.float64)  # [8192, 320]
    bs_full = bsd.repeat_interleave(16, dim=1)  # [8192, 5120]
    print('bs_full shape vs official:', tuple(bs_full.shape), tuple(w_ref.shape))

    for label, swap in [('low-nibble-even (vidu layout)', False), ('swapped nibbles', True)]:
        w = unpack(packed.view(torch.uint8), swap) * bs_full * g.double().item()
        print(f'   {label}: relerr vs official bf16 = {relerr(w, w_ref):.4%}')

    # winner detailed stats
    w = unpack(packed.view(torch.uint8), False) * bs_full * g.double().item()
    err = (w - w_ref).abs() / (w_ref.abs() + 1e-6)
    print(f'elementwise relerr: median {err.median():.4%} p90 {err.quantile(0.9):.4%}')

    # mechanics: run the comfy weight through scaled_mm vs fp64 dequant matmul
    print('== scaled_mm mechanics with comfy weight ==')
    dev = torch.device('cuda')
    torch.manual_seed(0)
    x = torch.randn(64, 5120, dtype=torch.bfloat16, device=dev)
    w_fp4 = packed.to(dev).view(torch.float4_e2m1fn_x2)
    w_sw = swizzle_32_4_4(bs).to(dev)
    xa_fp4, xa_sw, xa_g = nvfp4_quantize_ref(x.float().cpu())
    recipe, swz = F.ScalingType.BlockWise1x16, F.SwizzleType.SWIZZLE_32_4_4
    out = F.scaled_mm(
        xa_fp4.to(dev), w_fp4.t(),
        scale_a=xa_sw.to(dev), scale_recipe_a=recipe,
        scale_b=w_sw, scale_recipe_b=recipe,
        swizzle_a=swz, swizzle_b=swz, output_dtype=torch.bfloat16,
    ).float() * (xa_g * g.cpu())
    # fp64 reference: dequantized comfy weight @ dequantized-ish activation
    x_deq = x.double()
    ref = x_deq @ w.t()
    print(f'scaled_mm(comfy weight) vs fp64-dequant matmul relerr: {relerr(out.cpu(), ref.cpu()):.4%}')
    print('(includes activation fp4 error; small => mechanics correct)')

    # official-weight comparison for the same input (quality context)
    ref_official = x_deq @ w_ref.t()
    print(f'scaled_mm(comfy weight) vs fp64 official-weight matmul: {relerr(out.cpu(), ref_official.cpu()):.4%}')


if __name__ == '__main__':
    main()
