# NVFP4 alignment verification on torch 2.11+cu130 / RTX 5090 sm_120.
# A: oracle-vs-scaled_mm numerics with official bf16 DiT ground truth.
# B: vidu triton activation kernel vs pure-pytorch oracle consistency.
import _bootstrap
import sys
import torch
import torch.nn.functional as F

sys.path.insert(0, str(_bootstrap.ROOT / "services/video"))
from vidu_s3_nvfp4.quant_backends import (
    nvfp4_quantize_ref,
    quantize_nvfp4_swizzled,
    swizzle_32_4_4,
    _global_scale,
    _nvfp4_blocks_ref,
)
from safetensors import safe_open

SHARD1 = str(_bootstrap.ROOT / "checkpoints/official-shard1/diffusion_pytorch_model-00001-of-00014.safetensors")

E2M1_TABLE = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64)


def unpack_fp4(packed_u8):
    """[N, K/2] uint8 -> [N, K] float64 magnitudes with sign, low nibble = even col."""
    lo = (packed_u8 & 0x0F).to(torch.int32)
    hi = (packed_u8 >> 4).to(torch.int32)
    n, half = packed_u8.shape
    out = torch.empty((n, half * 2), dtype=torch.float64)
    for idx, codes in ((0, lo), (1, hi)):
        mag = E2M1_TABLE[codes & 0x7].reshape(n, half)
        sign = torch.where((codes & 0x8) != 0, -1.0, 1.0)
        out[:, idx::2] = mag * sign
    return out


def dequant_nvfp4(packed, blockscales, global_scale):
    w = unpack_fp4(packed.view(torch.uint8).cpu())
    bs = blockscales.float().cpu().to(torch.float64)
    return w * bs.repeat_interleave(16, dim=1) * global_scale.float().cpu().item()


def relerr(a, b):
    a, b = a.to(torch.float64), b.to(torch.float64)
    return ((a - b).norm() / b.norm()).item()


def scaled_mm_fp4(x_fp4, x_blocks, x_global, w_fp4, w_blocks, w_global):
    recipe, swizzle = F.ScalingType.BlockWise1x16, F.SwizzleType.SWIZZLE_32_4_4
    out = F.scaled_mm(
        x_fp4, w_fp4.t(),
        scale_a=x_blocks, scale_recipe_a=recipe,
        scale_b=w_blocks, scale_recipe_b=recipe,
        swizzle_a=swizzle, swizzle_b=swizzle,
        output_dtype=torch.bfloat16,
    )
    return out.float() * (x_global * w_global)


def main():
    torch.manual_seed(0)
    dev = torch.device('cuda')
    print(f'device: {torch.cuda.get_device_name(0)} cap {torch.cuda.get_device_capability(0)}')

    print('== Test A: DiT bf16 ground-truth numerics ==')
    of = safe_open(SHARD1, framework='pt')
    w_bf16 = of.get_tensor('transformer_blocks.0.attn.to_q.weight')  # [7168, 5376]
    print('weight:', tuple(w_bf16.shape), w_bf16.dtype)

    # heavy-tailed activation: mostly small, few large outliers (DiT-like)
    m = 256
    x = torch.randn(m, w_bf16.shape[1], dtype=torch.bfloat16)
    mask = torch.rand_like(x.float()) < 0.01
    x = torch.where(mask, x * 30.0, x).to(dev)
    w = w_bf16.to(dev)

    ref = (x.float() @ w.float().t())

    # quantize weight with pure oracle on CPU tiles (same as Nvfp4Linear.from_int8)
    w_cpu = w_bf16.float().cpu()
    wg = _global_scale(w_cpu)
    n, k = w_cpu.shape
    packed = torch.empty((n, k // 2), dtype=torch.uint8)
    blocks = torch.empty((n, k // 16), dtype=torch.float8_e4m3fn)
    for start in range(0, n, 256):
        rows = slice(start, start + 256)
        packed[rows], blocks[rows] = _nvfp4_blocks_ref(w_cpu[rows], wg)
    w_fp4 = packed.to(dev).view(torch.float4_e2m1fn_x2)
    w_sw = swizzle_32_4_4(blocks).to(dev)

    # weight-only reconstruction error
    w_deq = dequant_nvfp4(packed, blocks, wg)
    print(f'weight-only dequant relerr: {relerr(w_deq, w_cpu):.4%}')

    # activation quant (oracle) + scaled_mm
    xa_fp4, xa_sw, xa_g = nvfp4_quantize_ref(x.float().cpu())
    xa_fp4, xa_sw = xa_fp4.to(dev), xa_sw.to(dev)
    out_fp4 = scaled_mm_fp4(xa_fp4, xa_sw, xa_g.cpu(), w_fp4, w_sw, wg.cpu())
    print(f'end-to-end fp4 matmul relerr vs fp32 ref: {relerr(out_fp4.cpu(), ref.cpu()):.4%}')

    # bf16 rounding baseline for calibration
    ref_bf16 = (x @ w.t()).float()
    print(f'baseline bf16 matmul relerr vs fp32 ref: {relerr(ref_bf16.cpu(), ref.cpu()):.4%}')

    print('== Test B: triton activation kernel vs oracle ==')
    try:
        t_fp4, t_sw, t_g = quantize_nvfp4_swizzled(x)
        o_fp4, o_sw, o_g = nvfp4_quantize_ref(x.float().cpu())
        same_packed = (t_fp4.view(torch.uint8).cpu() == o_fp4.view(torch.uint8)).float().mean().item()
        # swizzled layouts: compare dequantized mats instead of raw bytes
        t_out = scaled_mm_fp4(t_fp4, t_sw, t_g.cpu(), w_fp4, w_sw, wg.cpu())
        print(f'triton-vs-oracle packed-byte agreement: {same_packed:.4%}')
        print(f'triton-path end-to-end relerr vs fp32 ref: {relerr(t_out.cpu(), ref.cpu()):.4%}')
        print(f'triton vs oracle output relerr: {relerr(t_out.cpu(), out_fp4.cpu()):.4%}')
    except Exception as e:
        print('triton kernel FAILED:', type(e).__name__, e)

    print('== smoke: non-divisible padding path (M=100) ==')
    x2 = torch.randn(100, w_bf16.shape[1], dtype=torch.bfloat16, device=dev)
    xa2_fp4, xa2_sw, xa2_g = nvfp4_quantize_ref(x2.float().cpu())
    out2 = scaled_mm_fp4(xa2_fp4.to(dev), xa2_sw.to(dev), xa2_g.cpu(), w_fp4, w_sw, wg.cpu())
    ref2 = x2.float() @ w.float().t()
    print(f'M=100 end-to-end relerr: {relerr(out2.cpu(), ref2.cpu()):.4%}')


if __name__ == '__main__':
    main()
