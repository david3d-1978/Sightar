# M1 parity test: comfy-converted block 0 vs official bf16 block 0.
# Validates convrot unrotation + qkv fusion + swiglu order end-to-end,
# and quantifies curve-form adaLN approximation error in isolation.
import sys
import torch

import _bootstrap  # noqa: F401
from realita_nvfp4.dit import (
    DiTBlock, AdalnProj, TimeEmbedderMLP, CurveTimeEmbed, build_adaln_indices,
)
from realita_nvfp4.comfy_loader import (
    COMFY_DIT, load_comfy_block, load_curve_table,
    load_official_block, load_official_time_embedder,
)

SHARD1 = str(_bootstrap.ROOT / "checkpoints/official-shard1/diffusion_pytorch_model-00001-of-00014.safetensors")
HIDDEN = 5376


def relerr(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


def fill_linear(linear, weight, bias=None):
    linear.weight = torch.nn.Parameter(weight)
    if bias is not None:
        linear.bias = torch.nn.Parameter(bias)
    return linear


def build_block(sd, device):
    block = DiTBlock().to(device, torch.float32)
    block.norm1_weight = torch.nn.Parameter(sd['norm1_weight'])
    block.norm2_weight = torch.nn.Parameter(sd['norm2_weight'])
    fill_linear(block.attn.qkv_proj, sd['qkv_proj.weight'])
    fill_linear(block.attn.out_proj, sd['out_proj.weight'])
    block.attn.q_norm.weight = torch.nn.Parameter(sd['q_norm.weight'])
    block.attn.k_norm.weight = torch.nn.Parameter(sd['k_norm.weight'])
    fill_linear(block.mlp.fc1, sd['fc1.weight'])
    fill_linear(block.mlp.fc2, sd['fc2.weight'])
    return block.eval()


def main():
    torch.manual_seed(0)
    dev = torch.device('cuda')

    print('loading official block 0 (bf16 exact) ...')
    off_sd = load_official_block(SHARD1, 0, dev, torch.float32)
    print('loading comfy block 0 (int8 dequant+unrotate) ...')
    com_sd = load_comfy_block(COMFY_DIT, 0, dev, torch.float32)

    # ---- weight-level sanity: relerr per matrix (int8 noise expected) ----
    print('== weight-level relerr (int8 noise floor ~1%) ==')
    for name in ('qkv_proj.weight', 'out_proj.weight', 'fc1.weight', 'fc2.weight'):
        print(f'  {name}: {relerr(com_sd[name], off_sd[name]):.4%}')

    # ---- adaLN modulation comparison ----
    print('== adaLN modulation comparison ==')
    tvals = torch.tensor([1.0, 0.5, 0.999], device=dev)  # incl. reference-noise t
    # official full path
    te_sd = load_official_time_embedder(SHARD1, dev)
    mlp = TimeEmbedderMLP().to(dev, torch.float32)
    fill_linear(mlp.linear_1, te_sd['linear_1.weight'], te_sd['linear_1.bias'])
    fill_linear(mlp.linear_2, te_sd['linear_2.weight'], te_sd['linear_2.bias'])
    mlp = mlp.eval()
    with torch.no_grad():
        temb_official = mlp(tvals)  # [3, 2688]
    adaln_official = AdalnProj(2688, HIDDEN, apply_silu=True).to(dev, torch.float32)
    fill_linear(adaln_official.linear, off_sd['adaln_proj.linear.weight'], off_sd['adaln_proj.linear.bias'])
    adaln_official = adaln_official.eval()

    # comfy curve path
    table = load_curve_table(COMFY_DIT, dev)
    curve = CurveTimeEmbed(table)
    with torch.no_grad():
        temb_curve = curve(tvals)  # [3, 8]
    print('temb shapes:', tuple(temb_official.shape), tuple(temb_curve.shape))
    adaln_curve = AdalnProj(8, HIDDEN, apply_silu=False).to(dev, torch.float32)
    fill_linear(adaln_curve.linear, com_sd['adaln_proj.linear.weight'], com_sd['adaln_proj.linear.bias'])
    adaln_curve = adaln_curve.eval()

    with torch.no_grad():
        out_official = adaln_official(temb_official)
        out_curve = adaln_curve(temb_curve)
    names = ['shift_msa', 'scale_msa', 'gate_msa', 'shift_mlp', 'scale_mlp', 'gate_mlp']
    print('curve-form approximation error per modulation param:')
    for n, a, b in zip(names, out_curve, out_official):
        print(f'  {n}: {relerr(a, b):.4%}')

    # ---- full block forward parity ----
    print('== block forward parity ==')
    block_official = build_block(off_sd, dev)
    block_comfy = build_block(com_sd, dev)

    S = 96
    x = torch.randn(S, HIDDEN, device=dev, dtype=torch.float32)
    token_tags = torch.tensor([0, 1, 2] * 32, device=dev)  # mixed modalities
    timestep_indices = torch.arange(S, device=dev) % 3  # spread over 3 timesteps
    adaln_indices = build_adaln_indices(timestep_indices, token_tags)

    with torch.no_grad():
        y_official = block_official(x, out_official, adaln_indices)
        y_comfy = block_comfy(x, out_curve, adaln_indices)
    err = relerr(y_comfy, y_official)
    print(f'block output relerr: {err:.4%}')
    print('PASS' if err < 0.05 else 'FAIL', '(threshold 5%: int8 ~1% + curve approx)')


if __name__ == '__main__':
    main()
