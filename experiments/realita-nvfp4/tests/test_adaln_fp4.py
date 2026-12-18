"""Check the BF16 LoRA input and the active NVFP4 bytes independently."""
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from realita_nvfp4.fast_kernels import (
    fused_adaln_residual_inplace, fused_adaln_rmsnorm, smooth_h16_quantize_nvfp4_swizzled,
)


class CaptureProjection:
    hadamard16 = True
    out_features = 1

    def __init__(self, inv_smooth):
        self.inv_smooth = inv_smooth

    def forward_prequant(self, act, packed, scales, shape, dtype):
        return act, packed, scales


def check(rows):
    d = 5376

    def rand(*shape):
        return torch.randn(shape, device='cuda', dtype=torch.bfloat16)

    def active_scales(scales):
        # SWIZZLE_32_4_4 pads to 128 rows. Padding is never read by the GEMM.
        tiles = scales.view(torch.uint8).view(-1, d // 64, 32, 4, 4)
        return tiles.permute(0, 3, 2, 1, 4).reshape(-1, d // 16)[:rows]

    projection = CaptureProjection(rand(d))
    shift, scale, *_ = rand(6, 6*d).chunk(6, -1)
    args = rand(rows, d), rand(d), shift, scale, torch.arange(rows, device='cuda') % 6
    act = fused_adaln_rmsnorm(*args)
    packed, scales = smooth_h16_quantize_nvfp4_swizzled(act, projection.inv_smooth)
    actual, q, sc = fused_adaln_rmsnorm(*args, projection=projection)
    assert torch.equal(actual, act)
    assert torch.equal(q.view(torch.uint8), packed.view(torch.uint8))
    assert torch.equal(active_scales(sc), active_scales(scales))
    x = args[0].clone()
    y = rand(rows, d)
    gate = rand(6, 6*d).chunk(6, -1)[-1]
    fused_adaln_residual_inplace(args[0], y, gate, args[-1])
    ref, packed, scales = fused_adaln_rmsnorm(*args, projection=projection)
    actual, q, sc = fused_adaln_rmsnorm(x, *args[1:], projection=projection, residual=(y, gate))
    assert torch.equal(x, args[0]) and torch.equal(actual, ref)
    assert torch.equal(q.view(torch.uint8), packed.view(torch.uint8))
    assert torch.equal(active_scales(sc), active_scales(scales))
    print(f'{rows} rows passed')


if __name__ == '__main__':
    torch.manual_seed(31)
    for rows in (17, 1258):
        check(rows)
