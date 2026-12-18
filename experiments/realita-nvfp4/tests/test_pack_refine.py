"""Check E2M1 rounding near every boundary and time actual H3 packers."""

import sys
from pathlib import Path
import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import realita_nvfp4.fast_kernels as f
from test_adaln_fp4 import CaptureProjection


@triton.jit
def _cases(X, Q, REFINE: tl.constexpr):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    x = tl.load(X + i)
    q, _ = f._pack_activation(x, 64, False, 1.0, REFINE)
    tl.store(Q + tl.program_id(0) * 512 + tl.arange(0, 512), tl.reshape(q, (512,)))


def edges():
    s = (
        torch.arange(127, dtype=torch.uint8, device="cuda")
        .view(torch.float8_e4m3fn)
        .float()
    )
    mid = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device="cuda")
    x = s[:, None] * mid
    tests = []
    for direction in [0.0, float("inf")]:
        v = x
        for _ in range(4):
            tests.append(
                torch.cat([v, -v, s[:, None] * 6, torch.zeros_like(s[:, None])], 1)
            )
            v = torch.nextafter(v, torch.full_like(v, direction))
    x = torch.cat(tests).flatten()
    x = torch.nn.functional.pad(x, (0, -x.numel() % 1024))

    def run(flag):
        out = torch.empty(x.numel() // 2, device=x.device, dtype=torch.uint8)
        _cases[(x.numel() // 1024,)](x, out, flag)
        return out

    assert torch.equal(run(False), run(True))
    print("E2M1 threshold neighbors passed")


def compare(fn, k):
    def run(flag):
        f.PACK_REFINE = flag
        return fn()

    a, b = run(False), run(True)

    def valid(x):
        x = x.view(torch.uint8)
        return (
            x.view(-1, k // 64, 32, 4, 4)
            .permute(0, 3, 2, 1, 4)
            .reshape(-1, k // 16)[:1258]
        )

    assert torch.equal(a[0].view(torch.uint8), b[0].view(torch.uint8))
    assert torch.equal(valid(a[1]), valid(b[1]))
    if len(a) == 3:
        assert torch.equal(a[2], b[2])
    times = []
    for flag in [False, True, True, False]:
        f.PACK_REFINE = flag
        times.append(round(1000 * triton.testing.do_bench(fn, return_mode="median"), 2))
    print(k, "exact, ABBA us", times)


if __name__ == "__main__":
    edges()
    torch.manual_seed(31)

    def rand(*s):
        return torch.randn(*s, device="cuda", dtype=torch.bfloat16)

    m = 1258
    a, b = rand(m, 7168), rand(7168)
    compare(lambda: f.smooth_h16_quantize_nvfp4_swizzled(a, b), 7168)
    a, b = rand(m, 28672), rand(14336)
    compare(lambda: f.swiglu_smooth_h16_quantize_nvfp4_swizzled(a, b), 14336)
    p = CaptureProjection(rand(5376))
    args = (
        rand(m, 5376),
        rand(5376),
        rand(6, 5376),
        rand(6, 5376),
        torch.arange(m, device="cuda") % 6,
    )

    def norm():
        x, q, s = f.fused_adaln_rmsnorm(*args, projection=p)
        return q, s, x

    compare(norm, 5376)
