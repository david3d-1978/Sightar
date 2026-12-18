"""Benchmark the rank-32 up projection and SwiGLU on H3 shapes."""

from pathlib import Path
import sys
import torch
import triton

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from realita_nvfp4.fast_kernels import swiglu_smooth_h16_quantize_nvfp4_swizzled as pack


def check_rows(m):
    k = 14336

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    a = rand(m, 2 * k)
    work = torch.empty_like(a)
    mid = rand(m, 32)
    up = rand(2 * k, 32)
    inv = rand(k)
    gain = 0.000173281
    a.mul_(32768)

    def baseline():
        torch.addmm(a, mid, up.t(), beta=gain, out=work)
        return pack(work, inv)

    def active(x):
        return (
            x.view(torch.uint8)
            .view(-1, k // 64, 32, 4, 4)
            .permute(0, 3, 2, 1, 4)
            .reshape(-1, k // 16)[:m]
        )

    ref = baseline()

    def bench(fn):
        return round(
            triton.testing.do_bench(fn, warmup=12, rep=40, return_mode="median") * 1000,
            2,
        )

    print("rows", m, "base us", bench(baseline))
    for tile in (
        (32, 4, 4),
        (32, 8, 4),
        (64, 4, 4),
        (64, 8, 4),
        (64, 8, 8),
        (32, 8, 2),
        (16, 8, 2),
        (32, 4, 2),
        (64, 4, 2),
        (16, 16, 4),
    ):

        def run():
            return pack(a, inv, lora=(mid, up, gain), tile=tile)

        out = run()
        diff = [
            (x.view(torch.uint8) != y.view(torch.uint8)).sum().item()
            for x, y in zip(
                (ref[0], active(ref[1]), ref[2]), (out[0], active(out[1]), out[2])
            )
        ]
        print(tile, diff, bench(run))
        if any(diff):
            raise AssertionError("packed, scale or LoRA activation mismatch")


if __name__ == "__main__":
    torch.manual_seed(42)
    for m in (1258, 1256):
        check_rows(m)
