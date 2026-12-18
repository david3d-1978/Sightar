"""Compare cached dynamic K against native mean and Sage K bytes."""

import sys
from pathlib import Path
import torch
import triton

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from realita_nvfp4.k_mean import mean, ROWS, WIDTH
from sageattention.quant import _fused


def check(n, m):
    k = torch.randn(1, n, 56, 128, device="cuda", dtype=torch.bfloat16)
    cache = torch.empty((ROWS, WIDTH), device="cuda")

    def quant(center):
        q = torch.empty_like(k, dtype=torch.int8)
        s = torch.empty((1, 56, triton.cdiv(n, 64)), device=k.device)
        _fused.quant_per_block_int8_fuse_sub_mean_cuda(k, center, q, s, 64, 0)
        return q, s

    for hit in (False, True, True):
        k[:, n - m :].normal_()
        k[:, n - m :].mul_(torch.randn(1, m, 1, 1, device=k.device).mul_(3).exp_())
        ref = k.mean(1, True, dtype=torch.float32)
        actual = mean(k, n - m, cache, hit, torch.float32)
        print(n, hit, "fp32 differences", int((ref != actual).sum()))
        assert torch.equal(actual, ref)
        native = quant(k.mean(1))
        test = quant(mean(k, n - m, cache, hit).squeeze(1))
        assert all(torch.equal(a, b) for a, b in zip(native, test))
    print(
        "native,fill,hit ms",
        *[
            triton.testing.do_bench(fn)
            for fn in (
                lambda: k.mean(1, True),
                lambda: mean(k, n - m, cache, False),
                lambda: mean(k, n - m, cache, True),
            )
        ],
    )


if __name__ == "__main__":
    torch.manual_seed(42)
    for n, m in [(5237, 1258), (5235, 1256), (5128, 1256), (3979, 1258), (2400, 1258)]:
        check(n, m)
