"""Clean KV reduction parity on strided H3 inputs including partial tiles."""
from pathlib import Path
import sys
from unittest.mock import patch

import torch
import triton

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from realita_nvfp4 import fast_kernels as kernels


def check(m):
    qkv = torch.randn(1, m, 3, 56, 128, device="cuda", dtype=torch.bfloat16)
    x = qkv[:, :, 1]
    x[:, :, :, 0] = 0
    x[:, -1, :, 1] = 100
    q = torch.empty_like(x, dtype=torch.int8, memory_format=torch.contiguous_format)
    scale = torch.empty((1, 1, 56, 128), device="cuda", dtype=torch.float16)
    times = []

    def run():
        kernels.quantize_kv_per_channel_into(x, q, scale)

    with patch.object(kernels, "SPLIT_KV", False):
        run()
        q0, s0 = q.clone(), scale.clone()
        times.append(triton.testing.do_bench(run))
    with patch.object(kernels, "SPLIT_KV", True):
        run()
        assert torch.equal(q0, q) and torch.equal(s0, scale)
        times.append(triton.testing.do_bench(run))
    print(m, "exact, ms", times)


if __name__ == "__main__":
    torch.manual_seed(42)
    for rows in (1024, 1256, 1258, 2048):
        check(rows)
