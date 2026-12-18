"""Continuation of the torch 2.11 SM120 BF16 NHD mean reduction."""

import torch
import triton
import triton.language as tl

# Reduce.cuh: 4 outputs per thread, 32 x 4 threads per CTA, 56 output
# tiles, ceil(170 * 12 / 56) = 37 partial reductions, four accumulators.
WIDTH = 7168
ROWS = 37 * 4 * 4


@triton.jit
def _partial(K, CACHE, PART, P, N, HIT: tl.constexpr):
    c = tl.program_id(1)
    d = tl.program_id(0) * 128 + tl.arange(0, 128)
    lane = tl.arange(0, 16)
    idx = (lane // 4 * 37 + c) * 4 + lane % 4
    off = idx[:, None] * 7168 + d[None, :]
    # Save only complete groups. The mixed boundary group always runs.
    if HIT:
        acc = tl.load(CACHE + off)
    else:
        acc = tl.full((16, 128), 0.0, tl.float32)
        for j in range(0, P // 592):
            acc += tl.load(K + off + j * 592 * 7168).to(tl.float32)
        tl.store(CACHE + off, acc)
    for j in range(P // 592, tl.cdiv(N, 592)):
        acc += tl.load(K + off + j * 592 * 7168, (idx + j * 592)[:, None] < N, 0.0).to(
            tl.float32
        )
    # Match vt0 left fold followed by the 4-way block_y_reduce butterfly.
    a, b = tl.split(tl.permute(tl.reshape(acc, (2, 2, 4, 128)), (0, 2, 3, 1)))
    a0, a2 = tl.split(tl.permute(a, (1, 2, 0)))
    a1, a3 = tl.split(tl.permute(b, (1, 2, 0)))
    z = ((a0 + a1) + a2) + a3
    lo, hi = tl.split(tl.permute(tl.reshape(z, (2, 2, 128)), (1, 2, 0)))
    u, v = tl.split(tl.trans(lo + hi))
    tl.store(PART + c * 7168 + d, u + v)


@triton.jit
def _finish(PART, OUT, FACTOR):
    d = tl.program_id(0) * 32 + tl.arange(0, 32)
    lane = tl.arange(0, 4)
    z = tl.full((4, 32), 0.0, tl.float32)
    for i in tl.static_range(10):
        c = 4 * i + lane
        z += tl.load(PART + c[:, None] * 7168 + d[None, :], c[:, None] < 37, 0.0)
    a, b = tl.split(tl.permute(tl.reshape(z, (2, 2, 32)), (1, 2, 0)))
    x, y = tl.split(tl.trans(a + b))
    tl.store(OUT + d, (x + y) * FACTOR)


def mean(k, prefix, cache, hit, dtype=torch.bfloat16):
    n = k.size(1)
    assert 2400 <= n <= 8192 and k.shape == (1, n, 56, 128) and k.is_contiguous()
    part = torch.empty((37, WIDTH), device=k.device, dtype=torch.float32)
    out = torch.empty((1, 1, 56, 128), device=k.device, dtype=dtype)
    _partial[(56, 37)](k, cache, part, prefix, n, hit)
    _finish[(224,)](part, out, 1.0 / n, num_warps=1)
    return out
