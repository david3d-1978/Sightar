"""Compare INT8 dequantize + rotate against the combined H3 gather."""

from pathlib import Path
from statistics import median
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from realita_nvfp4.sage_layout import assemble
from realita_nvfp4.fast_kernels import apply_rotary_emb_inplace


def check(n, m):
    h, p = 56, n - m
    pad = (n + 63) // 64 * 64
    arena = torch.randint(-127, 128, (2 * p, h, 128), dtype=torch.int8, device="cuda")
    scales = torch.rand(16, h, 128, dtype=torch.float16, device="cuda") * 0.04
    r = torch.arange(p, dtype=torch.int32, device="cuda")
    rows = torch.stack((r, p + r, r % 8, 8 + r % 8), 1)
    k, v = torch.randn(1, m, 3, h, 128, dtype=torch.bfloat16, device="cuda").unbind(2)[
        1:
    ]
    wk = torch.empty(1, pad, h, 128, dtype=k.dtype, device="cuda")
    wv = torch.empty_like(wk)
    phase = torch.randn(n, 48, device="cuda").repeat(1, 2) * 10
    rope = phase.cos(), phase.sin()

    def run(fused):
        a, b = assemble(arena, scales, rows, k, v, wk, wv, rope if fused else None)
        if not fused:
            apply_rotary_emb_inplace(a, *rope)
        return a, b

    a, b = map(torch.clone, run(False))
    x, y = run(True)
    print(n, m, "different K", int((a != x).sum()), "V", int((b != y).sum()))
    assert torch.equal(a, x) and torch.equal(b, y)
    # Same history, new noisy tail. Refresh all V and only the current K.
    k.normal_()
    v.normal_()
    x, y = map(torch.clone, assemble(arena, scales, rows, k, v, wk, wv, rope, skip_k=p))
    a, b = run(False)
    assert torch.equal(a, x) and torch.equal(b, y)
    from sageattention.quant import _fused

    peak = torch.empty((h, 128), device=k.device, dtype=torch.float32)

    def pack(mode):
        _, vt = assemble(
            arena,
            scales,
            rows,
            k,
            v,
            wk,
            wv,
            rope,
            v_peak=None if mode == "native" else peak,
            hit=mode == "hit",
        )
        if mode == "hit":
            return vt
        vf = torch.empty_like(vt, dtype=torch.float8_e4m3fn)
        vs = torch.empty((1, h, 128), device=k.device, dtype=torch.float32)
        _fused.scale_fuse_quant_cuda(vt, vf, vs, n, 2.25, 0)
        return vf, vs

    pack("fill")
    for strength in (0.01, 1.0, 12.0):
        v.normal_().mul_(strength)
        ref, scale = pack("native")
        actual, merged = pack("hit")
        diff = (ref.view(torch.uint8) != actual.view(torch.uint8)).sum().item()
        print("dynamic V", strength, diff, "scale", (scale != merged).sum().item())
        assert not diff and torch.equal(scale, merged)
    import triton

    print(
        "assemble and pack ms",
        [
            (s, triton.testing.do_bench(lambda: pack(s)))
            for s in ("native", "fill", "hit")
        ],
    )
    times = {False: [], True: []}
    for fused in [False, True, True, False] * 3:
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        for _ in range(80):
            run(fused)
        end.record()
        end.synchronize()
        times[fused].append(start.elapsed_time(end) / 80)
    print("ms", median(times[False]), median(times[True]))


if __name__ == "__main__":
    torch.manual_seed(42)
    for n, m in [(5237, 1258), (5128, 1256), (2256, 1258)]:
        check(n, m)
