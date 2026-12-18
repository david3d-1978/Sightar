"""Compare cuBLASLt heuristic candidates with the installed torch path."""

import sys
from pathlib import Path
import torch
import torch.nn.functional as F
import triton

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from realita_nvfp4.lt_plan import Plan
from realita_nvfp4.fast_kernels import smooth_h16_quantize_nvfp4_swizzled as pack
from realita_nvfp4.svdquant_linear import _scaling_consts


def check(m, k, n, kind):
    def rand(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    x = rand(m, k)
    w = rand(n, k)
    src = None
    beta = 0.0
    fp4 = kind == "fp4"
    plan = Plan(m, k, n, x.device, fp4)
    if fp4:
        recipe, swizzle = _scaling_consts()
        inv = torch.ones(k, dtype=x.dtype, device=x.device)
        w, ws = pack(w, inv)
        x, xs = pack(x, inv)
        plan.bind(ws, xs)

        def ref():
            return F.scaled_mm(
                x,
                w.t(),
                scale_a=xs,
                scale_recipe_a=recipe,
                scale_b=ws,
                scale_recipe_b=recipe,
                swizzle_a=swizzle,
                swizzle_b=swizzle,
                output_dtype=torch.bfloat16,
            )
    elif kind == "down":

        def ref():
            return x @ w.t()
    else:
        src = rand(m, n)
        beta = 0.000173281

        def ref():
            return torch.addmm(src, x, w.t(), beta=beta)

    expected = ref()
    out = torch.empty_like(expected)

    def bench(fn):
        return round(
            triton.testing.do_bench(fn, warmup=8, rep=25, return_mode="median") * 1000,
            2,
        )

    native = bench(ref)
    times = []
    bad = []
    for i in plan.candidates():

        def run():
            return plan.run(i, w, x, out, src, beta)

        try:
            run()
        except RuntimeError as ex:
            print("skipping", i, ex)
            continue
        if torch.equal(out, expected):
            times.append((bench(run), i))
        else:
            bad.append((i, (out != expected).sum().item()))
    print(
        kind,
        m,
        k,
        n,
        "native",
        native,
        "best",
        sorted(times)[:4],
        "diff",
        bad[:3],
        flush=True,
    )


if __name__ == "__main__":
    torch.manual_seed(42)
    for m in (1258, 1256):
        for k, n in ((5376, 28672), (5376, 21504), (14336, 5376), (7168, 5376)):
            check(m, k, n, "fp4")
            if n != 21504:
                check(m, k, 32, "down")
            if k != 7168:
                check(m, 32, n, "up")
