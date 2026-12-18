"""Optional Windows cuBLASLt plan for the four fixed H3 NVFP4 shapes."""

import ctypes as C
from pathlib import Path
import torch

P, Int, S, L = C.c_void_p, C.c_int, C.c_size_t, C.c_int64
Algo = C.c_uint64 * 8


class Result(C.Structure):
    _fields_ = [
        ("algo", Algo),
        ("workspace", S),
        ("status", Int),
        ("waves", C.c_float),
        ("reserved", Int * 4),
    ]


def _api():
    lib = C.CDLL(str(Path(torch.__file__).parent / "lib" / "cublasLt64_13.dll"))
    for name, signature in {
        "Create": [P],
        "Destroy": [P],
        "MatmulDescCreate": [P, Int, Int],
        "MatmulDescDestroy": [P],
        "MatmulDescSetAttribute": [P, Int, P, S],
        "MatrixLayoutCreate": [P, Int, L, L, L],
        "MatrixLayoutDestroy": [P],
        "MatmulPreferenceCreate": [P],
        "MatmulPreferenceDestroy": [P],
        "MatmulPreferenceSetAttribute": [P, Int, P, S],
        "MatmulAlgoGetHeuristic": [P, P, P, P, P, P, P, Int, P, P],
        "Matmul": [P] * 14 + [S, P],
    }.items():
        fn = getattr(lib, "cublasLt" + name)
        fn.argtypes = signature
        fn.restype = Int
    return lib


def _check(code):
    if code:
        raise RuntimeError(f"cuBLASLt status {code}")


class Plan:
    def __init__(self, m, k, n, device, fp4=True):
        self.m, self.k, self.n, self.fp4 = m, k, n, fp4
        self.lib = lib = _api()
        self.handles = []

        def make(kind, *args):
            h = P()
            _check(getattr(lib, "cublasLt" + kind + "Create")(C.byref(h), *args))
            self.handles.append((getattr(lib, "cublasLt" + kind + "Destroy"), h))
            return h

        self.handle = make("")
        self.op = make("MatmulDesc", 68, 0)  # CUBLAS_COMPUTE_32F and CUDA_R_32F
        self.set(3, Int(1))  # transpose A (weights)
        if fp4:
            self.set(31, Int(1))  # VEC16_UE4M3
            self.set(32, Int(1))
        dtype = 33 if fp4 else 14  # CUDA_R_4F_E2M1 / CUDA_R_16BF
        self.a = make("MatrixLayout", dtype, k, n, k)
        self.b = make("MatrixLayout", dtype, k, m, k)
        self.c = make("MatrixLayout", 14, n, m, n)
        self.pref = make("MatmulPreference")
        self.workspace = torch.empty(32 << 20, dtype=torch.uint8, device=device)
        _check(
            lib.cublasLtMatmulPreferenceSetAttribute(
                self.pref, 1, C.byref(S(self.workspace.numel())), C.sizeof(S)
            )
        )
        self.alpha = C.c_float(1.0)
        self.results = (Result * 16)()

    def __del__(self):
        for fn, h in reversed(getattr(self, "handles", ())):
            fn(h)

    def set(self, attr, value):
        _check(
            self.lib.cublasLtMatmulDescSetAttribute(
                self.op, attr, C.byref(value), C.sizeof(value)
            )
        )

    def bind(self, ws, xs):
        if self.fp4:
            self.set(17, P(ws.data_ptr()))
            self.set(18, P(xs.data_ptr()))

    def candidates(self):
        count = Int()
        _check(
            self.lib.cublasLtMatmulAlgoGetHeuristic(
                self.handle,
                self.op,
                self.a,
                self.b,
                self.c,
                self.c,
                self.pref,
                16,
                self.results,
                C.byref(count),
            )
        )
        return [
            i
            for i in range(count.value)
            if self.results[i].status == 0
            and self.results[i].workspace <= self.workspace.numel()
        ]

    def run(self, index, w, x, out, src=None, beta=0.0):
        # Column-major W^T X is the transpose of the requested row-major product.
        inp = out if src is None else src
        _check(
            self.lib.cublasLtMatmul(
                self.handle,
                self.op,
                C.byref(self.alpha),
                w.data_ptr(),
                self.a,
                x.data_ptr(),
                self.b,
                C.byref(C.c_float(beta)),
                inp.data_ptr(),
                self.c,
                out.data_ptr(),
                self.c,
                C.byref(self.results[index].algo),
                self.workspace.data_ptr(),
                self.workspace.numel(),
                torch.cuda.current_stream().cuda_stream,
            )
        )
        return out
