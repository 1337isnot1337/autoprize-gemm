"""Compare recorded entries and conditioned variants on equal mathematical products."""
import ctypes
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent


def compile_kernel(source, directory):
    library = Path(directory) / (source.stem + ".so")
    subprocess.run(["cc", "-std=gnu11", "-O3", "-march=native", "-ffast-math",
                    "-fPIC", "-shared", str(source), "-o", str(library)], check=True)
    kernel = ctypes.CDLL(str(library)).challenge_gemm
    kernel.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3
    kernel.restype = None
    return kernel


def matrices(n):
    rng = np.random.default_rng(50960 + n)
    a = rng.uniform(-1, 1, (n, n)).astype(np.float32)
    b = rng.uniform(-1, 1, (n, n)).astype(np.float32)
    reference = a.astype(np.float64) @ b.astype(np.float64)
    yield "ordinary", a, b, reference
    for exponent in (-110, -16, -8, 8, 16, 110):
        yield f"reciprocal_{exponent}", np.ldexp(a, exponent), np.ldexp(b, -exponent), reference
    scale = np.where(np.arange(n) // 4 % 2 == 0, 110, -110).astype(np.int32)
    yield "blocked_depth_110", np.ldexp(a, scale), np.ldexp(b, -scale[:, None]), reference
    disjoint_a, disjoint_b = a.copy(), b.copy()
    inactive = rng.random(n) < 0.5
    disjoint_a[:, inactive] = 0
    disjoint_b[~inactive] = 0
    zero = np.zeros_like(reference)
    yield "disjoint", disjoint_a, disjoint_b, zero
    paired_a = np.concatenate((a[:, :n//2], a[:, :n//2]), axis=1)
    paired_b = np.concatenate((b[:n//2], -b[:n//2]), axis=0)
    yield "exact_cancellation", paired_a, paired_b, zero
    yield "large_exact_cancellation", np.ldexp(paired_a, 75), np.ldexp(paired_b, 75), zero


def check(n, record):
    original = HERE.parents[1] / "kernels" / f"n{n}-entry{record}.c"
    with tempfile.TemporaryDirectory() as tmp:
        kernels = {f"entry_{record}": compile_kernel(original, tmp),
                   "conditioned": compile_kernel(HERE / f"n{n}.c", tmp)}
        results = {}
        for case, a, b, reference in matrices(n):
            row = {}
            for name, kernel in kernels.items():
                c = np.full((n, n), np.nan, dtype=np.float32)
                kernel(a.ctypes.data, b.ctypes.data, c.ctypes.data, n, n, n)
                if np.isfinite(c).all():
                    row[name] = float(np.abs(c - reference).max() / max(1, np.abs(reference).max()))
                else:
                    row[name] = "nonfinite"
            results[case] = row
        return results


if __name__ == "__main__":
    print(json.dumps({n: check(n, record) for n, record in [(256, 525), (512, 540)]}, indent=2))
