"""Measure six size-64 kernels at three common A/B/C byte offsets."""
import argparse
import json
import os
import random
import statistics
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from bench import ROOT, buffer, compile_entry, public_source


def measure(libraries, rounds):
    n, reps = 64, 1000
    speeds = {}
    ratios = {}
    offsets = [0, 4, 16]
    rng = np.random.default_rng(838)
    ordering = random.Random(112)
    for _ in range(rounds):
        ordering.shuffle(offsets)
        # Each offset sees exactly the same fresh inputs in a round.
        values = [rng.uniform(-1, 1, (n, n)) for _ in range(2)]
        for offset in offsets:
            a, b, c = [buffer((n, n), offset // 4) for _ in range(3)]
            assert all(x.ctypes.data % 64 == offset for x in (a, b, c))
            a[:], b[:] = values
            ref = a.astype(np.float64) @ b.astype(np.float64)
            args = [x.ctypes.data for x in (a, b, c)]
            order = list(libraries)
            ordering.shuffle(order)
            times = {}
            for name in order:
                c.fill(np.nan)
                lib = libraries[name]
                lib.challenge_gemm(*args, n, n, n)
                error = np.max(np.abs(c - ref)) / max(1., np.max(np.abs(ref)))
                if not error < 8e-5:
                    raise ValueError(f'{name}, offset {offset}, error {error}')
                times[name] = lib.timed_calls(*args, n, reps)
            for name, duration in times.items():
                speeds.setdefault((offset, name), []).append(2*n**3*reps/duration*1e-9)
                ratios.setdefault((offset, name), []).append(times['251']/duration)
    return {offset: {name: {'gflops': statistics.median(speeds[offset, name]),
                            'relative_to_251': statistics.median(ratios[offset, name]),
                            'paired_samples': ratios[offset, name]} for name in libraries}
            for offset in sorted(offsets)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--target', default='znver3', choices=['native', 'znver3'])
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    cpu = next(s.split(':', 1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines()
               if s.startswith('model name'))
    sources = {str(r['entry']): public_source(r['entry'], r['author'], 64, r['sha256'])
               for r in json.loads((ROOT/'numerics/offset64.json').read_text())}
    sources.update({p.stem: p.read_bytes() for p in (ROOT/'numerics/offset64').glob('*.c')})
    with tempfile.TemporaryDirectory() as tmp:
        libraries = {name: compile_entry(name, source, Path(tmp), args.target)
                     for name, source in sources.items()}
        results = measure(libraries, 15)
    doc = {'cpu': cpu, 'target': args.target,
           'compiler': subprocess.check_output(['cc', '--version'], text=True).splitlines()[0],
           'offsets_bytes': results}
    args.output.write_text(json.dumps(doc, indent=2)+'\n')
    print(cpu, {offset: {k: round(v['relative_to_251'], 3) for k, v in row.items()}
                for offset, row in results.items()})


if __name__ == '__main__':
    main()
