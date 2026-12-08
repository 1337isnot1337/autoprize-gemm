# Conditioned 256×256 and 512×512 kernels

These variants of Davis #525 and #540 scan input exponents, use power-of-two equilibration when the operands differ in scale, and check the fast result against an estimate of the absolute dot-product scale. When this check detects difficult cancellation, a separate kernel recomputes the product with compensated accumulation. The numerical screen is heuristic. The C sources retain their upstream credits. [256 source](n256.c) · [512 source](n512.c) · [Davis #525](https://autoprize.org/api/submission?id=525) · [Davis #540](https://autoprize.org/api/submission?id=540)

The table gives maximum absolute error divided by the larger of one and the largest absolute reference entry. The reciprocal cases keep the mathematical product fixed. In the blocked case, groups of four contraction coordinates alternate between scale factors of 2¹¹⁰ and 2⁻¹¹⁰. For the large exact-cancellation case, the two halves of the product cancel algebraically and both input matrices have been multiplied by 2⁷⁵.

| Input | #525 | Conditioned 256 | #540 | Conditioned 512 |
|---|---:|---:|---:|---:|
| Ordinary | 1.12e−6 | 1.12e−6 | 2.55e−6 | 2.55e−6 |
| A × 2¹⁶, B × 2⁻¹⁶ | 671 | 1.12e−6 | 2,114 | 2.55e−6 |
| Blocked reciprocal scaling | Nonfinite | 4.30e−8 | Nonfinite | 3.63e−8 |
| Large exact cancellation | Nonfinite | 0 | Nonfinite | 0 |

Run `OPENBLAS_NUM_THREADS=1 python3 numerics/conditioned/check.py` from the repository root with GCC, Python and NumPy. The script builds both versions, starts every output with NaNs, and uses a float64 or exact-zero reference. The recorded run used GCC 13.3 on an Intel Core i7-9700F. [Measurements](measured.json) · [Reproduction script](check.py)

On eleven additional fresh ordinary matrix pairs, the conditioned sources retained 97.44% and 97.65% of the corresponding official source's throughput on that Intel CPU. Each sample records paired kernel times with the same operands. The second ratio series in each data record is the conditioned variant. The first is an earlier global-balancing prototype. The compensated fallback ran at roughly one tenth of the original kernel's throughput on the cancellation workload. [Ordinary timing samples](ordinary-timings.json)
