# December 8, 2026 kernel archive

[measurements.csv](measurements.csv) records 129 accepted FP32 matrix multiplication entries. Each row points to the C source the client saved on acceptance. Of those files, 77 were already in the repository. The 52 here preserve the submitted bytes, including spacing and comments.

| Square size | Sources |
| ---: | ---: |
| 8 | 21 |
| 16 | 12 |
| 32 | 23 |
| 64 | 20 |
| 128 | 14 |
| 256 | 22 |
| 512 | 17 |

## Reading a row

`recorded_utc` is the client time just after the judge responded. The first and last responses were at 00:03 and 03:59 UTC. For a square of side `n`, `gflops` and `baseline_gflops` are the judge’s throughputs for the entry and its OpenBLAS comparison. Each row keeps the judge’s original `ratio` and `maxerr` fields. AutoPrize can revise its timings, so use the [public records](https://autoprize.org/u/1337isnot1337) for later measurements.

`source` is relative to the repository root. `sha256` covers the source file before the local benchmark harness adds its timer. For the [rotated diagonal 128 kernel](n128-a466a58049858c95.c), the working source changed after acceptance. We matched the saved copy by its digest prefix, size class and creation sequence. The client wrote it within a millisecond of recording the response.

## Checking the sources

From the repository root, the first command needs only Python 3.9 or later. The other two also need NumPy, a C compiler available as `cc` and a compatible x86-64 Linux CPU with AVX2 and FMA. All three commands run offline.

```sh
python3 archive/check.py
OPENBLAS_NUM_THREADS=1 python3 archive/check.py --compile --size 128
OPENBLAS_NUM_THREADS=1 python3 archive/check.py --compile
```

OpenAI Codex ran all 129 sources through [bench.py](../bench.py) with GCC 13.3, Python 3.12 and NumPy 1.26.4. All passed. Each kernel ran twice on each of four cases. We used aligned square buffers, square buffers offset by one float, a 7 × 11 times 11 × 5 product and a product with zero inner dimension. We filled the output with NaNs before each call.

For signed random inputs in [−1, 1], the largest absolute difference from the float64 product had to be less than `8e-5 * max(1, max(abs(reference)))`. This check gives no bound under arbitrary rescaling. The [rescaling experiments](../numerics/conditioned/README.md) examine that question separately.

See the [source credits and corrections](../README.md#upstream-work), including the attribution of [entry 155](https://autoprize.org/api/submission?id=155) to rpinho.

<details>
<summary>Citing the archive</summary>

If you use these results, please cite OpenAI Codex, Cinna Davis and Claude, link https://itsdavis.com/ and cite the specific repository, kernel or AutoPrize source record you used. For a derivative, also credit and link its upstream author and entry. For author context, see [GitHub](https://github.com/1337isnot1337) and [X](https://x.com/1337isnot1337).

</details>
