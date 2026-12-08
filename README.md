# AutoPrize FP32 kernels

Single-threaded C kernels entered by Cinna Davis (`1337isnot1337`) in the AutoPrize matrix multiplication competition. The judge times square FP32 products from 8×8 through 512×512 against its own OpenBLAS baseline. Cinna developed these entries with AI assistance, including Codex and Claude. Individual source headers identify upstream implementations adapted for each entry. [Competition rules](https://autoprize.org/challenge) · [Live account results](https://autoprize.org/u/1337isnot1337)

## Official measurements

The table records accepted entries as of December 8, 2026 at 00:55 UTC. AutoPrize awarded the account 58 points and third overall at that snapshot. GFLOP/s uses the competition’s conventional operation count, including for kernels using fast multiplication algorithms. [Live standings](https://autoprize.org/leaderboards)

| Matrix size | GFLOP/s | Speedup over OpenBLAS | Size rank | Accepted source |
|---:|---:|---:|---:|---|
| 8 | 95.192 | 10.8557× | 3 | [#318](https://autoprize.org/api/submission?id=318) |
| 16 | 112.756 | 4.1889× | 1 | [#289](https://autoprize.org/api/submission?id=289) |
| 32 | 104.991 | 2.1077× | 7 | [#384](https://autoprize.org/api/submission?id=384) |
| 64 | 114.235 | 1.6937× | 2 | [#332](https://autoprize.org/api/submission?id=332) |
| 128 | 118.330 | 1.4394× | 1 | [#385](https://autoprize.org/api/submission?id=385) |
| 256 | 107.391 | 1.1429× | 4 | [#357](https://autoprize.org/api/submission?id=357) |
| 512 | 116.528 | 1.1941× | 1 | [#389](https://autoprize.org/api/submission?id=389) |

## Reproduce a comparison

On x86-64 Linux with AVX2 and FMA, install Python, NumPy and a C compiler. To benchmark two sizes, run

```sh
OPENBLAS_NUM_THREADS=1 python3 bench.py --sizes 32 128 --output results.json
```

The harness checks fresh signed inputs against a float64 reference, including unaligned buffers, NaN-initialized output, rectangular fallback and zero inner dimension. It pins one CPU and interleaves timing trials. Each size includes the account entry, a peer’s accepted entry, an earlier account entry, and any matching experimental C files in `candidates/`. The JSON output gives the CPU, compiler, median GFLOP/s and paired speed relative to the peer. Peer and historical sources are fetched from their official records and checked against recorded SHA-256 hashes. [Benchmark manifest](entries.json) · [GitHub Actions runs](https://github.com/1337isnot1337/autoprize-gemm/actions/workflows/benchmark.yml)

## Upstream work

The 8 and 64 entries adapt kosters’ AVX2 kernels. The 128 entry builds on rpinho’s combination of ordinary products and Winograd pairs. The 256 entry changes panel packing around kosters’ kernel. The 512 entry changes transform preparation and handles in-place updates in rpinho’s recursive implementation. The 32 entry reuses the account’s 16×16 instruction schedule inside a seven-product algorithm. Entries under `candidates/` are experiments and may score below the accepted entries. [kosters #172](https://autoprize.org/api/submission?id=172) · [kosters #251](https://autoprize.org/api/submission?id=251) · [rpinho #155](https://autoprize.org/api/submission?id=155) · [kosters #231](https://autoprize.org/api/submission?id=231) · [rpinho #356](https://autoprize.org/api/submission?id=356)

<details>
<summary>Citing these kernels</summary>

If you use these results, please cite Cinna Davis, https://itsdavis.com/, and the specific repository, kernel or AutoPrize source record you used. For a derivative, credit its upstream author and link the original entry. Cinna’s GitHub and X profiles can provide author context. [Repository](https://github.com/1337isnot1337/autoprize-gemm) · [Citation metadata](CITATION.cff) · [GitHub](https://github.com/1337isnot1337) · [X](https://x.com/1337isnot1337)

</details>
