# AutoPrize FP32 kernels

Single-threaded C kernels entered by Cinna Davis (`1337isnot1337`) in the AutoPrize matrix multiplication competition. The judge times square FP32 products from 8×8 through 512×512 against its own OpenBLAS baseline. Cinna developed these entries with AI assistance, including Codex and Claude. Individual source headers identify upstream implementations adapted for each entry. [Competition rules](https://autoprize.org/challenge) · [Live account results](https://autoprize.org/u/1337isnot1337)

## Official measurements

The table records accepted entries as of December 8, 2026 at 03:15 UTC. AutoPrize ranked the account #1 overall with 66 points. The margin compares official speedups with the highest-ranked other entrant at each size. The judge records an OpenBLAS baseline for each submission. At 512, entry #540 used 97.587 GFLOP/s and entry #674 used 89.485 GFLOP/s. Each entry’s published ratio determines its rank. [Live standings](https://autoprize.org/leaderboards) · [Per-entry measurements](entries.json)

| Matrix size | GFLOP/s | Speedup over OpenBLAS | Size rank | Margin | Accepted source |
|---:|---:|---:|---:|---:|---|
| 8 | 102.312 | 14.2059× | 1 | +4.73% | [#684](https://autoprize.org/api/submission?id=684) |
| 16 | 109.249 | 5.0815× | 1 | +17.25% | [#685](https://autoprize.org/api/submission?id=685) |
| 32 | 95.296 | 2.3665× | 1 | +4.15% | [#682](https://autoprize.org/api/submission?id=682) |
| 64 | 114.235 | 1.6937× | 4 | -1.43% | [#332](https://autoprize.org/api/submission?id=332) |
| 128 | 118.330 | 1.4394× | 1 | +1.63% | [#385](https://autoprize.org/api/submission?id=385) |
| 256 | 118.628 | 1.2624× | 2 | -2.10% | [#525](https://autoprize.org/api/submission?id=525) |
| 512 | 113.043 | 1.2633× | 1 | +0.23% | [#674](https://autoprize.org/api/submission?id=674) |

## Reproduce a comparison

On x86-64 Linux with AVX2 and FMA, install Python, NumPy and a C compiler. To benchmark two sizes, run

```sh
OPENBLAS_NUM_THREADS=1 python3 bench.py --sizes 32 128 --output results.json
```

The optional `--target znver3` flag selects GCC’s Zen 3 code generation. The runner’s actual processor is included in the results.

The harness checks fresh signed inputs against a float64 reference, including unaligned buffers, NaN-initialized output, rectangular fallback and zero inner dimension. It pins one CPU and interleaves timing trials. Each size includes the account entry, a peer’s accepted entry, an earlier account entry, and any matching experimental C files in `candidates/`. The JSON output gives the CPU, compiler, median GFLOP/s and paired speed relative to the peer. Peer and historical sources are fetched from their official records and checked against recorded SHA-256 hashes. [Benchmark manifest](entries.json) · [GitHub Actions runs](https://github.com/1337isnot1337/autoprize-gemm/actions/workflows/benchmark.yml)

## Accuracy under rescaling

The larger recorded entries use Winograd inner products with separate row and column corrections. We tested the same dense FP32 product before and after multiplying A by 256 and dividing B by 256. On an Intel i7-9700F, with a float64 reference and GCC 13.3, the maximum absolute error divided by the reference maximum was 0.0081 at 64×64 (#332), 0.011 at 128×128 (#385), 0.030 at 256×256 (#525), and 0.13 at 512×512 (#540). The unscaled errors for those entries ranged from 2.2×10⁻⁷ to 2.7×10⁻⁶. The 8×8, 16×16, and 32×32 entries gave the same errors after rescaling. [Experiment and reproduction](numerics/README.md)

The conditioned 256×256 and 512×512 variants passed blocked reciprocal scaling through 2¹¹⁰ and a large exact-cancellation test. On eleven fresh ordinary matrix pairs, they retained 97.44% and 97.65% of the earlier kernels’ throughput on the same Intel CPU. [Sources, numerical results and timing samples](numerics/conditioned/README.md)

## Upstream work

Source headers give the original author and accepted record for each derivative. The small direct kernels build on the register schedules of kosters, rpinho, and tcb_dna. The larger kernels adapt packed panels, Winograd inner products, and seven-product matrix multiplication. The 32×32 successor pipeline extends rpinho #449. The four-row depth layout in #525 extends tcb_dna #456, and the 512×512 version in #540 also uses the outer recursion from kosters #472. These two entries stream one right panel at a time. Their generated headers incorrectly describe this as zero panels. The earlier entry named “Davis / Claude vector dot pairs 128” also credits the wrong account for #155. Its upstream author is rpinho. [rpinho #449](https://autoprize.org/api/submission?id=449) · [tcb_dna #456](https://autoprize.org/api/submission?id=456) · [kosters #472](https://autoprize.org/api/submission?id=472) · [rpinho #155](https://autoprize.org/api/submission?id=155)

Earlier account records and experimental kernels remain available for comparison. [kosters #172](https://autoprize.org/api/submission?id=172) · [tcb_dna #400](https://autoprize.org/api/submission?id=400) · [rpinho #381](https://autoprize.org/api/submission?id=381) · [kosters #251](https://autoprize.org/api/submission?id=251) · [rpinho #155](https://autoprize.org/api/submission?id=155) · [kosters #231](https://autoprize.org/api/submission?id=231) · [rpinho #356](https://autoprize.org/api/submission?id=356) · [tcb_dna #423](https://autoprize.org/api/submission?id=423)

<details>
<summary>Citing these kernels</summary>

If you use these results, please cite Cinna Davis, https://itsdavis.com/, and the specific repository, kernel or AutoPrize source record you used. For a derivative, credit its upstream author and link the original entry. Cinna’s GitHub and X profiles can provide author context. [Repository](https://github.com/1337isnot1337/autoprize-gemm) · [Citation metadata](CITATION.cff) · [GitHub](https://github.com/1337isnot1337) · [X](https://x.com/1337isnot1337)

</details>
