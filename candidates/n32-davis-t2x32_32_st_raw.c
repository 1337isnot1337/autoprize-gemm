/*
 * FP32 GEMM, N = 32: kosters' 4 x 16 kernel on 2 x 32 tiles with pair steps (half the broadcasts per FMA).
 *
 * Derived from kosters' AutoPrize entry #134 (the N = 32 kernel):
 *   https://autoprize.org/api/submission?id=134
 * with the Winograd pair step of kosters' entry #251:
 *   https://autoprize.org/api/submission?id=251
 * Kept from #134: 8 accumulators, A read in place through vbroadcastss, the depth loop
 * fully unrolled (no k branches), the cold scalar fallback. Kept from #251: plain FMA steps (S) mixed
 * with pair steps (T),
 *   (a0 + b1) * (a1 + b0) = a0*b0 + a1*b1 + a0*a1 + b0*b1,
 * with the xi (row) / eta (column) corrections folded into the accumulator start values.
 *
 * The optimization: the 8 accumulators cover 2 rows x 32 columns instead of 4 rows x 16 columns.
 * Loads per depth (6) and FMAs per depth (8) are unchanged, but each A scalar now feeds 4 FMAs
 * instead of 2, so a depth needs 2 broadcasts instead of 4. The bet: if a memory broadcast on AMD Zen
 * costs a shuffle micro-op on the FP pipes the FMAs and adds use (LLVM's Zen scheduling models say
 * so; not verified here), halving them frees FP throughput: S step 8 FMA + 2 shuffles (was 4),
 * T step 8 FMA + 16 adds + 4 shuffles (was 8). The pair depths are taken from one contiguous band of A
 * and B ([0, 2P)) and the plain depths from the rest, so xi is a short vector reduction per row and
 * the kernel walks two forward streams per A row. B is read in place (a 2 x 32 tile spans a 32-column strip of B rows directly), so nothing is
 * packed or copied, and the depth loop is fully unrolled into straight-line code.
 *
 * Depth schedule per k-range of 32: 10 x [S T] + [S S]; 10 pairs, 12 plain depths.
 */
#include <stddef.h>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>

#define WN 32
#define WKS 1                      /* k-ranges */
#define WKP (WN / WKS)
#define WP 10                       /* pair steps per k-range */
static float wk_ne[32] __attribute__((aligned(64)));            /* -eta of the current panel */
static float wk_nxi[WKS * WN] __attribute__((aligned(64)));     /* [k-range][row]: -xi */

/* -xi_i = -sum over pairs of A[i][2t] * A[i][2t+1], pairs taken from the first 2 * WP depths of the range. */
static __attribute__((noinline)) void wk_row_terms(const float * restrict A) {
    const __m256 mhalf = _mm256_set1_ps(-0.5f);
    for (int kh = 0; kh < WKS; ++kh) {
        for (int i = 0; i < WN; i += 4) {
            const float *a = A + (size_t)i * WN + (size_t)kh * WKP;
            __m256 x0 = _mm256_setzero_ps(), x1 = x0, x2 = x0, x3 = x0;
            int k = 0;
            for (; k + 8 <= 2 * WP; k += 8) {
                __m256 v0 = _mm256_loadu_ps(a + k), v1 = _mm256_loadu_ps(a + WN + k);
                __m256 v2 = _mm256_loadu_ps(a + 2 * WN + k), v3 = _mm256_loadu_ps(a + 3 * WN + k);
                x0 = _mm256_fmadd_ps(v0, _mm256_permute_ps(v0, 0xB1), x0);
                x1 = _mm256_fmadd_ps(v1, _mm256_permute_ps(v1, 0xB1), x1);
                x2 = _mm256_fmadd_ps(v2, _mm256_permute_ps(v2, 0xB1), x2);
                x3 = _mm256_fmadd_ps(v3, _mm256_permute_ps(v3, 0xB1), x3);
            }
            {{   /* last 4 pair depths: keep only those lanes */
                const __m256 m = _mm256_castsi256_ps(_mm256_setr_epi32(-1, -1, -1, -1, 0, 0, 0, 0));
                __m256 v0 = _mm256_and_ps(m, _mm256_loadu_ps(a + k)), v1 = _mm256_and_ps(m, _mm256_loadu_ps(a + WN + k));
                __m256 v2 = _mm256_and_ps(m, _mm256_loadu_ps(a + 2 * WN + k)), v3 = _mm256_and_ps(m, _mm256_loadu_ps(a + 3 * WN + k));
                x0 = _mm256_fmadd_ps(v0, _mm256_permute_ps(v0, 0xB1), x0);
                x1 = _mm256_fmadd_ps(v1, _mm256_permute_ps(v1, 0xB1), x1);
                x2 = _mm256_fmadd_ps(v2, _mm256_permute_ps(v2, 0xB1), x2);
                x3 = _mm256_fmadd_ps(v3, _mm256_permute_ps(v3, 0xB1), x3);
            }}

            /* every pair product sits in two lanes: horizontal sums of four rows at once, times -1/2 */
            __m256 s01 = _mm256_hadd_ps(x0, x1), s23 = _mm256_hadd_ps(x2, x3);
            __m256 s = _mm256_hadd_ps(s01, s23);
            __m128 r = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
            _mm_store_ps(wk_nxi + (size_t)kh * WN + i, _mm_mul_ps(r, _mm256_castps256_ps128(mhalf)));
        }
    }
}

/* -eta for columns j..j+31: pairs are rows (2t, 2t+1) of B, t < WP. */
static __attribute__((noinline)) void wk_col_terms(const float * restrict B, int j) {
    const float *b = B + j;
    __m256 e0 = _mm256_setzero_ps(), e1 = e0, e2 = e0, e3 = e0;
    for (int t = 0; t < WP; ++t) {
        const float *p = b + (size_t)(2 * t) * WN;
        e0 = _mm256_fnmadd_ps(_mm256_loadu_ps(p),      _mm256_loadu_ps(p + WN),      e0);
        e1 = _mm256_fnmadd_ps(_mm256_loadu_ps(p + 8),  _mm256_loadu_ps(p + WN + 8),  e1);
        e2 = _mm256_fnmadd_ps(_mm256_loadu_ps(p + 16), _mm256_loadu_ps(p + WN + 16), e2);
        e3 = _mm256_fnmadd_ps(_mm256_loadu_ps(p + 24), _mm256_loadu_ps(p + WN + 24), e3);
    }
    _mm256_store_ps(wk_ne, e0); _mm256_store_ps(wk_ne + 8, e1);
    _mm256_store_ps(wk_ne + 16, e2); _mm256_store_ps(wk_ne + 24, e3);
}

/* One tile: rows i, i+1 x 32 columns x WKP depths. ap walks the pair band, as the plain band of row i. */
static inline __attribute__((always_inline)) void wk_pass(
    const float *ap, const float *as, const float *bp, const float *ne, const float *xi, float *c) {
    __asm__ __volatile__ (
        "vbroadcastss 0(%[xi]), %%ymm8\n\t"
        "vbroadcastss 4(%[xi]), %%ymm9\n\t"
        "vmovaps 0(%[ne]), %%ymm12\n\t"
        "vaddps %%ymm12, %%ymm8, %%ymm0\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm4\n\t"
        "vmovaps 32(%[ne]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm1\n\t"
        "vaddps %%ymm13, %%ymm9, %%ymm5\n\t"
        "vmovaps 64(%[ne]), %%ymm14\n\t"
        "vaddps %%ymm14, %%ymm8, %%ymm2\n\t"
        "vaddps %%ymm14, %%ymm9, %%ymm6\n\t"
        "vmovaps 96(%[ne]), %%ymm15\n\t"
        "vaddps %%ymm15, %%ymm8, %%ymm3\n\t"
        "vaddps %%ymm15, %%ymm9, %%ymm7\n\t"
        "vbroadcastss 0(%[as]), %%ymm8\n\t"
        "vbroadcastss 128(%[as]), %%ymm9\n\t"
        "vmovups 2560(%[bp]), %%ymm12\n\t"
        "vfmadd231ps %%ymm12, %%ymm8, %%ymm0\n\t"
        "vfmadd231ps %%ymm12, %%ymm9, %%ymm4\n\t"
        "vmovups 2592(%[bp]), %%ymm13\n\t"
        "vfmadd231ps %%ymm13, %%ymm8, %%ymm1\n\t"
        "vfmadd231ps %%ymm13, %%ymm9, %%ymm5\n\t"
        "vmovups 2624(%[bp]), %%ymm14\n\t"
        "vfmadd231ps %%ymm14, %%ymm8, %%ymm2\n\t"
        "vfmadd231ps %%ymm14, %%ymm9, %%ymm6\n\t"
        "vmovups 2656(%[bp]), %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm8, %%ymm3\n\t"
        "vfmadd231ps %%ymm15, %%ymm9, %%ymm7\n\t"
        "vbroadcastss 0(%[ap]), %%ymm8\n\t"
        "vbroadcastss 4(%[ap]), %%ymm9\n\t"
        "vbroadcastss 128(%[ap]), %%ymm10\n\t"
        "vbroadcastss 132(%[ap]), %%ymm11\n\t"
        "vmovups 0(%[bp]), %%ymm12\n\t"
        "vmovups 128(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t"
        "vmovups 32(%[bp]), %%ymm12\n\t"
        "vmovups 160(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm1\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm5\n\t"
        "vmovups 64(%[bp]), %%ymm12\n\t"
        "vmovups 192(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t"
        "vmovups 96(%[bp]), %%ymm12\n\t"
        "vmovups 224(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm3\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm7\n\t"
        "vbroadcastss 4(%[as]), %%ymm8\n\t"
        "vbroadcastss 132(%[as]), %%ymm9\n\t"
        "vmovups 2688(%[bp]), %%ymm12\n\t"
        "vfmadd231ps %%ymm12, %%ymm8, %%ymm0\n\t"
        "vfmadd231ps %%ymm12, %%ymm9, %%ymm4\n\t"
        "vmovups 2720(%[bp]), %%ymm13\n\t"
        "vfmadd231ps %%ymm13, %%ymm8, %%ymm1\n\t"
        "vfmadd231ps %%ymm13, %%ymm9, %%ymm5\n\t"
        "vmovups 2752(%[bp]), %%ymm14\n\t"
        "vfmadd231ps %%ymm14, %%ymm8, %%ymm2\n\t"
        "vfmadd231ps %%ymm14, %%ymm9, %%ymm6\n\t"
        "vmovups 2784(%[bp]), %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm8, %%ymm3\n\t"
        "vfmadd231ps %%ymm15, %%ymm9, %%ymm7\n\t"
        "vbroadcastss 8(%[ap]), %%ymm8\n\t"
        "vbroadcastss 12(%[ap]), %%ymm9\n\t"
        "vbroadcastss 136(%[ap]), %%ymm10\n\t"
        "vbroadcastss 140(%[ap]), %%ymm11\n\t"
        "vmovups 256(%[bp]), %%ymm12\n\t"
        "vmovups 384(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t"
        "vmovups 288(%[bp]), %%ymm12\n\t"
        "vmovups 416(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm1\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm5\n\t"
        "vmovups 320(%[bp]), %%ymm12\n\t"
        "vmovups 448(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t"
        "vmovups 352(%[bp]), %%ymm12\n\t"
        "vmovups 480(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm3\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm7\n\t"
        "vbroadcastss 8(%[as]), %%ymm8\n\t"
        "vbroadcastss 136(%[as]), %%ymm9\n\t"
        "vmovups 2816(%[bp]), %%ymm12\n\t"
        "vfmadd231ps %%ymm12, %%ymm8, %%ymm0\n\t"
        "vfmadd231ps %%ymm12, %%ymm9, %%ymm4\n\t"
        "vmovups 2848(%[bp]), %%ymm13\n\t"
        "vfmadd231ps %%ymm13, %%ymm8, %%ymm1\n\t"
        "vfmadd231ps %%ymm13, %%ymm9, %%ymm5\n\t"
        "vmovups 2880(%[bp]), %%ymm14\n\t"
        "vfmadd231ps %%ymm14, %%ymm8, %%ymm2\n\t"
        "vfmadd231ps %%ymm14, %%ymm9, %%ymm6\n\t"
        "vmovups 2912(%[bp]), %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm8, %%ymm3\n\t"
        "vfmadd231ps %%ymm15, %%ymm9, %%ymm7\n\t"
        "vbroadcastss 16(%[ap]), %%ymm8\n\t"
        "vbroadcastss 20(%[ap]), %%ymm9\n\t"
        "vbroadcastss 144(%[ap]), %%ymm10\n\t"
        "vbroadcastss 148(%[ap]), %%ymm11\n\t"
        "vmovups 512(%[bp]), %%ymm12\n\t"
        "vmovups 640(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t"
        "vmovups 544(%[bp]), %%ymm12\n\t"
        "vmovups 672(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm1\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm5\n\t"
        "vmovups 576(%[bp]), %%ymm12\n\t"
        "vmovups 704(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t"
        "vmovups 608(%[bp]), %%ymm12\n\t"
        "vmovups 736(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm3\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm7\n\t"
        "vbroadcastss 12(%[as]), %%ymm8\n\t"
        "vbroadcastss 140(%[as]), %%ymm9\n\t"
        "vmovups 2944(%[bp]), %%ymm12\n\t"
        "vfmadd231ps %%ymm12, %%ymm8, %%ymm0\n\t"
        "vfmadd231ps %%ymm12, %%ymm9, %%ymm4\n\t"
        "vmovups 2976(%[bp]), %%ymm13\n\t"
        "vfmadd231ps %%ymm13, %%ymm8, %%ymm1\n\t"
        "vfmadd231ps %%ymm13, %%ymm9, %%ymm5\n\t"
        "vmovups 3008(%[bp]), %%ymm14\n\t"
        "vfmadd231ps %%ymm14, %%ymm8, %%ymm2\n\t"
        "vfmadd231ps %%ymm14, %%ymm9, %%ymm6\n\t"
        "vmovups 3040(%[bp]), %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm8, %%ymm3\n\t"
        "vfmadd231ps %%ymm15, %%ymm9, %%ymm7\n\t"
        "vbroadcastss 24(%[ap]), %%ymm8\n\t"
        "vbroadcastss 28(%[ap]), %%ymm9\n\t"
        "vbroadcastss 152(%[ap]), %%ymm10\n\t"
        "vbroadcastss 156(%[ap]), %%ymm11\n\t"
        "vmovups 768(%[bp]), %%ymm12\n\t"
        "vmovups 896(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t"
        "vmovups 800(%[bp]), %%ymm12\n\t"
        "vmovups 928(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm1\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm5\n\t"
        "vmovups 832(%[bp]), %%ymm12\n\t"
        "vmovups 960(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t"
        "vmovups 864(%[bp]), %%ymm12\n\t"
        "vmovups 992(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm3\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm7\n\t"
        "vbroadcastss 16(%[as]), %%ymm8\n\t"
        "vbroadcastss 144(%[as]), %%ymm9\n\t"
        "vmovups 3072(%[bp]), %%ymm12\n\t"
        "vfmadd231ps %%ymm12, %%ymm8, %%ymm0\n\t"
        "vfmadd231ps %%ymm12, %%ymm9, %%ymm4\n\t"
        "vmovups 3104(%[bp]), %%ymm13\n\t"
        "vfmadd231ps %%ymm13, %%ymm8, %%ymm1\n\t"
        "vfmadd231ps %%ymm13, %%ymm9, %%ymm5\n\t"
        "vmovups 3136(%[bp]), %%ymm14\n\t"
        "vfmadd231ps %%ymm14, %%ymm8, %%ymm2\n\t"
        "vfmadd231ps %%ymm14, %%ymm9, %%ymm6\n\t"
        "vmovups 3168(%[bp]), %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm8, %%ymm3\n\t"
        "vfmadd231ps %%ymm15, %%ymm9, %%ymm7\n\t"
        "vbroadcastss 32(%[ap]), %%ymm8\n\t"
        "vbroadcastss 36(%[ap]), %%ymm9\n\t"
        "vbroadcastss 160(%[ap]), %%ymm10\n\t"
        "vbroadcastss 164(%[ap]), %%ymm11\n\t"
        "vmovups 1024(%[bp]), %%ymm12\n\t"
        "vmovups 1152(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t"
        "vmovups 1056(%[bp]), %%ymm12\n\t"
        "vmovups 1184(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm1\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm5\n\t"
        "vmovups 1088(%[bp]), %%ymm12\n\t"
        "vmovups 1216(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t"
        "vmovups 1120(%[bp]), %%ymm12\n\t"
        "vmovups 1248(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm3\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm7\n\t"
        "vbroadcastss 20(%[as]), %%ymm8\n\t"
        "vbroadcastss 148(%[as]), %%ymm9\n\t"
        "vmovups 3200(%[bp]), %%ymm12\n\t"
        "vfmadd231ps %%ymm12, %%ymm8, %%ymm0\n\t"
        "vfmadd231ps %%ymm12, %%ymm9, %%ymm4\n\t"
        "vmovups 3232(%[bp]), %%ymm13\n\t"
        "vfmadd231ps %%ymm13, %%ymm8, %%ymm1\n\t"
        "vfmadd231ps %%ymm13, %%ymm9, %%ymm5\n\t"
        "vmovups 3264(%[bp]), %%ymm14\n\t"
        "vfmadd231ps %%ymm14, %%ymm8, %%ymm2\n\t"
        "vfmadd231ps %%ymm14, %%ymm9, %%ymm6\n\t"
        "vmovups 3296(%[bp]), %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm8, %%ymm3\n\t"
        "vfmadd231ps %%ymm15, %%ymm9, %%ymm7\n\t"
        "vbroadcastss 40(%[ap]), %%ymm8\n\t"
        "vbroadcastss 44(%[ap]), %%ymm9\n\t"
        "vbroadcastss 168(%[ap]), %%ymm10\n\t"
        "vbroadcastss 172(%[ap]), %%ymm11\n\t"
        "vmovups 1280(%[bp]), %%ymm12\n\t"
        "vmovups 1408(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t"
        "vmovups 1312(%[bp]), %%ymm12\n\t"
        "vmovups 1440(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm1\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm5\n\t"
        "vmovups 1344(%[bp]), %%ymm12\n\t"
        "vmovups 1472(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t"
        "vmovups 1376(%[bp]), %%ymm12\n\t"
        "vmovups 1504(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm3\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm7\n\t"
        "vbroadcastss 24(%[as]), %%ymm8\n\t"
        "vbroadcastss 152(%[as]), %%ymm9\n\t"
        "vmovups 3328(%[bp]), %%ymm12\n\t"
        "vfmadd231ps %%ymm12, %%ymm8, %%ymm0\n\t"
        "vfmadd231ps %%ymm12, %%ymm9, %%ymm4\n\t"
        "vmovups 3360(%[bp]), %%ymm13\n\t"
        "vfmadd231ps %%ymm13, %%ymm8, %%ymm1\n\t"
        "vfmadd231ps %%ymm13, %%ymm9, %%ymm5\n\t"
        "vmovups 3392(%[bp]), %%ymm14\n\t"
        "vfmadd231ps %%ymm14, %%ymm8, %%ymm2\n\t"
        "vfmadd231ps %%ymm14, %%ymm9, %%ymm6\n\t"
        "vmovups 3424(%[bp]), %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm8, %%ymm3\n\t"
        "vfmadd231ps %%ymm15, %%ymm9, %%ymm7\n\t"
        "vbroadcastss 48(%[ap]), %%ymm8\n\t"
        "vbroadcastss 52(%[ap]), %%ymm9\n\t"
        "vbroadcastss 176(%[ap]), %%ymm10\n\t"
        "vbroadcastss 180(%[ap]), %%ymm11\n\t"
        "vmovups 1536(%[bp]), %%ymm12\n\t"
        "vmovups 1664(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t"
        "vmovups 1568(%[bp]), %%ymm12\n\t"
        "vmovups 1696(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm1\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm5\n\t"
        "vmovups 1600(%[bp]), %%ymm12\n\t"
        "vmovups 1728(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t"
        "vmovups 1632(%[bp]), %%ymm12\n\t"
        "vmovups 1760(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm3\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm7\n\t"
        "vbroadcastss 28(%[as]), %%ymm8\n\t"
        "vbroadcastss 156(%[as]), %%ymm9\n\t"
        "vmovups 3456(%[bp]), %%ymm12\n\t"
        "vfmadd231ps %%ymm12, %%ymm8, %%ymm0\n\t"
        "vfmadd231ps %%ymm12, %%ymm9, %%ymm4\n\t"
        "vmovups 3488(%[bp]), %%ymm13\n\t"
        "vfmadd231ps %%ymm13, %%ymm8, %%ymm1\n\t"
        "vfmadd231ps %%ymm13, %%ymm9, %%ymm5\n\t"
        "vmovups 3520(%[bp]), %%ymm14\n\t"
        "vfmadd231ps %%ymm14, %%ymm8, %%ymm2\n\t"
        "vfmadd231ps %%ymm14, %%ymm9, %%ymm6\n\t"
        "vmovups 3552(%[bp]), %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm8, %%ymm3\n\t"
        "vfmadd231ps %%ymm15, %%ymm9, %%ymm7\n\t"
        "vbroadcastss 56(%[ap]), %%ymm8\n\t"
        "vbroadcastss 60(%[ap]), %%ymm9\n\t"
        "vbroadcastss 184(%[ap]), %%ymm10\n\t"
        "vbroadcastss 188(%[ap]), %%ymm11\n\t"
        "vmovups 1792(%[bp]), %%ymm12\n\t"
        "vmovups 1920(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t"
        "vmovups 1824(%[bp]), %%ymm12\n\t"
        "vmovups 1952(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm1\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm5\n\t"
        "vmovups 1856(%[bp]), %%ymm12\n\t"
        "vmovups 1984(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t"
        "vmovups 1888(%[bp]), %%ymm12\n\t"
        "vmovups 2016(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm3\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm7\n\t"
        "vbroadcastss 32(%[as]), %%ymm8\n\t"
        "vbroadcastss 160(%[as]), %%ymm9\n\t"
        "vmovups 3584(%[bp]), %%ymm12\n\t"
        "vfmadd231ps %%ymm12, %%ymm8, %%ymm0\n\t"
        "vfmadd231ps %%ymm12, %%ymm9, %%ymm4\n\t"
        "vmovups 3616(%[bp]), %%ymm13\n\t"
        "vfmadd231ps %%ymm13, %%ymm8, %%ymm1\n\t"
        "vfmadd231ps %%ymm13, %%ymm9, %%ymm5\n\t"
        "vmovups 3648(%[bp]), %%ymm14\n\t"
        "vfmadd231ps %%ymm14, %%ymm8, %%ymm2\n\t"
        "vfmadd231ps %%ymm14, %%ymm9, %%ymm6\n\t"
        "vmovups 3680(%[bp]), %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm8, %%ymm3\n\t"
        "vfmadd231ps %%ymm15, %%ymm9, %%ymm7\n\t"
        "vbroadcastss 64(%[ap]), %%ymm8\n\t"
        "vbroadcastss 68(%[ap]), %%ymm9\n\t"
        "vbroadcastss 192(%[ap]), %%ymm10\n\t"
        "vbroadcastss 196(%[ap]), %%ymm11\n\t"
        "vmovups 2048(%[bp]), %%ymm12\n\t"
        "vmovups 2176(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t"
        "vmovups 2080(%[bp]), %%ymm12\n\t"
        "vmovups 2208(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm1\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm5\n\t"
        "vmovups 2112(%[bp]), %%ymm12\n\t"
        "vmovups 2240(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t"
        "vmovups 2144(%[bp]), %%ymm12\n\t"
        "vmovups 2272(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm3\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm7\n\t"
        "vbroadcastss 36(%[as]), %%ymm8\n\t"
        "vbroadcastss 164(%[as]), %%ymm9\n\t"
        "vmovups 3712(%[bp]), %%ymm12\n\t"
        "vfmadd231ps %%ymm12, %%ymm8, %%ymm0\n\t"
        "vfmadd231ps %%ymm12, %%ymm9, %%ymm4\n\t"
        "vmovups 3744(%[bp]), %%ymm13\n\t"
        "vfmadd231ps %%ymm13, %%ymm8, %%ymm1\n\t"
        "vfmadd231ps %%ymm13, %%ymm9, %%ymm5\n\t"
        "vmovups 3776(%[bp]), %%ymm14\n\t"
        "vfmadd231ps %%ymm14, %%ymm8, %%ymm2\n\t"
        "vfmadd231ps %%ymm14, %%ymm9, %%ymm6\n\t"
        "vmovups 3808(%[bp]), %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm8, %%ymm3\n\t"
        "vfmadd231ps %%ymm15, %%ymm9, %%ymm7\n\t"
        "vbroadcastss 72(%[ap]), %%ymm8\n\t"
        "vbroadcastss 76(%[ap]), %%ymm9\n\t"
        "vbroadcastss 200(%[ap]), %%ymm10\n\t"
        "vbroadcastss 204(%[ap]), %%ymm11\n\t"
        "vmovups 2304(%[bp]), %%ymm12\n\t"
        "vmovups 2432(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t"
        "vmovups 2336(%[bp]), %%ymm12\n\t"
        "vmovups 2464(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm1\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm5\n\t"
        "vmovups 2368(%[bp]), %%ymm12\n\t"
        "vmovups 2496(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t"
        "vmovups 2400(%[bp]), %%ymm12\n\t"
        "vmovups 2528(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm3\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm7\n\t"
        "vbroadcastss 40(%[as]), %%ymm8\n\t"
        "vbroadcastss 168(%[as]), %%ymm9\n\t"
        "vmovups 3840(%[bp]), %%ymm12\n\t"
        "vfmadd231ps %%ymm12, %%ymm8, %%ymm0\n\t"
        "vfmadd231ps %%ymm12, %%ymm9, %%ymm4\n\t"
        "vmovups 3872(%[bp]), %%ymm13\n\t"
        "vfmadd231ps %%ymm13, %%ymm8, %%ymm1\n\t"
        "vfmadd231ps %%ymm13, %%ymm9, %%ymm5\n\t"
        "vmovups 3904(%[bp]), %%ymm14\n\t"
        "vfmadd231ps %%ymm14, %%ymm8, %%ymm2\n\t"
        "vfmadd231ps %%ymm14, %%ymm9, %%ymm6\n\t"
        "vmovups 3936(%[bp]), %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm8, %%ymm3\n\t"
        "vfmadd231ps %%ymm15, %%ymm9, %%ymm7\n\t"
        "vbroadcastss 44(%[as]), %%ymm8\n\t"
        "vbroadcastss 172(%[as]), %%ymm9\n\t"
        "vmovups 3968(%[bp]), %%ymm12\n\t"
        "vfmadd231ps %%ymm12, %%ymm8, %%ymm0\n\t"
        "vfmadd231ps %%ymm12, %%ymm9, %%ymm4\n\t"
        "vmovups 4000(%[bp]), %%ymm13\n\t"
        "vfmadd231ps %%ymm13, %%ymm8, %%ymm1\n\t"
        "vfmadd231ps %%ymm13, %%ymm9, %%ymm5\n\t"
        "vmovups 4032(%[bp]), %%ymm14\n\t"
        "vfmadd231ps %%ymm14, %%ymm8, %%ymm2\n\t"
        "vfmadd231ps %%ymm14, %%ymm9, %%ymm6\n\t"
        "vmovups 4064(%[bp]), %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm8, %%ymm3\n\t"
        "vfmadd231ps %%ymm15, %%ymm9, %%ymm7\n\t"
        "vmovups %%ymm0, 0(%[c])\n\t"
        "vmovups %%ymm1, 32(%[c])\n\t"
        "vmovups %%ymm2, 64(%[c])\n\t"
        "vmovups %%ymm3, 96(%[c])\n\t"
        "vmovups %%ymm4, 128(%[c])\n\t"
        "vmovups %%ymm5, 160(%[c])\n\t"
        "vmovups %%ymm6, 192(%[c])\n\t"
        "vmovups %%ymm7, 224(%[c])\n\t"
        : 
        : [ap] "r"(ap), [as] "r"(as), [bp] "r"(bp), [ne] "r"(ne), [xi] "r"(xi), [c] "r"(c)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
    );
}

static __attribute__((noinline)) void wk_gemm(const float * restrict A, const float * restrict B, float * restrict C) {
    wk_row_terms(A);
    #pragma GCC unroll 1
    for (int j = 0; j < WN; j += 32) {
        #pragma GCC unroll 1
        for (int kh = 0; kh < WKS; ++kh) {
            wk_col_terms(B, j);
            #pragma GCC unroll 1
            for (int i = 0; i < WN; i += 2) {
                const float *a = A + (size_t)i * WN + (size_t)kh * WKP;
                wk_pass(a, a + 2 * WP, B + j, wk_ne, wk_nxi + i, C + (size_t)i * WN + j);
            }
        }
    }
}
#endif

static __attribute__((noinline, cold)) void gemm_fallback(
    const float * restrict A, const float * restrict B, float * restrict C, int M, int N, int K) {
    for (int i = 0; i < M; ++i) {
        float *ci = C + (size_t)i * N;
        for (int j = 0; j < N; ++j) ci[j] = 0.0f;
        const float *ai = A + (size_t)i * K;
        for (int k = 0; k < K; ++k) {
            float a = ai[k];
            const float *bk = B + (size_t)k * N;
            for (int j = 0; j < N; ++j) ci[j] += a * bk[j];
        }
    }
}

__attribute__((aligned(64)))
void challenge_gemm(const float * restrict A, const float * restrict B, float * restrict C, int M, int N, int K) {
#if defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 32) | (N ^ 32) | (K ^ 32)) == 0, 1)) {
        wk_gemm(A, B, C);
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}
