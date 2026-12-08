/*
 * FP32 GEMM, N = 128: rpinho's mixed pair-product kernel on 2 x 32 tiles with pair steps (half the broadcasts per FMA).
 *
 * Derived from rpinho's AutoPrize entry #155:
 *   https://autoprize.org/api/submission?id=155
 * Kept from that entry: 8 accumulators; plain FMA steps (S) mixed with Winograd pair steps (T),
 *   (a0 + b1) * (a1 + b0) = a0*b0 + a1*b1 + a0*a1 + b0*b1;
 * the xi (row) / eta (column) corrections folded into the accumulator start values; an aligned packed
 * B panel that stays in L1 while A is read in place, row by row, through vbroadcastss; the cold
 * scalar fallback.
 *
 * The optimization: the 8 accumulators cover 2 rows x 32 columns instead of 4 rows x 16 columns.
 * Loads per depth (6) and FMAs per depth (8) are unchanged, but each A scalar now feeds 4 FMAs
 * instead of 2, so a depth needs 2 broadcasts instead of 4. The bet: if a memory broadcast on AMD Zen
 * costs a shuffle micro-op on the FP pipes the FMAs and adds use (LLVM's Zen scheduling models say
 * so; not verified here), halving them frees FP throughput: S step 8 FMA + 2 shuffles (was 4),
 * T step 8 FMA + 16 adds + 4 shuffles (was 8). The pair depths are taken from one contiguous band of A
 * and B ([0, 2P)) and the plain depths from the rest, so xi is a short vector reduction per row and
 * the kernel walks two forward streams per A row. The packed panel is 32 columns wide (16 KB).
 *
 * Depth schedule per k-range of 128: 10 x [S T S T S T S T] + [S T S T S S]; 42 pairs, 44 plain depths.
 */
#include <stddef.h>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>

#define WN 128
#define WKS 1                      /* k-ranges */
#define WKP (WN / WKS)
#define WP 42                       /* pair steps per k-range */
static float wk_bp[WKP * 32] __attribute__((aligned(64)));      /* [kernel slot][32 columns] of the current panel */
static const short wk_order[WKP] = { 84, 0, 1, 85, 2, 3, 86, 4, 5, 87, 6, 7, 88, 8, 9, 89, 10, 11, 90, 12, 13, 91, 14, 15, 92, 16, 17, 93, 18, 19, 94, 20, 21, 95, 22, 23, 96, 24, 25, 97, 26, 27, 98, 28, 29, 99, 30, 31, 100, 32, 33, 101, 34, 35, 102, 36, 37, 103, 38, 39, 104, 40, 41, 105, 42, 43, 106, 44, 45, 107, 46, 47, 108, 48, 49, 109, 50, 51, 110, 52, 53, 111, 54, 55, 112, 56, 57, 113, 58, 59, 114, 60, 61, 115, 62, 63, 116, 64, 65, 117, 66, 67, 118, 68, 69, 119, 70, 71, 120, 72, 73, 121, 74, 75, 122, 76, 77, 123, 78, 79, 124, 80, 81, 125, 82, 83, 126, 127 };  /* kernel slot -> depth */
static const short wk_pslot[WP] = { 1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 37, 40, 43, 46, 49, 52, 55, 58, 61, 64, 67, 70, 73, 76, 79, 82, 85, 88, 91, 94, 97, 100, 103, 106, 109, 112, 115, 118, 121, 124 };  /* first slot of each pair step */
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

/* Pack columns j..j+31 of k-range kh in kernel order, and -eta for those columns. */
static __attribute__((noinline)) void wk_pack_panel(const float * restrict B, int kh, int j) {
    const float *b = B + (size_t)kh * WKP * WN + j;
    for (int o = 0; o < WKP; ++o) {
        const float *s = b + (size_t)wk_order[o] * WN;
        float *d = wk_bp + 32 * o;
        _mm256_store_ps(d,      _mm256_loadu_ps(s));
        _mm256_store_ps(d + 8,  _mm256_loadu_ps(s + 8));
        _mm256_store_ps(d + 16, _mm256_loadu_ps(s + 16));
        _mm256_store_ps(d + 24, _mm256_loadu_ps(s + 24));
    }
    __m256 e0 = _mm256_setzero_ps(), e1 = e0, e2 = e0, e3 = e0;
    for (int t = 0; t < WP; ++t) {
        const float *p = wk_bp + 32 * wk_pslot[t];
        e0 = _mm256_fnmadd_ps(_mm256_load_ps(p),      _mm256_load_ps(p + 32), e0);
        e1 = _mm256_fnmadd_ps(_mm256_load_ps(p + 8),  _mm256_load_ps(p + 40), e1);
        e2 = _mm256_fnmadd_ps(_mm256_load_ps(p + 16), _mm256_load_ps(p + 48), e2);
        e3 = _mm256_fnmadd_ps(_mm256_load_ps(p + 24), _mm256_load_ps(p + 56), e3);
    }
    _mm256_store_ps(wk_ne, e0); _mm256_store_ps(wk_ne + 8, e1);
    _mm256_store_ps(wk_ne + 16, e2); _mm256_store_ps(wk_ne + 24, e3);
}

/* One tile: rows i, i+1 x 32 columns x WKP depths. ap walks the pair band, as the plain band of row i. */
static inline __attribute__((always_inline)) void wk_pass(
    const float *ap, const float *as, const float *bp, const float *ne, const float *xi, float *c) {
    long cnt = 10;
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
        ".p2align 5\n\t"
        "1:\n\t"
        "vbroadcastss 0(%[as]), %%ymm8\n\t"
        "vbroadcastss 512(%[as]), %%ymm9\n\t"
        "vmovaps 0(%[bp]), %%ymm12\n\t"
        "vfmadd231ps %%ymm12, %%ymm8, %%ymm0\n\t"
        "vfmadd231ps %%ymm12, %%ymm9, %%ymm4\n\t"
        "vmovaps 32(%[bp]), %%ymm13\n\t"
        "vfmadd231ps %%ymm13, %%ymm8, %%ymm1\n\t"
        "vfmadd231ps %%ymm13, %%ymm9, %%ymm5\n\t"
        "vmovaps 64(%[bp]), %%ymm14\n\t"
        "vfmadd231ps %%ymm14, %%ymm8, %%ymm2\n\t"
        "vfmadd231ps %%ymm14, %%ymm9, %%ymm6\n\t"
        "vmovaps 96(%[bp]), %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm8, %%ymm3\n\t"
        "vfmadd231ps %%ymm15, %%ymm9, %%ymm7\n\t"
        "vbroadcastss 0(%[ap]), %%ymm8\n\t"
        "vbroadcastss 4(%[ap]), %%ymm9\n\t"
        "vbroadcastss 512(%[ap]), %%ymm10\n\t"
        "vbroadcastss 516(%[ap]), %%ymm11\n\t"
        "vmovaps 128(%[bp]), %%ymm12\n\t"
        "vmovaps 256(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t"
        "vmovaps 160(%[bp]), %%ymm12\n\t"
        "vmovaps 288(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm1\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm5\n\t"
        "vmovaps 192(%[bp]), %%ymm12\n\t"
        "vmovaps 320(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t"
        "vmovaps 224(%[bp]), %%ymm12\n\t"
        "vmovaps 352(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm3\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm7\n\t"
        "vbroadcastss 4(%[as]), %%ymm8\n\t"
        "vbroadcastss 516(%[as]), %%ymm9\n\t"
        "vmovaps 384(%[bp]), %%ymm12\n\t"
        "vfmadd231ps %%ymm12, %%ymm8, %%ymm0\n\t"
        "vfmadd231ps %%ymm12, %%ymm9, %%ymm4\n\t"
        "vmovaps 416(%[bp]), %%ymm13\n\t"
        "vfmadd231ps %%ymm13, %%ymm8, %%ymm1\n\t"
        "vfmadd231ps %%ymm13, %%ymm9, %%ymm5\n\t"
        "vmovaps 448(%[bp]), %%ymm14\n\t"
        "vfmadd231ps %%ymm14, %%ymm8, %%ymm2\n\t"
        "vfmadd231ps %%ymm14, %%ymm9, %%ymm6\n\t"
        "vmovaps 480(%[bp]), %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm8, %%ymm3\n\t"
        "vfmadd231ps %%ymm15, %%ymm9, %%ymm7\n\t"
        "vbroadcastss 8(%[ap]), %%ymm8\n\t"
        "vbroadcastss 12(%[ap]), %%ymm9\n\t"
        "vbroadcastss 520(%[ap]), %%ymm10\n\t"
        "vbroadcastss 524(%[ap]), %%ymm11\n\t"
        "vmovaps 512(%[bp]), %%ymm12\n\t"
        "vmovaps 640(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t"
        "vmovaps 544(%[bp]), %%ymm12\n\t"
        "vmovaps 672(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm1\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm5\n\t"
        "vmovaps 576(%[bp]), %%ymm12\n\t"
        "vmovaps 704(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t"
        "vmovaps 608(%[bp]), %%ymm12\n\t"
        "vmovaps 736(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm3\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm7\n\t"
        "vbroadcastss 8(%[as]), %%ymm8\n\t"
        "vbroadcastss 520(%[as]), %%ymm9\n\t"
        "vmovaps 768(%[bp]), %%ymm12\n\t"
        "vfmadd231ps %%ymm12, %%ymm8, %%ymm0\n\t"
        "vfmadd231ps %%ymm12, %%ymm9, %%ymm4\n\t"
        "vmovaps 800(%[bp]), %%ymm13\n\t"
        "vfmadd231ps %%ymm13, %%ymm8, %%ymm1\n\t"
        "vfmadd231ps %%ymm13, %%ymm9, %%ymm5\n\t"
        "vmovaps 832(%[bp]), %%ymm14\n\t"
        "vfmadd231ps %%ymm14, %%ymm8, %%ymm2\n\t"
        "vfmadd231ps %%ymm14, %%ymm9, %%ymm6\n\t"
        "vmovaps 864(%[bp]), %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm8, %%ymm3\n\t"
        "vfmadd231ps %%ymm15, %%ymm9, %%ymm7\n\t"
        "vbroadcastss 16(%[ap]), %%ymm8\n\t"
        "vbroadcastss 20(%[ap]), %%ymm9\n\t"
        "vbroadcastss 528(%[ap]), %%ymm10\n\t"
        "vbroadcastss 532(%[ap]), %%ymm11\n\t"
        "vmovaps 896(%[bp]), %%ymm12\n\t"
        "vmovaps 1024(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t"
        "vmovaps 928(%[bp]), %%ymm12\n\t"
        "vmovaps 1056(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm1\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm5\n\t"
        "vmovaps 960(%[bp]), %%ymm12\n\t"
        "vmovaps 1088(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t"
        "vmovaps 992(%[bp]), %%ymm12\n\t"
        "vmovaps 1120(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm3\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm7\n\t"
        "vbroadcastss 12(%[as]), %%ymm8\n\t"
        "vbroadcastss 524(%[as]), %%ymm9\n\t"
        "vmovaps 1152(%[bp]), %%ymm12\n\t"
        "vfmadd231ps %%ymm12, %%ymm8, %%ymm0\n\t"
        "vfmadd231ps %%ymm12, %%ymm9, %%ymm4\n\t"
        "vmovaps 1184(%[bp]), %%ymm13\n\t"
        "vfmadd231ps %%ymm13, %%ymm8, %%ymm1\n\t"
        "vfmadd231ps %%ymm13, %%ymm9, %%ymm5\n\t"
        "vmovaps 1216(%[bp]), %%ymm14\n\t"
        "vfmadd231ps %%ymm14, %%ymm8, %%ymm2\n\t"
        "vfmadd231ps %%ymm14, %%ymm9, %%ymm6\n\t"
        "vmovaps 1248(%[bp]), %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm8, %%ymm3\n\t"
        "vfmadd231ps %%ymm15, %%ymm9, %%ymm7\n\t"
        "vbroadcastss 24(%[ap]), %%ymm8\n\t"
        "vbroadcastss 28(%[ap]), %%ymm9\n\t"
        "vbroadcastss 536(%[ap]), %%ymm10\n\t"
        "vbroadcastss 540(%[ap]), %%ymm11\n\t"
        "vmovaps 1280(%[bp]), %%ymm12\n\t"
        "vmovaps 1408(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t"
        "vmovaps 1312(%[bp]), %%ymm12\n\t"
        "vmovaps 1440(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm1\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm5\n\t"
        "vmovaps 1344(%[bp]), %%ymm12\n\t"
        "vmovaps 1472(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t"
        "vmovaps 1376(%[bp]), %%ymm12\n\t"
        "vmovaps 1504(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm3\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm7\n\t"
        "addq $1536, %[bp]\n\t"
        "addq $16, %[as]\n\t"
        "addq $32, %[ap]\n\t"
        "decq %[cnt]\n\t"
        "jnz 1b\n\t"
        "vbroadcastss 0(%[as]), %%ymm8\n\t"
        "vbroadcastss 512(%[as]), %%ymm9\n\t"
        "vmovaps 0(%[bp]), %%ymm12\n\t"
        "vfmadd231ps %%ymm12, %%ymm8, %%ymm0\n\t"
        "vfmadd231ps %%ymm12, %%ymm9, %%ymm4\n\t"
        "vmovaps 32(%[bp]), %%ymm13\n\t"
        "vfmadd231ps %%ymm13, %%ymm8, %%ymm1\n\t"
        "vfmadd231ps %%ymm13, %%ymm9, %%ymm5\n\t"
        "vmovaps 64(%[bp]), %%ymm14\n\t"
        "vfmadd231ps %%ymm14, %%ymm8, %%ymm2\n\t"
        "vfmadd231ps %%ymm14, %%ymm9, %%ymm6\n\t"
        "vmovaps 96(%[bp]), %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm8, %%ymm3\n\t"
        "vfmadd231ps %%ymm15, %%ymm9, %%ymm7\n\t"
        "vbroadcastss 0(%[ap]), %%ymm8\n\t"
        "vbroadcastss 4(%[ap]), %%ymm9\n\t"
        "vbroadcastss 512(%[ap]), %%ymm10\n\t"
        "vbroadcastss 516(%[ap]), %%ymm11\n\t"
        "vmovaps 128(%[bp]), %%ymm12\n\t"
        "vmovaps 256(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t"
        "vmovaps 160(%[bp]), %%ymm12\n\t"
        "vmovaps 288(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm1\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm5\n\t"
        "vmovaps 192(%[bp]), %%ymm12\n\t"
        "vmovaps 320(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t"
        "vmovaps 224(%[bp]), %%ymm12\n\t"
        "vmovaps 352(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm3\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm7\n\t"
        "vbroadcastss 4(%[as]), %%ymm8\n\t"
        "vbroadcastss 516(%[as]), %%ymm9\n\t"
        "vmovaps 384(%[bp]), %%ymm12\n\t"
        "vfmadd231ps %%ymm12, %%ymm8, %%ymm0\n\t"
        "vfmadd231ps %%ymm12, %%ymm9, %%ymm4\n\t"
        "vmovaps 416(%[bp]), %%ymm13\n\t"
        "vfmadd231ps %%ymm13, %%ymm8, %%ymm1\n\t"
        "vfmadd231ps %%ymm13, %%ymm9, %%ymm5\n\t"
        "vmovaps 448(%[bp]), %%ymm14\n\t"
        "vfmadd231ps %%ymm14, %%ymm8, %%ymm2\n\t"
        "vfmadd231ps %%ymm14, %%ymm9, %%ymm6\n\t"
        "vmovaps 480(%[bp]), %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm8, %%ymm3\n\t"
        "vfmadd231ps %%ymm15, %%ymm9, %%ymm7\n\t"
        "vbroadcastss 8(%[ap]), %%ymm8\n\t"
        "vbroadcastss 12(%[ap]), %%ymm9\n\t"
        "vbroadcastss 520(%[ap]), %%ymm10\n\t"
        "vbroadcastss 524(%[ap]), %%ymm11\n\t"
        "vmovaps 512(%[bp]), %%ymm12\n\t"
        "vmovaps 640(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t"
        "vmovaps 544(%[bp]), %%ymm12\n\t"
        "vmovaps 672(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm1\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm5\n\t"
        "vmovaps 576(%[bp]), %%ymm12\n\t"
        "vmovaps 704(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t"
        "vmovaps 608(%[bp]), %%ymm12\n\t"
        "vmovaps 736(%[bp]), %%ymm13\n\t"
        "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm9, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm3\n\t"
        "vaddps %%ymm13, %%ymm10, %%ymm14\n\t"
        "vaddps %%ymm12, %%ymm11, %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm7\n\t"
        "vbroadcastss 8(%[as]), %%ymm8\n\t"
        "vbroadcastss 520(%[as]), %%ymm9\n\t"
        "vmovaps 768(%[bp]), %%ymm12\n\t"
        "vfmadd231ps %%ymm12, %%ymm8, %%ymm0\n\t"
        "vfmadd231ps %%ymm12, %%ymm9, %%ymm4\n\t"
        "vmovaps 800(%[bp]), %%ymm13\n\t"
        "vfmadd231ps %%ymm13, %%ymm8, %%ymm1\n\t"
        "vfmadd231ps %%ymm13, %%ymm9, %%ymm5\n\t"
        "vmovaps 832(%[bp]), %%ymm14\n\t"
        "vfmadd231ps %%ymm14, %%ymm8, %%ymm2\n\t"
        "vfmadd231ps %%ymm14, %%ymm9, %%ymm6\n\t"
        "vmovaps 864(%[bp]), %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm8, %%ymm3\n\t"
        "vfmadd231ps %%ymm15, %%ymm9, %%ymm7\n\t"
        "vbroadcastss 12(%[as]), %%ymm8\n\t"
        "vbroadcastss 524(%[as]), %%ymm9\n\t"
        "vmovaps 896(%[bp]), %%ymm12\n\t"
        "vfmadd231ps %%ymm12, %%ymm8, %%ymm0\n\t"
        "vfmadd231ps %%ymm12, %%ymm9, %%ymm4\n\t"
        "vmovaps 928(%[bp]), %%ymm13\n\t"
        "vfmadd231ps %%ymm13, %%ymm8, %%ymm1\n\t"
        "vfmadd231ps %%ymm13, %%ymm9, %%ymm5\n\t"
        "vmovaps 960(%[bp]), %%ymm14\n\t"
        "vfmadd231ps %%ymm14, %%ymm8, %%ymm2\n\t"
        "vfmadd231ps %%ymm14, %%ymm9, %%ymm6\n\t"
        "vmovaps 992(%[bp]), %%ymm15\n\t"
        "vfmadd231ps %%ymm15, %%ymm8, %%ymm3\n\t"
        "vfmadd231ps %%ymm15, %%ymm9, %%ymm7\n\t"
        "vmovups %%ymm0, 0(%[c])\n\t"
        "vmovups %%ymm1, 32(%[c])\n\t"
        "vmovups %%ymm2, 64(%[c])\n\t"
        "vmovups %%ymm3, 96(%[c])\n\t"
        "vmovups %%ymm4, 512(%[c])\n\t"
        "vmovups %%ymm5, 544(%[c])\n\t"
        "vmovups %%ymm6, 576(%[c])\n\t"
        "vmovups %%ymm7, 608(%[c])\n\t"
        : [ap] "+r"(ap), [as] "+r"(as), [bp] "+r"(bp), [cnt] "+r"(cnt)
        : [ne] "r"(ne), [xi] "r"(xi), [c] "r"(c)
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
            wk_pack_panel(B, kh, j);
            #pragma GCC unroll 1
            for (int i = 0; i < WN; i += 2) {
                const float *a = A + (size_t)i * WN + (size_t)kh * WKP;
                wk_pass(a, a + 2 * WP, wk_bp, wk_ne, wk_nxi + i, C + (size_t)i * WN + j);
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
    if (__builtin_expect(((M ^ 128) | (N ^ 128) | (K ^ 128)) == 0, 1)) {
        wk_gemm(A, B, C);
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}
