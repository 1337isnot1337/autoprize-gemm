/*
 * FP32 row-major C = A * B.
 * Grouped A rows at depths 0 through 7: 2, 3, 4, 3, 3, 2, 2, 2.
 * Row 0 reuses YMM0 for depths 3 through 7.
 * Row 1 reuses YMM1 for depths 4 through 7.
 * A quartet broadcasts and the compact, double-buffered B schedule follow
 * froid, AutoPrize #516 (froid-zen3-bf128-3row-n8-v3):
 * https://autoprize.org/api/submission?id=516
 * Rolling cross-depth preparation also follows tcb_dna, AutoPrize #400:
 * https://autoprize.org/api/submission?id=400
 * Reusing a spent A quartet register for an independent depth sum follows
 * Davis, AutoPrize #426: https://autoprize.org/api/submission?id=426
 */
#include <stddef.h>

static __attribute__((noinline, cold)) void gemm_fallback(
    const float *restrict A, const float *restrict B, float *restrict C,
    int M, int N, int K)
{
    if (M <= 0 || N <= 0)
        return;

    for (int i = 0; i < M; ++i) {
        float *ci = C + (size_t)i * N;
        for (int j = 0; j < N; ++j)
            ci[j] = 0.0f;
        if (K <= 0)
            continue;

        const float *ai = A + (size_t)i * K;
        for (int k = 0; k < K; ++k) {
            const float *bk = B + (size_t)k * N;
            for (int j = 0; j < N; ++j)
                ci[j] += ai[k] * bk[j];
        }
    }
}

__attribute__((aligned(64)))
void challenge_gemm(const float *restrict A, const float *restrict B,
                    float *restrict C, int M, int N, int K)
{
#if defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 8) | (N ^ 8) | (K ^ 8)) == 0, 1)) {
        const float *ap = A + 32;
        const float *bp = B + 32;
        float *cp = C + 32;
        __asm__ __volatile__(

            /* Preload the first B row and prepare the first A coefficients. */
            "vmovups        -128(%[b]), %%ymm6\n\t"
            "vbroadcastf128 -128(%[a]), %%ymm0\n\t"
            "vbroadcastf128 -96(%[a]), %%ymm1\n\t"
            "vshufps        $0x00, %%ymm0, %%ymm0, %%ymm5\n\t"
            "vshufps        $0x00, %%ymm1, %%ymm1, %%ymm4\n\t"
            "vbroadcastss   -64(%[a]), %%ymm3\n\t"
            "vbroadcastss   -32(%[a]), %%ymm2\n\t"

            /* Depth 0: 2 grouped A rows. */
            "vmulps         %%ymm6, %%ymm5, %%ymm8\n\t"
            "vbroadcastss   0(%[a]), %%ymm5\n\t"
            "vmulps         %%ymm6, %%ymm4, %%ymm9\n\t"
            "vbroadcastss   32(%[a]), %%ymm4\n\t"
            "vmovups        -96(%[b]), %%ymm7\n\t"
            "vmulps         %%ymm6, %%ymm3, %%ymm10\n\t"
            "vbroadcastss   64(%[a]), %%ymm3\n\t"
            "vmulps         %%ymm6, %%ymm2, %%ymm11\n\t"
            "vbroadcastss   96(%[a]), %%ymm2\n\t"
            "vmulps         %%ymm6, %%ymm5, %%ymm12\n\t"
            "vshufps        $0x55, %%ymm0, %%ymm0, %%ymm5\n\t"
            "vmulps         %%ymm6, %%ymm4, %%ymm13\n\t"
            "vshufps        $0x55, %%ymm1, %%ymm1, %%ymm4\n\t"
            "vmulps         %%ymm6, %%ymm3, %%ymm14\n\t"
            "vmulps         %%ymm6, %%ymm2, %%ymm15\n\t"

            /* Depth 1: 3 grouped A rows. */
            "vbroadcastf128 -60(%[a]), %%ymm2\n\t"
            "vshufps        $0x00, %%ymm2, %%ymm2, %%ymm3\n\t"
            "vfmadd231ps    %%ymm7, %%ymm5, %%ymm8\n\t"
            "vbroadcastss   -28(%[a]), %%ymm5\n\t"
            "vfmadd231ps    %%ymm7, %%ymm4, %%ymm9\n\t"
            "vbroadcastss   4(%[a]), %%ymm4\n\t"
            "vmovups        -64(%[b]), %%ymm6\n\t"
            "vfmadd231ps    %%ymm7, %%ymm3, %%ymm10\n\t"
            "vbroadcastss   36(%[a]), %%ymm3\n\t"
            "vfmadd231ps    %%ymm7, %%ymm5, %%ymm11\n\t"
            "vbroadcastss   68(%[a]), %%ymm5\n\t"
            "vfmadd231ps    %%ymm7, %%ymm4, %%ymm12\n\t"
            "vbroadcastss   100(%[a]), %%ymm4\n\t"
            "vfmadd231ps    %%ymm7, %%ymm3, %%ymm13\n\t"
            "vshufps        $0xaa, %%ymm0, %%ymm0, %%ymm3\n\t"
            "vshufps        $0xaa, %%ymm1, %%ymm1, %%ymm0\n\t"
            "vfmadd231ps    %%ymm7, %%ymm5, %%ymm14\n\t"
            "vshufps        $0x55, %%ymm2, %%ymm2, %%ymm5\n\t"
            "vfmadd231ps    %%ymm7, %%ymm4, %%ymm15\n\t"

            /* Depth 2: 4 grouped A rows. */
            "vfmadd231ps    %%ymm6, %%ymm3, %%ymm8\n\t"
            "vbroadcastf128 -24(%[a]), %%ymm3\n\t"
            "vshufps        $0x00, %%ymm3, %%ymm3, %%ymm4\n\t"
            "vfmadd231ps    %%ymm6, %%ymm0, %%ymm9\n\t"
            "vbroadcastss   8(%[a]), %%ymm0\n\t"
            "vmovups        -32(%[b]), %%ymm7\n\t"
            "vfmadd231ps    %%ymm6, %%ymm5, %%ymm10\n\t"
            "vbroadcastss   40(%[a]), %%ymm5\n\t"
            "vfmadd231ps    %%ymm6, %%ymm4, %%ymm11\n\t"
            "vbroadcastss   72(%[a]), %%ymm4\n\t"
            "vfmadd231ps    %%ymm6, %%ymm0, %%ymm12\n\t"
            "vbroadcastss   104(%[a]), %%ymm0\n\t"
            "vfmadd231ps    %%ymm6, %%ymm5, %%ymm13\n\t"
            "vbroadcastss   -116(%[a]), %%ymm5\n\t"
            "vfmadd231ps    %%ymm6, %%ymm4, %%ymm14\n\t"
            "vshufps        $0xff, %%ymm1, %%ymm1, %%ymm4\n\t"
            "vshufps        $0xaa, %%ymm2, %%ymm2, %%ymm1\n\t"
            "vfmadd231ps    %%ymm6, %%ymm0, %%ymm15\n\t"

            /* Depth 3: 3 grouped A rows. */
            /* Row 0: seed the second sum in spent YMM0. */
            "vmulps         %%ymm7, %%ymm5, %%ymm0\n\t"
            "vshufps        $0x55, %%ymm3, %%ymm3, %%ymm5\n\t"
            "vfmadd231ps    %%ymm7, %%ymm4, %%ymm9\n\t"
            "vbroadcastss   12(%[a]), %%ymm4\n\t"
            "vmovups        0(%[b]), %%ymm6\n\t"
            "vfmadd231ps    %%ymm7, %%ymm1, %%ymm10\n\t"
            "vbroadcastss   44(%[a]), %%ymm1\n\t"
            "vfmadd231ps    %%ymm7, %%ymm5, %%ymm11\n\t"
            "vbroadcastss   76(%[a]), %%ymm5\n\t"
            "vfmadd231ps    %%ymm7, %%ymm4, %%ymm12\n\t"
            "vbroadcastss   108(%[a]), %%ymm4\n\t"
            "vfmadd231ps    %%ymm7, %%ymm1, %%ymm13\n\t"
            "vfmadd231ps    %%ymm7, %%ymm5, %%ymm14\n\t"
            "vbroadcastss   -80(%[a]), %%ymm5\n\t"
            "vfmadd231ps    %%ymm7, %%ymm4, %%ymm15\n\t"

            /* Depth 4: 3 grouped A rows. */
            "vbroadcastss   -112(%[a]), %%ymm4\n\t"
            /* Row 1: seed the second sum in spent YMM1. */
            "vmulps         %%ymm6, %%ymm5, %%ymm1\n\t"
            "vshufps        $0xff, %%ymm2, %%ymm2, %%ymm5\n\t"
            "vshufps        $0xaa, %%ymm3, %%ymm3, %%ymm2\n\t"
            "vfmadd231ps    %%ymm6, %%ymm4, %%ymm0\n\t"
            "vbroadcastf128 16(%[a]), %%ymm4\n\t"
            "vshufps        $0x00, %%ymm4, %%ymm4, %%ymm3\n\t"
            "vmovups        32(%[b]), %%ymm7\n\t"
            "vfmadd231ps    %%ymm6, %%ymm5, %%ymm10\n\t"
            "vbroadcastss   48(%[a]), %%ymm5\n\t"
            "vfmadd231ps    %%ymm6, %%ymm2, %%ymm11\n\t"
            "vbroadcastss   80(%[a]), %%ymm2\n\t"
            "vfmadd231ps    %%ymm6, %%ymm3, %%ymm12\n\t"
            "vbroadcastss   112(%[a]), %%ymm3\n\t"
            "vfmadd231ps    %%ymm6, %%ymm5, %%ymm13\n\t"
            "vbroadcastss   -108(%[a]), %%ymm5\n\t"
            "vfmadd231ps    %%ymm6, %%ymm2, %%ymm14\n\t"
            "vbroadcastss   -76(%[a]), %%ymm2\n\t"
            "vfmadd231ps    %%ymm6, %%ymm3, %%ymm15\n\t"

            /* Depth 5: 2 grouped A rows. */
            "vbroadcastss   -44(%[a]), %%ymm3\n\t"
            "vfmadd231ps    %%ymm7, %%ymm5, %%ymm0\n\t"
            "vbroadcastss   -12(%[a]), %%ymm5\n\t"
            "vfmadd231ps    %%ymm7, %%ymm2, %%ymm1\n\t"
            "vshufps        $0x55, %%ymm4, %%ymm4, %%ymm2\n\t"
            "vmovups        64(%[b]), %%ymm6\n\t"
            "vfmadd231ps    %%ymm7, %%ymm3, %%ymm10\n\t"
            "vfmadd231ps    %%ymm7, %%ymm5, %%ymm11\n\t"
            "vfmadd231ps    %%ymm7, %%ymm2, %%ymm12\n\t"
            "vbroadcastf128 52(%[a]), %%ymm2\n\t"
            "vshufps        $0x00, %%ymm2, %%ymm2, %%ymm5\n\t"
            "vbroadcastss   84(%[a]), %%ymm3\n\t"
            "vfmadd231ps    %%ymm7, %%ymm5, %%ymm13\n\t"
            "vbroadcastss   116(%[a]), %%ymm5\n\t"
            "vfmadd231ps    %%ymm7, %%ymm3, %%ymm14\n\t"
            "vbroadcastss   -104(%[a]), %%ymm3\n\t"
            "vfmadd231ps    %%ymm7, %%ymm5, %%ymm15\n\t"

            /* Depth 6: 2 grouped A rows. */
            "vbroadcastss   -72(%[a]), %%ymm5\n\t"
            "vfmadd231ps    %%ymm6, %%ymm3, %%ymm0\n\t"
            "vbroadcastss   -40(%[a]), %%ymm3\n\t"
            "vfmadd231ps    %%ymm6, %%ymm5, %%ymm1\n\t"
            "vbroadcastss   -8(%[a]), %%ymm5\n\t"
            "vmovups        96(%[b]), %%ymm7\n\t"
            "vfmadd231ps    %%ymm6, %%ymm3, %%ymm10\n\t"
            "vshufps        $0xaa, %%ymm4, %%ymm4, %%ymm3\n\t"
            "vfmadd231ps    %%ymm6, %%ymm5, %%ymm11\n\t"
            "vshufps        $0x55, %%ymm2, %%ymm2, %%ymm5\n\t"
            "vfmadd231ps    %%ymm6, %%ymm3, %%ymm12\n\t"
            "vbroadcastss   88(%[a]), %%ymm3\n\t"
            "vfmadd231ps    %%ymm6, %%ymm5, %%ymm13\n\t"
            "vbroadcastss   120(%[a]), %%ymm5\n\t"
            "vfmadd231ps    %%ymm6, %%ymm3, %%ymm14\n\t"
            "vbroadcastss   -100(%[a]), %%ymm3\n\t"
            "vfmadd231ps    %%ymm6, %%ymm5, %%ymm15\n\t"

            /* Depth 7: 2 grouped A rows. */
            "vbroadcastss   -68(%[a]), %%ymm5\n\t"
            "vfmadd231ps    %%ymm7, %%ymm3, %%ymm0\n\t"
            "vaddps         %%ymm0, %%ymm8, %%ymm8\n\t"
            "vbroadcastss   -36(%[a]), %%ymm3\n\t"
            "vbroadcastss   -4(%[a]), %%ymm0\n\t"
            "vfmadd231ps    %%ymm7, %%ymm5, %%ymm1\n\t"
            "vaddps         %%ymm1, %%ymm9, %%ymm9\n\t"
            "vshufps        $0xff, %%ymm4, %%ymm4, %%ymm5\n\t"
            "vshufps        $0xaa, %%ymm2, %%ymm2, %%ymm4\n\t"
            "vfmadd231ps    %%ymm7, %%ymm3, %%ymm10\n\t"
            "vmovups        %%ymm8, -128(%[c])\n\t"
            "vbroadcastss   92(%[a]), %%ymm3\n\t"
            "vfmadd231ps    %%ymm7, %%ymm0, %%ymm11\n\t"
            "vmovups        %%ymm9, -96(%[c])\n\t"
            "vbroadcastss   124(%[a]), %%ymm2\n\t"
            "vfmadd231ps    %%ymm7, %%ymm5, %%ymm12\n\t"
            "vmovups        %%ymm10, -64(%[c])\n\t"
            "vfmadd231ps    %%ymm7, %%ymm4, %%ymm13\n\t"
            "vmovups        %%ymm11, -32(%[c])\n\t"
            "vfmadd231ps    %%ymm7, %%ymm3, %%ymm14\n\t"
            "vmovups        %%ymm12, 0(%[c])\n\t"
            "vfmadd231ps    %%ymm7, %%ymm2, %%ymm15\n\t"
            "vmovups        %%ymm13, 32(%[c])\n\t"
            "vmovups        %%ymm14, 64(%[c])\n\t"
            "vmovups        %%ymm15, 96(%[c])\n\t"
            :
            : [a] "r" (ap), [b] "r" (bp), [c] "r" (cp)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7",
              "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15",
              "memory"
        );
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}
