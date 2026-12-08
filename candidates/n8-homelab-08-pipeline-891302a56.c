/*
 * Based on the hybrid broadcast and B lookahead in tcb_dna, AutoPrize #400:
 * https://autoprize.org/api/submission?id=400
 * Depth-split precedent: Davis, AutoPrize #426:
 * https://autoprize.org/api/submission?id=426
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
void challenge_gemm(const float *restrict A, const float *restrict B, float *restrict C,
                    int M, int N, int K)
{
#if defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 8) | (N ^ 8) | (K ^ 8)) == 0, 1)) {
        const float *ap = A + 32;
        const float *bp = B + 32;
        float *cp = C + 32;
        __asm__ __volatile__(

            /* Load the first A quartets and the initial B row pair. */
            "vmovups -128(%[B]), %%ymm8\n\t"
            "vbroadcastf128 -128(%[A]), %%ymm10\n\t"
            "vbroadcastf128 -96(%[A]), %%ymm11\n\t"
            "vbroadcastss -64(%[A]), %%ymm14\n\t"
            "vbroadcastss -32(%[A]), %%ymm15\n\t"
            "vpermilps $0x00, %%ymm10, %%ymm12\n\t"
            "vpermilps $0x00, %%ymm11, %%ymm13\n\t"
            "vmovups -96(%[B]), %%ymm9\n\t"

            /* Depth 0 */
            "vmulps %%ymm8, %%ymm14, %%ymm2\n\t"
            "vbroadcastss 0(%[A]), %%ymm14\n\t"
            "vmulps %%ymm8, %%ymm15, %%ymm3\n\t"
            "vbroadcastss 32(%[A]), %%ymm15\n\t"
            "vmulps %%ymm8, %%ymm12, %%ymm0\n\t"
            "vbroadcastss 64(%[A]), %%ymm12\n\t"
            "vmulps %%ymm8, %%ymm13, %%ymm1\n\t"
            "vbroadcastss 96(%[A]), %%ymm13\n\t"
            "vmulps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vbroadcastss -60(%[A]), %%ymm14\n\t"
            "vmulps %%ymm8, %%ymm15, %%ymm5\n\t"
            "vbroadcastss -28(%[A]), %%ymm15\n\t"
            "vmulps %%ymm8, %%ymm12, %%ymm6\n\t"
            "vpermilps $0x55, %%ymm10, %%ymm12\n\t"
            "vmulps %%ymm8, %%ymm13, %%ymm7\n\t"
            "vpermilps $0x55, %%ymm11, %%ymm13\n\t"

            /* Depth 1 */
            "vmovups -64(%[B]), %%ymm8\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm2\n\t"
            "vbroadcastss 4(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss 36(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm0\n\t"
            "vbroadcastss 68(%[A]), %%ymm12\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm1\n\t"
            "vbroadcastss 100(%[A]), %%ymm13\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm4\n\t"
            "vbroadcastss -56(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm5\n\t"
            "vbroadcastss -24(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm6\n\t"
            "vpermilps $0xaa, %%ymm10, %%ymm12\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm7\n\t"
            "vpermilps $0xaa, %%ymm11, %%ymm13\n\t"

            /* Depth 2 */
            "vmovups -32(%[B]), %%ymm9\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm2\n\t"
            "vbroadcastss 8(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm3\n\t"
            "vbroadcastss 40(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
            "vbroadcastss 72(%[A]), %%ymm12\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm1\n\t"
            "vbroadcastss 104(%[A]), %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vbroadcastss -52(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm5\n\t"
            "vbroadcastss -20(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm6\n\t"
            "vpermilps $0xff, %%ymm10, %%ymm12\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm7\n\t"
            "vpermilps $0xff, %%ymm11, %%ymm13\n\t"

            /* Depth 3 */
            "vmovups 0(%[B]), %%ymm8\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm2\n\t"
            "vbroadcastss 12(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastf128 -112(%[A]), %%ymm10\n\t"
            "vbroadcastf128 -80(%[A]), %%ymm11\n\t"
            "vbroadcastss 44(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm0\n\t"
            "vbroadcastss 76(%[A]), %%ymm12\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm1\n\t"
            "vbroadcastss 108(%[A]), %%ymm13\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm5\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm7\n\t"

            /* Prepare the second-half A broadcasts. */
            "vbroadcastss -48(%[A]), %%ymm14\n\t"
            "vbroadcastss -16(%[A]), %%ymm15\n\t"

            /* Depth 4 */
            "vmovups 32(%[B]), %%ymm9\n\t"
            "vmulps %%ymm8, %%ymm14, %%ymm12\n\t"
            "vpermilps $0x00, %%ymm10, %%ymm14\n\t"
            "vmulps %%ymm8, %%ymm15, %%ymm13\n\t"
            "vpermilps $0x00, %%ymm11, %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm0\n\t"
            "vbroadcastss 16(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm1\n\t"
            "vbroadcastss 48(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vbroadcastss 80(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm5\n\t"
            "vbroadcastss 112(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
            "vbroadcastss -44(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm7\n\t"
            "vbroadcastss -12(%[A]), %%ymm15\n\t"

            /* Depth 5 */
            "vmovups 64(%[B]), %%ymm8\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm12\n\t"
            "vpermilps $0x55, %%ymm10, %%ymm14\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm13\n\t"
            "vpermilps $0x55, %%ymm11, %%ymm15\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm0\n\t"
            "vbroadcastss 20(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
            "vbroadcastss 52(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm4\n\t"
            "vbroadcastss 84(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm5\n\t"
            "vbroadcastss 116(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm6\n\t"
            "vbroadcastss -40(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"
            "vbroadcastss -8(%[A]), %%ymm15\n\t"

            /* Depth 6 */
            "vmovups 96(%[B]), %%ymm9\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm12\n\t"
            "vpermilps $0xaa, %%ymm10, %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm13\n\t"
            "vpermilps $0xaa, %%ymm11, %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm0\n\t"
            "vbroadcastss 24(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm1\n\t"
            "vbroadcastss 56(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vbroadcastss 88(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm5\n\t"
            "vbroadcastss 120(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
            "vbroadcastss -36(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm7\n\t"
            "vbroadcastss -4(%[A]), %%ymm15\n\t"

            /* Depth 7 and output stores */
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm12\n\t"
            "vaddps %%ymm12, %%ymm2, %%ymm2\n\t"
            "vpermilps $0xff, %%ymm10, %%ymm14\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm13\n\t"
            "vaddps %%ymm13, %%ymm3, %%ymm3\n\t"
            "vpermilps $0xff, %%ymm11, %%ymm15\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm0\n\t"
            "vmovups %%ymm2, -64(%[C])\n\t"
            "vbroadcastss 28(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
            "vmovups %%ymm3, -32(%[C])\n\t"
            "vbroadcastss 60(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm4\n\t"
            "vmovups %%ymm0, -128(%[C])\n\t"
            "vbroadcastss 92(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm5\n\t"
            "vmovups %%ymm1, -96(%[C])\n\t"
            "vbroadcastss 124(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm6\n\t"
            "vmovups %%ymm4, 0(%[C])\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"
            "vmovups %%ymm5, 32(%[C])\n\t"
            "vmovups %%ymm6, 64(%[C])\n\t"
            "vmovups %%ymm7, 96(%[C])\n\t"
            :
            : [A] "r" (ap), [B] "r" (bp), [C] "r" (cp)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7",
              "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15",
              "memory"
        );
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}
