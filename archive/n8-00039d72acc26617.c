/* Cinna Davis. On aligned input or output panels use the packed two-row B vectors and 64-bit A coefficient path. Other layouts use the fleet 08-pipeline split row schedule. Both routes, including their arithmetic and fallback, recompute the result from the full current inputs, with no data-value tests or persistent state. Original hybrid broadcast prior art is tcb_dna #400 and Davis #426. */
#include <stdint.h>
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
        if ((((uintptr_t)B & 31) == 0)) {
        __asm__ __volatile__(
            "vmovaps 0(%[B]), %%ymm8\n\t"
            "vmovaps 32(%[B]), %%ymm9\n\t"
            "vblendps $170, %%ymm9, %%ymm8, %%ymm6\n\t"
            "vblendps $85, %%ymm9, %%ymm8, %%ymm7\n\t"
            "vpermilps $177, %%ymm7, %%ymm7\n\t"
            "vmovaps -128(%[B]), %%ymm8\n\t"
            "vmovaps -96(%[B]), %%ymm9\n\t"
            "vblendps $170, %%ymm9, %%ymm8, %%ymm0\n\t"
            "vblendps $85, %%ymm9, %%ymm8, %%ymm1\n\t"
            "vpermilps $177, %%ymm1, %%ymm1\n\t"
            "vmovaps -64(%[B]), %%ymm8\n\t"
            "vmovaps -32(%[B]), %%ymm9\n\t"
            "vblendps $170, %%ymm9, %%ymm8, %%ymm2\n\t"
            "vblendps $85, %%ymm9, %%ymm8, %%ymm3\n\t"
            "vpermilps $177, %%ymm3, %%ymm3\n\t"
            "vmovaps 64(%[B]), %%ymm8\n\t"
            "vmovaps 96(%[B]), %%ymm9\n\t"
            "vblendps $170, %%ymm9, %%ymm8, %%ymm4\n\t"
            "vblendps $85, %%ymm9, %%ymm8, %%ymm5\n\t"
            "vpermilps $177, %%ymm5, %%ymm5\n\t"
            "vbroadcastsd -112(%[A]), %%ymm8\n\t"
            "vmulps %%ymm7, %%ymm8, %%ymm9\n\t"
            "vmulps %%ymm6, %%ymm8, %%ymm8\n\t"
            "vbroadcastsd -80(%[A]), %%ymm10\n\t"
            "vmulps %%ymm7, %%ymm10, %%ymm11\n\t"
            "vmulps %%ymm6, %%ymm10, %%ymm10\n\t"
            "vbroadcastsd -48(%[A]), %%ymm12\n\t"
            "vmulps %%ymm7, %%ymm12, %%ymm13\n\t"
            "vmulps %%ymm6, %%ymm12, %%ymm12\n\t"
            "vbroadcastsd -16(%[A]), %%ymm14\n\t"
            "vmulps %%ymm7, %%ymm14, %%ymm15\n\t"
            "vmulps %%ymm6, %%ymm14, %%ymm14\n\t"
            "vbroadcastsd -64(%[A]), %%ymm7\n\t"
            "vfmadd231ps %%ymm0, %%ymm7, %%ymm12\n\t"
            "vfmadd231ps %%ymm1, %%ymm7, %%ymm13\n\t"
            "vbroadcastsd -32(%[A]), %%ymm7\n\t"
            "vfmadd231ps %%ymm0, %%ymm7, %%ymm14\n\t"
            "vfmadd231ps %%ymm1, %%ymm7, %%ymm15\n\t"
            "vbroadcastsd -128(%[A]), %%ymm7\n\t"
            "vfmadd231ps %%ymm0, %%ymm7, %%ymm8\n\t"
            "vfmadd231ps %%ymm1, %%ymm7, %%ymm9\n\t"
            "vbroadcastsd -96(%[A]), %%ymm7\n\t"
            "vfmadd231ps %%ymm0, %%ymm7, %%ymm10\n\t"
            "vfmadd231ps %%ymm1, %%ymm7, %%ymm11\n\t"
            "vbroadcastsd -120(%[A]), %%ymm7\n\t"
            "vfmadd231ps %%ymm2, %%ymm7, %%ymm8\n\t"
            "vfmadd231ps %%ymm3, %%ymm7, %%ymm9\n\t"
            "vbroadcastsd -88(%[A]), %%ymm7\n\t"
            "vfmadd231ps %%ymm2, %%ymm7, %%ymm10\n\t"
            "vfmadd231ps %%ymm3, %%ymm7, %%ymm11\n\t"
            "vbroadcastsd -56(%[A]), %%ymm7\n\t"
            "vfmadd231ps %%ymm2, %%ymm7, %%ymm12\n\t"
            "vfmadd231ps %%ymm3, %%ymm7, %%ymm13\n\t"
            "vbroadcastsd -24(%[A]), %%ymm7\n\t"
            "vfmadd231ps %%ymm2, %%ymm7, %%ymm14\n\t"
            "vfmadd231ps %%ymm3, %%ymm7, %%ymm15\n\t"
            "vbroadcastsd -40(%[A]), %%ymm7\n\t"
            "vfmadd231ps %%ymm4, %%ymm7, %%ymm12\n\t"
            "vfmadd231ps %%ymm5, %%ymm7, %%ymm13\n\t"
            "vbroadcastsd -8(%[A]), %%ymm7\n\t"
            "vfmadd231ps %%ymm4, %%ymm7, %%ymm14\n\t"
            "vfmadd231ps %%ymm5, %%ymm7, %%ymm15\n\t"
            "vbroadcastsd -104(%[A]), %%ymm7\n\t"
            "vfmadd231ps %%ymm4, %%ymm7, %%ymm8\n\t"
            "vfmadd231ps %%ymm5, %%ymm7, %%ymm9\n\t"
            "vbroadcastsd -72(%[A]), %%ymm7\n\t"
            "vfmadd231ps %%ymm4, %%ymm7, %%ymm10\n\t"
            "vfmadd231ps %%ymm5, %%ymm7, %%ymm11\n\t"
            "vpermilps $177, %%ymm9, %%ymm9\n\t"
            "vaddps %%ymm9, %%ymm8, %%ymm8\n\t"
            "vmovups %%ymm8, -128(%[C])\n\t"
            "vpermilps $177, %%ymm11, %%ymm11\n\t"
            "vaddps %%ymm11, %%ymm10, %%ymm10\n\t"
            "vmovups %%ymm10, -96(%[C])\n\t"
            "vpermilps $177, %%ymm13, %%ymm13\n\t"
            "vaddps %%ymm13, %%ymm12, %%ymm12\n\t"
            "vmovups %%ymm12, -64(%[C])\n\t"
            "vpermilps $177, %%ymm15, %%ymm15\n\t"
            "vaddps %%ymm15, %%ymm14, %%ymm14\n\t"
            "vmovups %%ymm14, -32(%[C])\n\t"
            "vbroadcastsd 24(%[A]), %%ymm8\n\t"
            "vmulps %%ymm5, %%ymm8, %%ymm9\n\t"
            "vmulps %%ymm4, %%ymm8, %%ymm8\n\t"
            "vbroadcastsd 56(%[A]), %%ymm10\n\t"
            "vmulps %%ymm5, %%ymm10, %%ymm11\n\t"
            "vmulps %%ymm4, %%ymm10, %%ymm10\n\t"
            "vbroadcastsd 88(%[A]), %%ymm12\n\t"
            "vmulps %%ymm5, %%ymm12, %%ymm13\n\t"
            "vmulps %%ymm4, %%ymm12, %%ymm12\n\t"
            "vbroadcastsd 120(%[A]), %%ymm14\n\t"
            "vmulps %%ymm5, %%ymm14, %%ymm15\n\t"
            "vmulps %%ymm4, %%ymm14, %%ymm14\n\t"
            "vbroadcastsd 72(%[A]), %%ymm7\n\t"
            "vfmadd231ps %%ymm2, %%ymm7, %%ymm12\n\t"
            "vfmadd231ps %%ymm3, %%ymm7, %%ymm13\n\t"
            "vbroadcastsd 104(%[A]), %%ymm7\n\t"
            "vfmadd231ps %%ymm2, %%ymm7, %%ymm14\n\t"
            "vfmadd231ps %%ymm3, %%ymm7, %%ymm15\n\t"
            "vbroadcastsd 8(%[A]), %%ymm7\n\t"
            "vfmadd231ps %%ymm2, %%ymm7, %%ymm8\n\t"
            "vfmadd231ps %%ymm3, %%ymm7, %%ymm9\n\t"
            "vbroadcastsd 40(%[A]), %%ymm7\n\t"
            "vfmadd231ps %%ymm2, %%ymm7, %%ymm10\n\t"
            "vfmadd231ps %%ymm3, %%ymm7, %%ymm11\n\t"
            "vbroadcastsd 0(%[A]), %%ymm7\n\t"
            "vfmadd231ps %%ymm0, %%ymm7, %%ymm8\n\t"
            "vfmadd231ps %%ymm1, %%ymm7, %%ymm9\n\t"
            "vbroadcastsd 32(%[A]), %%ymm7\n\t"
            "vfmadd231ps %%ymm0, %%ymm7, %%ymm10\n\t"
            "vfmadd231ps %%ymm1, %%ymm7, %%ymm11\n\t"
            "vbroadcastsd 64(%[A]), %%ymm7\n\t"
            "vfmadd231ps %%ymm0, %%ymm7, %%ymm12\n\t"
            "vfmadd231ps %%ymm1, %%ymm7, %%ymm13\n\t"
            "vbroadcastsd 96(%[A]), %%ymm7\n\t"
            "vfmadd231ps %%ymm0, %%ymm7, %%ymm14\n\t"
            "vfmadd231ps %%ymm1, %%ymm7, %%ymm15\n\t"
            "vmovaps 0(%[B]), %%ymm0\n\t"
            "vblendps $85, 32(%[B]), %%ymm0, %%ymm7\n\t"
            "vpermilps $177, %%ymm7, %%ymm7\n\t"
            "vbroadcastsd 80(%[A]), %%ymm0\n\t"
            "vfmadd231ps %%ymm6, %%ymm0, %%ymm12\n\t"
            "vfmadd231ps %%ymm7, %%ymm0, %%ymm13\n\t"
            "vbroadcastsd 112(%[A]), %%ymm0\n\t"
            "vfmadd231ps %%ymm6, %%ymm0, %%ymm14\n\t"
            "vfmadd231ps %%ymm7, %%ymm0, %%ymm15\n\t"
            "vbroadcastsd 16(%[A]), %%ymm0\n\t"
            "vfmadd231ps %%ymm6, %%ymm0, %%ymm8\n\t"
            "vfmadd231ps %%ymm7, %%ymm0, %%ymm9\n\t"
            "vbroadcastsd 48(%[A]), %%ymm0\n\t"
            "vfmadd231ps %%ymm6, %%ymm0, %%ymm10\n\t"
            "vfmadd231ps %%ymm7, %%ymm0, %%ymm11\n\t"
            "vpermilps $177, %%ymm9, %%ymm9\n\t"
            "vaddps %%ymm9, %%ymm8, %%ymm8\n\t"
            "vmovups %%ymm8, 0(%[C])\n\t"
            "vpermilps $177, %%ymm11, %%ymm11\n\t"
            "vaddps %%ymm11, %%ymm10, %%ymm10\n\t"
            "vmovups %%ymm10, 32(%[C])\n\t"
            "vpermilps $177, %%ymm13, %%ymm13\n\t"
            "vaddps %%ymm13, %%ymm12, %%ymm12\n\t"
            "vmovups %%ymm12, 64(%[C])\n\t"
            "vpermilps $177, %%ymm15, %%ymm15\n\t"
            "vaddps %%ymm15, %%ymm14, %%ymm14\n\t"
            "vmovups %%ymm14, 96(%[C])\n\t"
            :
            : [A] "r" (ap), [B] "r" (bp), [C] "r" (cp)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7",
              "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15",
              "memory"
        );
            return;
        }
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
            "vmovups 32(%[B]), %%ymm9\n\t"
            "vbroadcastss -112(%[A]), %%ymm11\n\t"
            "vbroadcastss -80(%[A]), %%ymm12\n\t"
            "vbroadcastss -48(%[A]), %%ymm13\n\t"
            "vbroadcastss -16(%[A]), %%ymm14\n\t"
            "vbroadcastss 16(%[A]), %%ymm15\n\t"

            /* Depth 4 */
            "vfmadd231ps %%ymm8, %%ymm11, %%ymm0\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm1\n\t"
            "vbroadcastss 48(%[A]), %%ymm11\n\t"
            "vbroadcastss 80(%[A]), %%ymm12\n\t"
            "vmulps %%ymm8, %%ymm13, %%ymm10\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm3\n\t"
            "vbroadcastss 112(%[A]), %%ymm13\n\t"
            "vbroadcastss -108(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm4\n\t"
            "vfmadd231ps %%ymm8, %%ymm11, %%ymm5\n\t"
            "vbroadcastss -76(%[A]), %%ymm15\n\t"
            "vbroadcastss -44(%[A]), %%ymm11\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm6\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm7\n\t"
            "vbroadcastss -12(%[A]), %%ymm12\n\t"
            "vbroadcastss 20(%[A]), %%ymm13\n\t"
            "vmovups 64(%[B]), %%ymm8\n\t"

            /* Depth 5 */
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
            "vbroadcastss 52(%[A]), %%ymm14\n\t"
            "vbroadcastss 84(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm9, %%ymm11, %%ymm10\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm3\n\t"
            "vbroadcastss 116(%[A]), %%ymm11\n\t"
            "vbroadcastss -104(%[A]), %%ymm12\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
            "vbroadcastss -72(%[A]), %%ymm13\n\t"
            "vbroadcastss -40(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm11, %%ymm7\n\t"
            "vbroadcastss -8(%[A]), %%ymm15\n\t"
            "vbroadcastss 24(%[A]), %%ymm11\n\t"
            "vmovups 96(%[B]), %%ymm9\n\t"

            /* Depth 6 */
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm1\n\t"
            "vbroadcastss 56(%[A]), %%ymm12\n\t"
            "vbroadcastss 88(%[A]), %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm10\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm3\n\t"
            "vbroadcastss 120(%[A]), %%ymm14\n\t"
            "vbroadcastss -100(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm11, %%ymm4\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm5\n\t"
            "vbroadcastss -68(%[A]), %%ymm11\n\t"
            "vbroadcastss -36(%[A]), %%ymm12\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm6\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm7\n\t"
            "vbroadcastss -4(%[A]), %%ymm13\n\t"
            "vbroadcastss 28(%[A]), %%ymm14\n\t"

            /* Depth 7 and output stores */
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm11, %%ymm1\n\t"
            "vbroadcastss 60(%[A]), %%ymm15\n\t"
            "vbroadcastss 92(%[A]), %%ymm11\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm10\n\t"
            "vaddps %%ymm10, %%ymm2, %%ymm2\n\t"
            "vmovups %%ymm0, -128(%[C])\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"
            "vmovups %%ymm1, -96(%[C])\n\t"
            "vbroadcastss 124(%[A]), %%ymm12\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm4\n\t"
            "vmovups %%ymm2, -64(%[C])\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm5\n\t"
            "vmovups %%ymm3, -32(%[C])\n\t"
            "vfmadd231ps %%ymm9, %%ymm11, %%ymm6\n\t"
            "vmovups %%ymm4, 0(%[C])\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm7\n\t"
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
