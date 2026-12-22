/* Adapted from kosters, AutoPrize entry #172: https://autoprize.org/api/submission?id=172
 * Compute the final two depths as an independent rank-two outer-product update on every row, issuing those products through a rolling block of temporary registers as the leading dot products finish.
 */
#include <stddef.h>
#include <immintrin.h>

static __attribute__((noinline, cold)) void gemm_fallback(
    const float * restrict A, const float * restrict B, float * restrict C,
    int M, int N, int K) {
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
void challenge_gemm(const float * restrict A, const float * restrict B, float * restrict C,
                    int M, int N, int K) {
#if defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(M == 8 && N == 8 && K == 8, 1)) {
        float *cp = C + 32;
        __asm__ __volatile__ (
            "vmovups   -128(%[B]), %%ymm8\n\t"
            "vbroadcastf128  -128(%[A]), %%ymm10\n\t"
            "vbroadcastf128 -96(%[A]), %%ymm11\n\t"
            "vbroadcastss  -64(%[A]), %%ymm14\n\t"
            "vbroadcastss  -32(%[A]), %%ymm15\n\t"
            "vmovups  -96(%[B]), %%ymm9\n\t"
            "vpermilps $0x00, %%ymm10, %%ymm12\n\t"
            "vpermilps $0x00, %%ymm11, %%ymm13\n\t"
            "vmulps %%ymm8, %%ymm12, %%ymm0\n\t"
            "vmulps %%ymm8, %%ymm13, %%ymm1\n\t"
            "vmulps %%ymm8, %%ymm14, %%ymm2\n\t"
            "vbroadcastss   0(%[A]), %%ymm12\n\t"
            "vmulps %%ymm8, %%ymm15, %%ymm3\n\t"
            "vbroadcastss  32(%[A]), %%ymm13\n\t"
            "vmulps %%ymm8, %%ymm12, %%ymm4\n\t"
            "vbroadcastss  64(%[A]), %%ymm14\n\t"
            "vmulps %%ymm8, %%ymm13, %%ymm5\n\t"
            "vbroadcastss  96(%[A]), %%ymm15\n\t"
            "vmulps %%ymm8, %%ymm14, %%ymm6\n\t"
            "vmulps %%ymm8, %%ymm15, %%ymm7\n\t"
            "vmovups  -64(%[B]), %%ymm8\n\t"
            "vpermilps $0x55, %%ymm10, %%ymm12\n\t"
            "vpermilps $0x55, %%ymm11, %%ymm13\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm0\n\t"
            "vbroadcastss -60(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm1\n\t"
            "vbroadcastss -28(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm2\n\t"
            "vbroadcastss   4(%[A]), %%ymm12\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss  36(%[A]), %%ymm13\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm4\n\t"
            "vbroadcastss  68(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm5\n\t"
            "vbroadcastss  100(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"
            "vmovups -32(%[B]), %%ymm9\n\t"
            "vpermilps $0xaa, %%ymm10, %%ymm12\n\t"
            "vpermilps $0xaa, %%ymm11, %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
            "vbroadcastss -56(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm1\n\t"
            "vbroadcastss -24(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm2\n\t"
            "vbroadcastss   8(%[A]), %%ymm12\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm3\n\t"
            "vbroadcastss  40(%[A]), %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm4\n\t"
            "vbroadcastss  72(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm5\n\t"
            "vbroadcastss  104(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm7\n\t"
            "vmovups 0(%[B]), %%ymm8\n\t"
            "vpermilps $0xff, %%ymm10, %%ymm12\n\t"
            "vpermilps $0xff, %%ymm11, %%ymm13\n\t"
            "vbroadcastf128 -112(%[A]), %%ymm10\n\t"
            "vbroadcastf128  -80(%[A]), %%ymm11\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm0\n\t"
            "vbroadcastss -52(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm1\n\t"
            "vbroadcastss -20(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm2\n\t"
            "vbroadcastss   12(%[A]), %%ymm12\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss  44(%[A]), %%ymm13\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm4\n\t"
            "vbroadcastss  76(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm5\n\t"
            "vbroadcastss  108(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"
            "vmovups  32(%[B]), %%ymm9\n\t"
            "vpermilps $0x00, %%ymm10, %%ymm12\n\t"
            "vpermilps $0x00, %%ymm11, %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
            "vbroadcastss -48(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm1\n\t"
            "vbroadcastss -16(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm2\n\t"
            "vbroadcastss   16(%[A]), %%ymm12\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm3\n\t"
            "vbroadcastss  48(%[A]), %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm4\n\t"
            "vbroadcastss  80(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm5\n\t"
            "vbroadcastss  112(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm7\n\t"
            "vmovups 64(%[B]), %%ymm8\n\t"
            "vpermilps $0x55, %%ymm10, %%ymm12\n\t"
            "vpermilps $0x55, %%ymm11, %%ymm13\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm0\n\t"
            "vbroadcastss -44(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm1\n\t"
            "vbroadcastss -12(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm2\n\t"
            "vbroadcastss   20(%[A]), %%ymm12\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss  52(%[A]), %%ymm13\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm4\n\t"
            "vbroadcastss  84(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm5\n\t"
            "vbroadcastss  116(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"
            "vmovups 64(%[B]), %%ymm8\n\t"
            "vmovups 96(%[B]), %%ymm9\n\t"
            "vbroadcastss -104(%[A]), %%ymm10\n\t"
            "vmulps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vbroadcastss -100(%[A]), %%ymm11\n\t"
            "vfmadd231ps %%ymm9, %%ymm11, %%ymm10\n\t"
            "vaddps %%ymm0, %%ymm10, %%ymm0\n\t"
            "vmovups %%ymm0, -128(%[C])\n\t"
            "vbroadcastss 88(%[A]), %%ymm10\n\t"
            "vmulps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vbroadcastss 92(%[A]), %%ymm11\n\t"
            "vfmadd231ps %%ymm9, %%ymm11, %%ymm10\n\t"
            "vaddps %%ymm6, %%ymm10, %%ymm6\n\t"
            "vmovups %%ymm6, 64(%[C])\n\t"
            "vbroadcastss -40(%[A]), %%ymm10\n\t"
            "vmulps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vbroadcastss -36(%[A]), %%ymm11\n\t"
            "vfmadd231ps %%ymm9, %%ymm11, %%ymm10\n\t"
            "vaddps %%ymm2, %%ymm10, %%ymm2\n\t"
            "vmovups %%ymm2, -64(%[C])\n\t"
            "vbroadcastss 24(%[A]), %%ymm10\n\t"
            "vmulps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vbroadcastss 28(%[A]), %%ymm11\n\t"
            "vfmadd231ps %%ymm9, %%ymm11, %%ymm10\n\t"
            "vaddps %%ymm4, %%ymm10, %%ymm4\n\t"
            "vmovups %%ymm4, 0(%[C])\n\t"
            "vbroadcastss 120(%[A]), %%ymm10\n\t"
            "vmulps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vbroadcastss 124(%[A]), %%ymm11\n\t"
            "vfmadd231ps %%ymm9, %%ymm11, %%ymm10\n\t"
            "vaddps %%ymm7, %%ymm10, %%ymm7\n\t"
            "vmovups %%ymm7, 96(%[C])\n\t"
            "vbroadcastss -72(%[A]), %%ymm10\n\t"
            "vmulps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vbroadcastss -68(%[A]), %%ymm11\n\t"
            "vfmadd231ps %%ymm9, %%ymm11, %%ymm10\n\t"
            "vaddps %%ymm1, %%ymm10, %%ymm1\n\t"
            "vmovups %%ymm1, -96(%[C])\n\t"
            "vbroadcastss 56(%[A]), %%ymm10\n\t"
            "vmulps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vbroadcastss 60(%[A]), %%ymm11\n\t"
            "vfmadd231ps %%ymm9, %%ymm11, %%ymm10\n\t"
            "vaddps %%ymm5, %%ymm10, %%ymm5\n\t"
            "vmovups %%ymm5, 32(%[C])\n\t"
            "vbroadcastss -8(%[A]), %%ymm10\n\t"
            "vmulps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vbroadcastss -4(%[A]), %%ymm11\n\t"
            "vfmadd231ps %%ymm9, %%ymm11, %%ymm10\n\t"
            "vaddps %%ymm3, %%ymm10, %%ymm3\n\t"
            "vmovups %%ymm3, -32(%[C])\n\t"
            :
            : [A] "r" (A+32), [B] "r" (B+32), [C] "r" (cp)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15",
              "cc","memory"
        );
        #undef HYB8
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}
