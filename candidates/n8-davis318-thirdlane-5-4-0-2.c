/* Derived from our #318 (https://autoprize.org/api/submission?id=318), which credits kosters #172.
 * Switch to one B register in the final depths and give its second register to a third independent row reduction. */
/* Adapted from kosters, AutoPrize entry #172: https://autoprize.org/api/submission?id=172
 * Split selected output-row dot products into independently scheduled partial sums; release quartet registers after the first four depths.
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
    if (__builtin_expect(((M ^ 8) | (N ^ 8) | (K ^ 8)) == 0, 1)) {
        const float *ap = A;
        const float *bp = B;
        float *cp = C + 32;
        __asm__ __volatile__ (
            "vmovups   0(%[B]), %%ymm8\n\t"
            "vbroadcastf128  0(%[A]), %%ymm10\n\t"
            "vbroadcastf128 32(%[A]), %%ymm11\n\t"
            "vbroadcastss  64(%[A]), %%ymm14\n\t"
            "vbroadcastss  96(%[A]), %%ymm15\n\t"
            "vmovups  32(%[B]), %%ymm9\n\t"
            "vpermilps $0x00, %%ymm10, %%ymm12\n\t"
            "vpermilps $0x00, %%ymm11, %%ymm13\n\t"
            "vmulps %%ymm8, %%ymm12, %%ymm0\n\t"
            "addq $128, %[A]\n\t"
            "addq $128, %[B]\n\t"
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
            "vbroadcastss -64+4*1(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm1\n\t"
            "vbroadcastss -32+4*1(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm2\n\t"
            "vbroadcastss   0+4*1(%[A]), %%ymm12\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss  32+4*1(%[A]), %%ymm13\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm4\n\t"
            "vbroadcastss  64+4*1(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm5\n\t"
            "vbroadcastss  96+4*1(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"
            "vmovups -32(%[B]), %%ymm9\n\t"
            "vpermilps $0xaa, %%ymm10, %%ymm12\n\t"
            "vpermilps $0xaa, %%ymm11, %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
            "vbroadcastss -64+4*2(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm1\n\t"
            "vbroadcastss -32+4*2(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm2\n\t"
            "vbroadcastss   0+4*2(%[A]), %%ymm12\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm3\n\t"
            "vbroadcastss  32+4*2(%[A]), %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm4\n\t"
            "vbroadcastss  64+4*2(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm5\n\t"
            "vbroadcastss  96+4*2(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm7\n\t"
            "vmovups 0(%[B]), %%ymm8\n\t"
            "vpermilps $0xff, %%ymm10, %%ymm12\n\t"
            "vpermilps $0xff, %%ymm11, %%ymm13\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm0\n\t"
            "vbroadcastss -64+12(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm1\n\t"
            "vbroadcastss -32+12(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm2\n\t"
            "vbroadcastss   0+12(%[A]), %%ymm12\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss  32+12(%[A]), %%ymm13\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm4\n\t"
            "vbroadcastss  64+12(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm5\n\t"
            "vbroadcastss  96+12(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"
            "vbroadcastss -112(%[A]), %%ymm12\n\t"
            "vbroadcastss -80(%[A]), %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
            "vbroadcastss -64+4*4(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm1\n\t"
            "vbroadcastss -32+4*4(%[A]), %%ymm15\n\t"
            "vmulps %%ymm8, %%ymm14, %%ymm10\n\t"
            "vbroadcastss   0+4*4(%[A]), %%ymm12\n\t"
            "vmulps %%ymm8, %%ymm15, %%ymm11\n\t"
            "vbroadcastss  32+4*4(%[A]), %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm4\n\t"
            "vbroadcastss  64+4*4(%[A]), %%ymm14\n\t"
            "vmulps %%ymm8, %%ymm13, %%ymm9\n\t"
            "vbroadcastss  96+4*4(%[A]), %%ymm15\n\t"
            "vmovups 32(%[B]), %%ymm8\n\t"
            "vfmadd231ps 0(%[B]), %%ymm14, %%ymm6\n\t"
            "vfmadd231ps 0(%[B]), %%ymm15, %%ymm7\n\t"
            "vbroadcastss -108(%[A]), %%ymm12\n\t"
            "vbroadcastss -76(%[A]), %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
            "vbroadcastss -64+4*5(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm1\n\t"
            "vbroadcastss -32+4*5(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm10\n\t"
            "vbroadcastss   0+4*5(%[A]), %%ymm12\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm11\n\t"
            "vbroadcastss  32+4*5(%[A]), %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm4\n\t"
            "vbroadcastss  64+4*5(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm9\n\t"
            "vbroadcastss  96+4*5(%[A]), %%ymm15\n\t"
            "vmovups 64(%[B]), %%ymm8\n\t"
            "vfmadd231ps 32(%[B]), %%ymm14, %%ymm6\n\t"
            "vfmadd231ps 32(%[B]), %%ymm15, %%ymm7\n\t"
            "vbroadcastss -104(%[A]), %%ymm12\n\t"
            "vbroadcastss -72(%[A]), %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
            "vbroadcastss -64+24(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm1\n\t"
            "vbroadcastss -32+24(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm10\n\t"
            "vbroadcastss   0+24(%[A]), %%ymm12\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm11\n\t"
            "vbroadcastss  32+24(%[A]), %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm4\n\t"
            "vbroadcastss  64+24(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm9\n\t"
            "vbroadcastss  96+24(%[A]), %%ymm15\n\t"
            "vmovups 96(%[B]), %%ymm8\n\t"
            "vfmadd231ps 64(%[B]), %%ymm14, %%ymm6\n\t"
            "vfmadd231ps 64(%[B]), %%ymm15, %%ymm7\n\t"
            "vbroadcastss -100(%[A]), %%ymm12\n\t"
            "vbroadcastss -68(%[A]), %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
            "vmovups %%ymm0, -128(%[C])\n\t"
            "vbroadcastss -64+28(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm1\n\t"
            "vmovups %%ymm1, -96(%[C])\n\t"
            "vbroadcastss -32+28(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm10\n\t"
            "vaddps %%ymm10, %%ymm2, %%ymm2\n\t"
            "vmovups %%ymm2, -64(%[C])\n\t"
            "vbroadcastss   0+28(%[A]), %%ymm12\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm11\n\t"
            "vaddps %%ymm11, %%ymm3, %%ymm3\n\t"
            "vmovups %%ymm3, -32(%[C])\n\t"
            "vbroadcastss  32+28(%[A]), %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm4\n\t"
            "vmovups %%ymm4, 0(%[C])\n\t"
            "vbroadcastss  64+28(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm9\n\t"
            "vaddps %%ymm9, %%ymm5, %%ymm5\n\t"
            "vmovups %%ymm5, 32(%[C])\n\t"
            "vbroadcastss  96+28(%[A]), %%ymm15\n\t"
            "vfmadd231ps 96(%[B]), %%ymm14, %%ymm6\n\t"
            "vmovups %%ymm6, 64(%[C])\n\t"
            "vfmadd231ps 96(%[B]), %%ymm15, %%ymm7\n\t"
            "vmovups %%ymm7, 96(%[C])\n\t"
            : [A] "+r" (ap), [B] "+r" (bp)
            : [C] "r" (cp)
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
