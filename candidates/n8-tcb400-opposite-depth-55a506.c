/* Derived from tcb_dna #400 (https://autoprize.org/api/submission?id=400). Reduce two four-row waves in opposite depth orders, keeping the final B vector through the turn. The other vectors use stationary and temporary banks. */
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

/*
 * N=8 Batch 2 (Zen 3 lookahead hybrid 8x8):
 * - C-side +32 float shifts on A, B, C -> 100% 1-byte disp8 (-128..+96), zero addq in asm!
 * - Early B[k+1] preload right after first 2 FMAs (hides Zen 3 4-cyc L1D load latency on 2-load AGU).
 * - Cross-k-step rolling lookahead on vpermilps + vbroadcastss for rows 0,1,2,3!
 */
__attribute__((aligned(64)))
void challenge_gemm(const float * restrict A, const float * restrict B, float * restrict C,
                    int M, int N, int K) {
#if defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 8) | (N ^ 8) | (K ^ 8)) == 0, 1)) {
        const float *ap = A + 32;
        const float *bp = B + 32;
        float *cp = C + 32;
        __asm__ __volatile__ (
            "vmovups -128(%[B]), %%ymm8\n\t"
            "vmovups -96(%[B]), %%ymm9\n\t"
            "vmovups -64(%[B]), %%ymm10\n\t"
            "vmovups -32(%[B]), %%ymm11\n\t"
            "vmovups 0(%[B]), %%ymm12\n\t"
            "vbroadcastss -128(%[A]), %%ymm14\n\t"
            "vbroadcastss -96(%[A]), %%ymm15\n\t"
            "vmulps %%ymm8, %%ymm14, %%ymm0\n\t"
            "vbroadcastss -64(%[A]), %%ymm14\n\t"
            "vmulps %%ymm8, %%ymm15, %%ymm1\n\t"
            "vbroadcastss -32(%[A]), %%ymm15\n\t"
            "vmulps %%ymm8, %%ymm14, %%ymm2\n\t"
            "vmulps %%ymm8, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -124(%[A]), %%ymm14\n\t"
            "vbroadcastss -92(%[A]), %%ymm15\n\t"
            "vmulps %%ymm9, %%ymm14, %%ymm4\n\t"
            "vbroadcastss -60(%[A]), %%ymm14\n\t"
            "vmulps %%ymm9, %%ymm15, %%ymm5\n\t"
            "vbroadcastss -28(%[A]), %%ymm15\n\t"
            "vmulps %%ymm9, %%ymm14, %%ymm6\n\t"
            "vmulps %%ymm9, %%ymm15, %%ymm7\n\t"
            "vbroadcastss -120(%[A]), %%ymm14\n\t"
            "vbroadcastss -88(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm0\n\t"
            "vbroadcastss -56(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm1\n\t"
            "vbroadcastss -24(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm2\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -116(%[A]), %%ymm14\n\t"
            "vbroadcastss -84(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm4\n\t"
            "vbroadcastss -52(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm5\n\t"
            "vbroadcastss -20(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"
            "vbroadcastss -112(%[A]), %%ymm14\n\t"
            "vbroadcastss -80(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm12, %%ymm14, %%ymm0\n\t"
            "vbroadcastss -48(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm12, %%ymm15, %%ymm1\n\t"
            "vbroadcastss -16(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm12, %%ymm14, %%ymm2\n\t"
            "vfmadd231ps %%ymm12, %%ymm15, %%ymm3\n\t"
            "vmovups 32(%[B]), %%ymm13\n\t"
            "vbroadcastss -108(%[A]), %%ymm14\n\t"
            "vbroadcastss -76(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm13, %%ymm14, %%ymm4\n\t"
            "vbroadcastss -44(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm13, %%ymm15, %%ymm5\n\t"
            "vbroadcastss -12(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm13, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm13, %%ymm15, %%ymm7\n\t"
            "vmovups 64(%[B]), %%ymm13\n\t"
            "vbroadcastss -104(%[A]), %%ymm14\n\t"
            "vbroadcastss -72(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm13, %%ymm14, %%ymm0\n\t"
            "vbroadcastss -40(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm13, %%ymm15, %%ymm1\n\t"
            "vbroadcastss -8(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm13, %%ymm14, %%ymm2\n\t"
            "vfmadd231ps %%ymm13, %%ymm15, %%ymm3\n\t"
            "vmovups 96(%[B]), %%ymm13\n\t"
            "vbroadcastss -100(%[A]), %%ymm14\n\t"
            "vbroadcastss -68(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm13, %%ymm14, %%ymm4\n\t"
            "vaddps %%ymm4, %%ymm0, %%ymm0\n\t"
            "vmovups %%ymm0, -128(%[C])\n\t"
            "vbroadcastss 28(%[A]), %%ymm14\n\t"
            "vmulps %%ymm13, %%ymm14, %%ymm4\n\t"
            "vbroadcastss -36(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm13, %%ymm15, %%ymm5\n\t"
            "vaddps %%ymm5, %%ymm1, %%ymm1\n\t"
            "vmovups %%ymm1, -96(%[C])\n\t"
            "vbroadcastss 60(%[A]), %%ymm15\n\t"
            "vmulps %%ymm13, %%ymm15, %%ymm5\n\t"
            "vbroadcastss -4(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm13, %%ymm14, %%ymm6\n\t"
            "vaddps %%ymm6, %%ymm2, %%ymm2\n\t"
            "vmovups %%ymm2, -64(%[C])\n\t"
            "vbroadcastss 92(%[A]), %%ymm14\n\t"
            "vmulps %%ymm13, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm13, %%ymm15, %%ymm7\n\t"
            "vaddps %%ymm7, %%ymm3, %%ymm3\n\t"
            "vmovups %%ymm3, -32(%[C])\n\t"
            "vbroadcastss 124(%[A]), %%ymm15\n\t"
            "vmulps %%ymm13, %%ymm15, %%ymm7\n\t"
            "vmovups 64(%[B]), %%ymm13\n\t"
            "vbroadcastss 24(%[A]), %%ymm14\n\t"
            "vbroadcastss 56(%[A]), %%ymm15\n\t"
            "vmulps %%ymm13, %%ymm14, %%ymm0\n\t"
            "vbroadcastss 88(%[A]), %%ymm14\n\t"
            "vmulps %%ymm13, %%ymm15, %%ymm1\n\t"
            "vbroadcastss 120(%[A]), %%ymm15\n\t"
            "vmulps %%ymm13, %%ymm14, %%ymm2\n\t"
            "vmulps %%ymm13, %%ymm15, %%ymm3\n\t"
            "vmovups 32(%[B]), %%ymm13\n\t"
            "vbroadcastss 20(%[A]), %%ymm14\n\t"
            "vbroadcastss 52(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm13, %%ymm14, %%ymm4\n\t"
            "vbroadcastss 84(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm13, %%ymm15, %%ymm5\n\t"
            "vbroadcastss 116(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm13, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm13, %%ymm15, %%ymm7\n\t"
            "vbroadcastss 16(%[A]), %%ymm14\n\t"
            "vbroadcastss 48(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm12, %%ymm14, %%ymm0\n\t"
            "vbroadcastss 80(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm12, %%ymm15, %%ymm1\n\t"
            "vbroadcastss 112(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm12, %%ymm14, %%ymm2\n\t"
            "vfmadd231ps %%ymm12, %%ymm15, %%ymm3\n\t"
            "vbroadcastss 12(%[A]), %%ymm14\n\t"
            "vbroadcastss 44(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm4\n\t"
            "vbroadcastss 76(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm5\n\t"
            "vbroadcastss 108(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"
            "vbroadcastss 8(%[A]), %%ymm14\n\t"
            "vbroadcastss 40(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm0\n\t"
            "vbroadcastss 72(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm1\n\t"
            "vbroadcastss 104(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm2\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm3\n\t"
            "vbroadcastss 4(%[A]), %%ymm14\n\t"
            "vbroadcastss 36(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm4\n\t"
            "vbroadcastss 68(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm5\n\t"
            "vbroadcastss 100(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"
            "vbroadcastss 0(%[A]), %%ymm14\n\t"
            "vbroadcastss 32(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm0\n\t"
            "vaddps %%ymm4, %%ymm0, %%ymm0\n\t"
            "vmovups %%ymm0, 0(%[C])\n\t"
            "vbroadcastss 64(%[A]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm1\n\t"
            "vaddps %%ymm5, %%ymm1, %%ymm1\n\t"
            "vmovups %%ymm1, 32(%[C])\n\t"
            "vbroadcastss 96(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm2\n\t"
            "vaddps %%ymm6, %%ymm2, %%ymm2\n\t"
            "vmovups %%ymm2, 64(%[C])\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm3\n\t"
            "vaddps %%ymm7, %%ymm3, %%ymm3\n\t"
            "vmovups %%ymm3, 96(%[C])\n\t"
            :
            : [A] "r" (ap), [B] "r" (bp), [C] "r" (cp)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15",
              "memory"
        );
        #undef LA8_STEP
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}
