/* Davis. Derived from tcb_dna #400, https://autoprize.org/api/submission?id=400. Retain both cached A quartets in late depths, reuse the second B register for a separate row partial, and schedule the next B load after the last register consumer. */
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
            "vbroadcastf128 -128(%[A]), %%ymm10\n\t"
            "vbroadcastf128  -96(%[A]), %%ymm11\n\t"
            "vbroadcastss -64(%[A]), %%ymm14\n\t"
            "vbroadcastss -32(%[A]), %%ymm15\n\t"
            "vpermilps $0x00, %%ymm10, %%ymm12\n\t"
            "vpermilps $0x00, %%ymm11, %%ymm13\n\t"
            "vmovups  -96(%[B]), %%ymm9\n\t"
            "vmulps %%ymm8, %%ymm14, %%ymm2\n\t"
            "vmulps %%ymm8, %%ymm15, %%ymm3\n\t"
            "vbroadcastss   0(%[A]), %%ymm14\n\t"
            "vbroadcastss  32(%[A]), %%ymm15\n\t"
            "vmulps %%ymm8, %%ymm12, %%ymm0\n\t"
            "vmulps %%ymm8, %%ymm13, %%ymm1\n\t"
            "vbroadcastss  64(%[A]), %%ymm12\n\t"
            "vbroadcastss  96(%[A]), %%ymm13\n\t"
            "vmulps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vmulps %%ymm8, %%ymm15, %%ymm5\n\t"
            "vbroadcastss -60(%[A]), %%ymm14\n\t"
            "vbroadcastss -28(%[A]), %%ymm15\n\t"
            "vmulps %%ymm8, %%ymm12, %%ymm6\n\t"
            "vmulps %%ymm8, %%ymm13, %%ymm7\n\t"
            "vpermilps $0x55, %%ymm10, %%ymm12\n\t"
            "vpermilps $0x55, %%ymm11, %%ymm13\n\t"
            "vmovups -64(%[B]), %%ymm8\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss   0+4*1(%[A]), %%ymm14\n\t"
            "vbroadcastss  32+4*1(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm1\n\t"
            "vbroadcastss  64+4*1(%[A]), %%ymm12\n\t"
            "vbroadcastss  96+4*1(%[A]), %%ymm13\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm5\n\t"
            "vbroadcastss -64+4*(1+1)(%[A]), %%ymm14\n\t"
            "vbroadcastss -32+4*(1+1)(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm7\n\t"
            "vpermilps $0xaa, %%ymm10, %%ymm12\n\t"
            "vpermilps $0xaa, %%ymm11, %%ymm13\n\t"
            "vmovups -32(%[B]), %%ymm9\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm2\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm3\n\t"
            "vbroadcastss   0+4*2(%[A]), %%ymm14\n\t"
            "vbroadcastss  32+4*2(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm1\n\t"
            "vbroadcastss  64+4*2(%[A]), %%ymm12\n\t"
            "vbroadcastss  96+4*2(%[A]), %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm5\n\t"
            "vbroadcastss -64+4*(2+1)(%[A]), %%ymm14\n\t"
            "vbroadcastss -32+4*(2+1)(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm6\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm7\n\t"
            "vpermilps $0xff, %%ymm10, %%ymm12\n\t"
            "vpermilps $0xff, %%ymm11, %%ymm13\n\t"
            "vmovups   0(%[B]), %%ymm8\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastf128 -112(%[A]), %%ymm10\n\t"
            "vbroadcastf128  -80(%[A]), %%ymm11\n\t"
            "vbroadcastss  12(%[A]), %%ymm14\n\t"
            "vbroadcastss  44(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm1\n\t"
            "vbroadcastss  76(%[A]), %%ymm12\n\t"
            "vbroadcastss 108(%[A]), %%ymm13\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm5\n\t"
            "vbroadcastss -48(%[A]), %%ymm14\n\t"
            "vbroadcastss -16(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm7\n\t"
            "vpermilps $0x00, %%ymm10, %%ymm12\n\t"
            "vpermilps $0x00, %%ymm11, %%ymm13\n\t"
            "vmulps %%ymm8, %%ymm14, %%ymm9\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm3\n\t"
            "vbroadcastss   0+4*4(%[A]), %%ymm14\n\t"
            "vbroadcastss  32+4*4(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm1\n\t"
            "vbroadcastss  64+4*4(%[A]), %%ymm12\n\t"
            "vbroadcastss  96+4*4(%[A]), %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm5\n\t"
            "vbroadcastss -64+4*(4+1)(%[A]), %%ymm14\n\t"
            "vbroadcastss -32+4*(4+1)(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm6\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm7\n\t"
            "vmovups 32(%[B]), %%ymm8\n\t"
            "vpermilps $0x55, %%ymm10, %%ymm12\n\t"
            "vpermilps $0x55, %%ymm11, %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm2\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm3\n\t"
            "vbroadcastss   0+4*5(%[A]), %%ymm14\n\t"
            "vbroadcastss  32+4*5(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm1\n\t"
            "vbroadcastss  64+4*5(%[A]), %%ymm12\n\t"
            "vbroadcastss  96+4*5(%[A]), %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm5\n\t"
            "vbroadcastss -64+4*(5+1)(%[A]), %%ymm14\n\t"
            "vbroadcastss -32+4*(5+1)(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm6\n\t"
            "vmovups 64(%[B]), %%ymm8\n\t"
            "vfmadd231ps 32(%[B]), %%ymm13, %%ymm7\n\t"
            "vpermilps $0xaa, %%ymm10, %%ymm12\n\t"
            "vpermilps $0xaa, %%ymm11, %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm2\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm3\n\t"
            "vbroadcastss   0+4*6(%[A]), %%ymm14\n\t"
            "vbroadcastss  32+4*6(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm1\n\t"
            "vbroadcastss  64+4*6(%[A]), %%ymm12\n\t"
            "vbroadcastss  96+4*6(%[A]), %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm5\n\t"
            "vbroadcastss -64+4*(6+1)(%[A]), %%ymm14\n\t"
            "vbroadcastss -32+4*(6+1)(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm6\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm7\n\t"
            "vmovups 96(%[B]), %%ymm8\n\t"
            "vpermilps $0xff, %%ymm10, %%ymm12\n\t"
            "vpermilps $0xff, %%ymm11, %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm9\n\t"
            "vaddps %%ymm9, %%ymm2, %%ymm2\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm3\n\t"
            "vbroadcastss  28(%[A]), %%ymm14\n\t"
            "vbroadcastss  60(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm1\n\t"
            "vbroadcastss  92(%[A]), %%ymm12\n\t"
            "vbroadcastss 124(%[A]), %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vmovups %%ymm2,  -64(%[C])\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm5\n\t"
            "vmovups %%ymm3,  -32(%[C])\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm6\n\t"
            "vmovups %%ymm0, -128(%[C])\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm7\n\t"
            "vmovups %%ymm1,  -96(%[C])\n\t"
            "vmovups %%ymm4,    0(%[C])\n\t"
            "vmovups %%ymm5,   32(%[C])\n\t"
            "vmovups %%ymm6,   64(%[C])\n\t"
            "vmovups %%ymm7,   96(%[C])\n\t"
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
