/* Davis. AVX-512 shares B across selected two-row ZMM tiles and remaining eight-column YMM rows, folding scalar broadcasts for the latter. */
/* Adapted from tcb_dna #400, https://autoprize.org/api/submission?id=400. Retire selected A quartets after their last planned use and transfer those registers to separate row subreductions. */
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
#if defined(__AVX512F__) && defined(__AVX512VL__)
static __attribute__((target("avx512f,avx512vl"))) inline void wide8(const float *a, const float *b, float *c) {
    __asm__ volatile (
            "vmovups 0(%[a]), %%zmm16\n\t"
            "vbroadcastf64x4 0(%[b]), %%zmm8\n\t"
            "vshuff32x4 $160, %%zmm16, %%zmm16, %%zmm20\n\t"
            "vpermilps $0, %%zmm20, %%zmm28\n\t"
            "vmulps %%zmm8, %%zmm28, %%zmm0\n\t"
            "vmulps 64(%[a])%{1to8%}, %%ymm8, %%ymm2\n\t"
            "vmulps 96(%[a])%{1to8%}, %%ymm8, %%ymm3\n\t"
            "vmulps 128(%[a])%{1to8%}, %%ymm8, %%ymm4\n\t"
            "vmulps 160(%[a])%{1to8%}, %%ymm8, %%ymm5\n\t"
            "vmulps 192(%[a])%{1to8%}, %%ymm8, %%ymm6\n\t"
            "vmulps 224(%[a])%{1to8%}, %%ymm8, %%ymm7\n\t"
            "vbroadcastf64x4 32(%[b]), %%zmm9\n\t"
            "vpermilps $85, %%zmm20, %%zmm28\n\t"
            "vfmadd231ps %%zmm9, %%zmm28, %%zmm0\n\t"
            "vfmadd231ps 68(%[a])%{1to8%}, %%ymm9, %%ymm2\n\t"
            "vfmadd231ps 100(%[a])%{1to8%}, %%ymm9, %%ymm3\n\t"
            "vfmadd231ps 132(%[a])%{1to8%}, %%ymm9, %%ymm4\n\t"
            "vfmadd231ps 164(%[a])%{1to8%}, %%ymm9, %%ymm5\n\t"
            "vfmadd231ps 196(%[a])%{1to8%}, %%ymm9, %%ymm6\n\t"
            "vfmadd231ps 228(%[a])%{1to8%}, %%ymm9, %%ymm7\n\t"
            "vbroadcastf64x4 64(%[b]), %%zmm10\n\t"
            "vpermilps $170, %%zmm20, %%zmm28\n\t"
            "vfmadd231ps %%zmm10, %%zmm28, %%zmm0\n\t"
            "vfmadd231ps 72(%[a])%{1to8%}, %%ymm10, %%ymm2\n\t"
            "vfmadd231ps 104(%[a])%{1to8%}, %%ymm10, %%ymm3\n\t"
            "vfmadd231ps 136(%[a])%{1to8%}, %%ymm10, %%ymm4\n\t"
            "vfmadd231ps 168(%[a])%{1to8%}, %%ymm10, %%ymm5\n\t"
            "vfmadd231ps 200(%[a])%{1to8%}, %%ymm10, %%ymm6\n\t"
            "vfmadd231ps 232(%[a])%{1to8%}, %%ymm10, %%ymm7\n\t"
            "vbroadcastf64x4 96(%[b]), %%zmm11\n\t"
            "vpermilps $255, %%zmm20, %%zmm28\n\t"
            "vfmadd231ps %%zmm11, %%zmm28, %%zmm0\n\t"
            "vfmadd231ps 76(%[a])%{1to8%}, %%ymm11, %%ymm2\n\t"
            "vfmadd231ps 108(%[a])%{1to8%}, %%ymm11, %%ymm3\n\t"
            "vfmadd231ps 140(%[a])%{1to8%}, %%ymm11, %%ymm4\n\t"
            "vfmadd231ps 172(%[a])%{1to8%}, %%ymm11, %%ymm5\n\t"
            "vfmadd231ps 204(%[a])%{1to8%}, %%ymm11, %%ymm6\n\t"
            "vfmadd231ps 236(%[a])%{1to8%}, %%ymm11, %%ymm7\n\t"
            "vbroadcastf64x4 128(%[b]), %%zmm12\n\t"
            "vshuff32x4 $245, %%zmm16, %%zmm16, %%zmm20\n\t"
            "vpermilps $0, %%zmm20, %%zmm28\n\t"
            "vfmadd231ps %%zmm12, %%zmm28, %%zmm0\n\t"
            "vfmadd231ps 80(%[a])%{1to8%}, %%ymm12, %%ymm2\n\t"
            "vfmadd231ps 112(%[a])%{1to8%}, %%ymm12, %%ymm3\n\t"
            "vfmadd231ps 144(%[a])%{1to8%}, %%ymm12, %%ymm4\n\t"
            "vfmadd231ps 176(%[a])%{1to8%}, %%ymm12, %%ymm5\n\t"
            "vfmadd231ps 208(%[a])%{1to8%}, %%ymm12, %%ymm6\n\t"
            "vfmadd231ps 240(%[a])%{1to8%}, %%ymm12, %%ymm7\n\t"
            "vbroadcastf64x4 160(%[b]), %%zmm13\n\t"
            "vpermilps $85, %%zmm20, %%zmm28\n\t"
            "vfmadd231ps %%zmm13, %%zmm28, %%zmm0\n\t"
            "vfmadd231ps 84(%[a])%{1to8%}, %%ymm13, %%ymm2\n\t"
            "vfmadd231ps 116(%[a])%{1to8%}, %%ymm13, %%ymm3\n\t"
            "vfmadd231ps 148(%[a])%{1to8%}, %%ymm13, %%ymm4\n\t"
            "vfmadd231ps 180(%[a])%{1to8%}, %%ymm13, %%ymm5\n\t"
            "vfmadd231ps 212(%[a])%{1to8%}, %%ymm13, %%ymm6\n\t"
            "vfmadd231ps 244(%[a])%{1to8%}, %%ymm13, %%ymm7\n\t"
            "vbroadcastf64x4 192(%[b]), %%zmm14\n\t"
            "vpermilps $170, %%zmm20, %%zmm28\n\t"
            "vfmadd231ps %%zmm14, %%zmm28, %%zmm0\n\t"
            "vfmadd231ps 88(%[a])%{1to8%}, %%ymm14, %%ymm2\n\t"
            "vfmadd231ps 120(%[a])%{1to8%}, %%ymm14, %%ymm3\n\t"
            "vfmadd231ps 152(%[a])%{1to8%}, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps 184(%[a])%{1to8%}, %%ymm14, %%ymm5\n\t"
            "vfmadd231ps 216(%[a])%{1to8%}, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps 248(%[a])%{1to8%}, %%ymm14, %%ymm7\n\t"
            "vbroadcastf64x4 224(%[b]), %%zmm15\n\t"
            "vpermilps $255, %%zmm20, %%zmm28\n\t"
            "vfmadd231ps %%zmm15, %%zmm28, %%zmm0\n\t"
            "vfmadd231ps 92(%[a])%{1to8%}, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps 124(%[a])%{1to8%}, %%ymm15, %%ymm3\n\t"
            "vfmadd231ps 156(%[a])%{1to8%}, %%ymm15, %%ymm4\n\t"
            "vfmadd231ps 188(%[a])%{1to8%}, %%ymm15, %%ymm5\n\t"
            "vfmadd231ps 220(%[a])%{1to8%}, %%ymm15, %%ymm6\n\t"
            "vfmadd231ps 252(%[a])%{1to8%}, %%ymm15, %%ymm7\n\t"
            "vmovups %%zmm0, 0(%[c])\n\t"
            "vmovups %%ymm2, 64(%[c])\n\t"
            "vmovups %%ymm3, 96(%[c])\n\t"
            "vmovups %%ymm4, 128(%[c])\n\t"
            "vmovups %%ymm5, 160(%[c])\n\t"
            "vmovups %%ymm6, 192(%[c])\n\t"
            "vmovups %%ymm7, 224(%[c])\n\t"
        : : [a] "r"(a),[b] "r"(b),[c] "r"(c) : "memory", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "ymm16", "ymm17", "ymm18", "ymm19", "ymm20", "ymm21", "ymm22", "ymm23", "ymm24", "ymm25", "ymm26", "ymm27", "ymm28", "ymm29", "ymm30", "ymm31");
}
#endif
__attribute__((aligned(64)))
void challenge_gemm(const float * restrict A, const float * restrict B, float * restrict C,
                    int M, int N, int K) {
#if defined(__AVX512F__) && defined(__AVX512VL__)
    if (__builtin_expect(((M ^ 8) | (N ^ 8) | (K ^ 8)) == 0, 1)) {
        wide8(A, B, C);
        return;
    }
#endif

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
            "vbroadcastss -84(%[A]), %%ymm13\n\t"
            "vmovups   0(%[B]), %%ymm8\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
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
            "vbroadcastss -112(%[A]), %%ymm12\n\t"
            "vbroadcastss -80(%[A]), %%ymm13\n\t"
            "vmovups 32(%[B]), %%ymm9\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm2\n\t"
            "vmulps %%ymm8, %%ymm15, %%ymm10\n\t"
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
            "vmulps %%ymm8, %%ymm12, %%ymm11\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm7\n\t"
            "vbroadcastss -108(%[A]), %%ymm12\n\t"
            "vbroadcastss -76(%[A]), %%ymm13\n\t"
            "vmovups 64(%[B]), %%ymm8\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm10\n\t"
            "vbroadcastss   0+4*5(%[A]), %%ymm14\n\t"
            "vbroadcastss  32+4*5(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm1\n\t"
            "vbroadcastss  64+4*5(%[A]), %%ymm12\n\t"
            "vbroadcastss  96+4*5(%[A]), %%ymm13\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm5\n\t"
            "vbroadcastss -64+4*(5+1)(%[A]), %%ymm14\n\t"
            "vbroadcastss -32+4*(5+1)(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm11\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm7\n\t"
            "vbroadcastss -104(%[A]), %%ymm12\n\t"
            "vbroadcastss -72(%[A]), %%ymm13\n\t"
            "vmovups 96(%[B]), %%ymm9\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm2\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm10\n\t"
            "vaddps %%ymm10, %%ymm3, %%ymm3\n\t"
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
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm11\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm7\n\t"
            "vbroadcastss -100(%[A]), %%ymm12\n\t"
            "vbroadcastss -68(%[A]), %%ymm13\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss  28(%[A]), %%ymm14\n\t"
            "vbroadcastss  60(%[A]), %%ymm15\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm1\n\t"
            "vbroadcastss  92(%[A]), %%ymm12\n\t"
            "vbroadcastss 124(%[A]), %%ymm13\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm4\n\t"
            "vmovups %%ymm2,  -64(%[C])\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm5\n\t"
            "vmovups %%ymm3,  -32(%[C])\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm11\n\t"
            "vaddps %%ymm11, %%ymm6, %%ymm6\n\t"
            "vmovups %%ymm0, -128(%[C])\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm7\n\t"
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
