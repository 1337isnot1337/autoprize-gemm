/* Davis. AVX-512 computes two complete rows per register and reuses each B panel across four row pairs. */
/* Adapted from tcb_dna #400, https://autoprize.org/api/submission?id=400. Release one cached A quartet after the first four depth terms and use its register to accumulate a separate partial sum for row 2. */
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
static __attribute__((target("avx512f"))) inline void wide8(const float *a, const float *b, float *c) {
        __asm__ volatile (
            "vmovups 0(%[a]), %%zmm8\n\t"
            "vshuff32x4 $245, %%zmm8, %%zmm8, %%zmm12\n\t"
            "vshuff32x4 $160, %%zmm8, %%zmm8, %%zmm8\n\t"
            "vmovups 64(%[a]), %%zmm9\n\t"
            "vshuff32x4 $245, %%zmm9, %%zmm9, %%zmm13\n\t"
            "vshuff32x4 $160, %%zmm9, %%zmm9, %%zmm9\n\t"
            "vmovups 128(%[a]), %%zmm10\n\t"
            "vshuff32x4 $245, %%zmm10, %%zmm10, %%zmm14\n\t"
            "vshuff32x4 $160, %%zmm10, %%zmm10, %%zmm10\n\t"
            "vmovups 192(%[a]), %%zmm11\n\t"
            "vshuff32x4 $245, %%zmm11, %%zmm11, %%zmm15\n\t"
            "vshuff32x4 $160, %%zmm11, %%zmm11, %%zmm11\n\t"
            "vbroadcastf64x4 0(%[b]), %%zmm24\n\t"
            "vbroadcastf64x4 32(%[b]), %%zmm25\n\t"
            "vbroadcastf64x4 64(%[b]), %%zmm26\n\t"
            "vbroadcastf64x4 96(%[b]), %%zmm27\n\t"
            "vbroadcastf64x4 128(%[b]), %%zmm28\n\t"
            "vbroadcastf64x4 160(%[b]), %%zmm29\n\t"
            "vbroadcastf64x4 192(%[b]), %%zmm30\n\t"
            "vbroadcastf64x4 224(%[b]), %%zmm31\n\t"
            "vpermilps $0, %%zmm8, %%zmm16\n\t"
            "vpermilps $0, %%zmm9, %%zmm17\n\t"
            "vpermilps $0, %%zmm10, %%zmm18\n\t"
            "vpermilps $0, %%zmm11, %%zmm19\n\t"
            "vmulps %%zmm24, %%zmm16, %%zmm0\n\t"
            "vmulps %%zmm24, %%zmm17, %%zmm1\n\t"
            "vmulps %%zmm24, %%zmm18, %%zmm2\n\t"
            "vmulps %%zmm24, %%zmm19, %%zmm3\n\t"
            "vpermilps $0, %%zmm12, %%zmm16\n\t"
            "vpermilps $0, %%zmm13, %%zmm17\n\t"
            "vpermilps $0, %%zmm14, %%zmm18\n\t"
            "vpermilps $0, %%zmm15, %%zmm19\n\t"
            "vmulps %%zmm28, %%zmm16, %%zmm4\n\t"
            "vmulps %%zmm28, %%zmm17, %%zmm5\n\t"
            "vmulps %%zmm28, %%zmm18, %%zmm6\n\t"
            "vmulps %%zmm28, %%zmm19, %%zmm7\n\t"
            "vpermilps $85, %%zmm8, %%zmm16\n\t"
            "vpermilps $85, %%zmm9, %%zmm17\n\t"
            "vpermilps $85, %%zmm10, %%zmm18\n\t"
            "vpermilps $85, %%zmm11, %%zmm19\n\t"
            "vfmadd231ps %%zmm25, %%zmm16, %%zmm0\n\t"
            "vfmadd231ps %%zmm25, %%zmm17, %%zmm1\n\t"
            "vfmadd231ps %%zmm25, %%zmm18, %%zmm2\n\t"
            "vfmadd231ps %%zmm25, %%zmm19, %%zmm3\n\t"
            "vpermilps $85, %%zmm12, %%zmm16\n\t"
            "vpermilps $85, %%zmm13, %%zmm17\n\t"
            "vpermilps $85, %%zmm14, %%zmm18\n\t"
            "vpermilps $85, %%zmm15, %%zmm19\n\t"
            "vfmadd231ps %%zmm29, %%zmm16, %%zmm4\n\t"
            "vfmadd231ps %%zmm29, %%zmm17, %%zmm5\n\t"
            "vfmadd231ps %%zmm29, %%zmm18, %%zmm6\n\t"
            "vfmadd231ps %%zmm29, %%zmm19, %%zmm7\n\t"
            "vpermilps $170, %%zmm8, %%zmm16\n\t"
            "vpermilps $170, %%zmm9, %%zmm17\n\t"
            "vpermilps $170, %%zmm10, %%zmm18\n\t"
            "vpermilps $170, %%zmm11, %%zmm19\n\t"
            "vfmadd231ps %%zmm26, %%zmm16, %%zmm0\n\t"
            "vfmadd231ps %%zmm26, %%zmm17, %%zmm1\n\t"
            "vfmadd231ps %%zmm26, %%zmm18, %%zmm2\n\t"
            "vfmadd231ps %%zmm26, %%zmm19, %%zmm3\n\t"
            "vpermilps $170, %%zmm12, %%zmm16\n\t"
            "vpermilps $170, %%zmm13, %%zmm17\n\t"
            "vpermilps $170, %%zmm14, %%zmm18\n\t"
            "vpermilps $170, %%zmm15, %%zmm19\n\t"
            "vfmadd231ps %%zmm30, %%zmm16, %%zmm4\n\t"
            "vfmadd231ps %%zmm30, %%zmm17, %%zmm5\n\t"
            "vfmadd231ps %%zmm30, %%zmm18, %%zmm6\n\t"
            "vfmadd231ps %%zmm30, %%zmm19, %%zmm7\n\t"
            "vpermilps $255, %%zmm8, %%zmm16\n\t"
            "vpermilps $255, %%zmm9, %%zmm17\n\t"
            "vpermilps $255, %%zmm10, %%zmm18\n\t"
            "vpermilps $255, %%zmm11, %%zmm19\n\t"
            "vfmadd231ps %%zmm27, %%zmm16, %%zmm0\n\t"
            "vfmadd231ps %%zmm27, %%zmm17, %%zmm1\n\t"
            "vfmadd231ps %%zmm27, %%zmm18, %%zmm2\n\t"
            "vfmadd231ps %%zmm27, %%zmm19, %%zmm3\n\t"
            "vpermilps $255, %%zmm12, %%zmm16\n\t"
            "vpermilps $255, %%zmm13, %%zmm17\n\t"
            "vpermilps $255, %%zmm14, %%zmm18\n\t"
            "vpermilps $255, %%zmm15, %%zmm19\n\t"
            "vfmadd231ps %%zmm31, %%zmm16, %%zmm4\n\t"
            "vfmadd231ps %%zmm31, %%zmm17, %%zmm5\n\t"
            "vfmadd231ps %%zmm31, %%zmm18, %%zmm6\n\t"
            "vfmadd231ps %%zmm31, %%zmm19, %%zmm7\n\t"
            "vaddps %%zmm4, %%zmm0, %%zmm0\n\t"
            "vaddps %%zmm5, %%zmm1, %%zmm1\n\t"
            "vaddps %%zmm6, %%zmm2, %%zmm2\n\t"
            "vaddps %%zmm7, %%zmm3, %%zmm3\n\t"
            "vmovups %%zmm0, 0(%[c])\n\t"
            "vmovups %%zmm1, 64(%[c])\n\t"
            "vmovups %%zmm2, 128(%[c])\n\t"
            "vmovups %%zmm3, 192(%[c])\n\t"
        : : [a] "r"(a), [b] "r"(b), [c] "r"(c) : "memory", "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm23", "zmm24", "zmm25", "zmm26", "zmm27", "zmm28", "zmm29", "zmm30", "zmm31");
}

__attribute__((aligned(64)))
void challenge_gemm(const float * restrict A, const float * restrict B, float * restrict C,
                    int M, int N, int K) {
#if defined(__AVX512F__)
    if (__builtin_expect(((M ^ 8) | (N ^ 8) | (K ^ 8)) == 0, 1)) {
        wide8(A, B, C);
        return;
    }
#elif defined(__x86_64__)
    if (__builtin_expect(((M ^ 8) | (N ^ 8) | (K ^ 8)) == 0, 1) && __builtin_cpu_supports("avx512f")) {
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
            "vpermilps $0xff, %%ymm11, %%ymm13\n\t"
            "vmovups   0(%[B]), %%ymm8\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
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
            "vbroadcastss -112(%[A]), %%ymm12\n\t"
            "vpermilps $0x00, %%ymm11, %%ymm13\n\t"
            "vmovups 32(%[B]), %%ymm9\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm2\n\t"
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
            "vbroadcastss -108(%[A]), %%ymm12\n\t"
            "vpermilps $0x55, %%ymm11, %%ymm13\n\t"
            "vmovups 64(%[B]), %%ymm8\n\t"
            "vmulps %%ymm9, %%ymm14, %%ymm10\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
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
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm7\n\t"
            "vbroadcastss -104(%[A]), %%ymm12\n\t"
            "vpermilps $0xaa, %%ymm11, %%ymm13\n\t"
            "vmovups 96(%[B]), %%ymm9\n\t"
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
            "vbroadcastss -100(%[A]), %%ymm12\n\t"
            "vpermilps $0xff, %%ymm11, %%ymm13\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm10\n\t"
            "vaddps %%ymm10, %%ymm2, %%ymm2\n\t"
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
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm6\n\t"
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
