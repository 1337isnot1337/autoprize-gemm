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
            static const unsigned __attribute__((aligned(64))) idx[8][16] = {{0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8, 8}, {1, 1, 1, 1, 1, 1, 1, 1, 9, 9, 9, 9, 9, 9, 9, 9}, {2, 2, 2, 2, 2, 2, 2, 2, 10, 10, 10, 10, 10, 10, 10, 10}, {3, 3, 3, 3, 3, 3, 3, 3, 11, 11, 11, 11, 11, 11, 11, 11}, {4, 4, 4, 4, 4, 4, 4, 4, 12, 12, 12, 12, 12, 12, 12, 12}, {5, 5, 5, 5, 5, 5, 5, 5, 13, 13, 13, 13, 13, 13, 13, 13}, {6, 6, 6, 6, 6, 6, 6, 6, 14, 14, 14, 14, 14, 14, 14, 14}, {7, 7, 7, 7, 7, 7, 7, 7, 15, 15, 15, 15, 15, 15, 15, 15}};
        __asm__ volatile (
            "vmovdqa32 0(%[idx]), %%zmm16\n\t"
            "vmovdqa32 64(%[idx]), %%zmm17\n\t"
            "vmovdqa32 128(%[idx]), %%zmm18\n\t"
            "vmovdqa32 192(%[idx]), %%zmm19\n\t"
            "vmovdqa32 256(%[idx]), %%zmm20\n\t"
            "vmovdqa32 320(%[idx]), %%zmm21\n\t"
            "vmovdqa32 384(%[idx]), %%zmm22\n\t"
            "vmovdqa32 448(%[idx]), %%zmm23\n\t"
            "vmovups 0(%[a]), %%zmm8\n\t"
            "vmovups 64(%[a]), %%zmm9\n\t"
            "vmovups 128(%[a]), %%zmm10\n\t"
            "vmovups 192(%[a]), %%zmm11\n\t"
            "vbroadcastf64x4 0(%[b]), %%zmm24\n\t"
            "vbroadcastf64x4 32(%[b]), %%zmm25\n\t"
            "vbroadcastf64x4 64(%[b]), %%zmm26\n\t"
            "vbroadcastf64x4 96(%[b]), %%zmm27\n\t"
            "vbroadcastf64x4 128(%[b]), %%zmm28\n\t"
            "vbroadcastf64x4 160(%[b]), %%zmm29\n\t"
            "vbroadcastf64x4 192(%[b]), %%zmm30\n\t"
            "vbroadcastf64x4 224(%[b]), %%zmm31\n\t"
            "vpermps %%zmm8, %%zmm16, %%zmm4\n\t"
            "vpermps %%zmm9, %%zmm16, %%zmm5\n\t"
            "vpermps %%zmm10, %%zmm16, %%zmm6\n\t"
            "vpermps %%zmm11, %%zmm16, %%zmm7\n\t"
            "vmulps %%zmm24, %%zmm4, %%zmm0\n\t"
            "vmulps %%zmm24, %%zmm5, %%zmm1\n\t"
            "vmulps %%zmm24, %%zmm6, %%zmm2\n\t"
            "vmulps %%zmm24, %%zmm7, %%zmm3\n\t"
            "vpermps %%zmm8, %%zmm17, %%zmm4\n\t"
            "vpermps %%zmm9, %%zmm17, %%zmm5\n\t"
            "vpermps %%zmm10, %%zmm17, %%zmm6\n\t"
            "vpermps %%zmm11, %%zmm17, %%zmm7\n\t"
            "vfmadd231ps %%zmm25, %%zmm4, %%zmm0\n\t"
            "vfmadd231ps %%zmm25, %%zmm5, %%zmm1\n\t"
            "vfmadd231ps %%zmm25, %%zmm6, %%zmm2\n\t"
            "vfmadd231ps %%zmm25, %%zmm7, %%zmm3\n\t"
            "vpermps %%zmm8, %%zmm18, %%zmm4\n\t"
            "vpermps %%zmm9, %%zmm18, %%zmm5\n\t"
            "vpermps %%zmm10, %%zmm18, %%zmm6\n\t"
            "vpermps %%zmm11, %%zmm18, %%zmm7\n\t"
            "vfmadd231ps %%zmm26, %%zmm4, %%zmm0\n\t"
            "vfmadd231ps %%zmm26, %%zmm5, %%zmm1\n\t"
            "vfmadd231ps %%zmm26, %%zmm6, %%zmm2\n\t"
            "vfmadd231ps %%zmm26, %%zmm7, %%zmm3\n\t"
            "vpermps %%zmm8, %%zmm19, %%zmm4\n\t"
            "vpermps %%zmm9, %%zmm19, %%zmm5\n\t"
            "vpermps %%zmm10, %%zmm19, %%zmm6\n\t"
            "vpermps %%zmm11, %%zmm19, %%zmm7\n\t"
            "vfmadd231ps %%zmm27, %%zmm4, %%zmm0\n\t"
            "vfmadd231ps %%zmm27, %%zmm5, %%zmm1\n\t"
            "vfmadd231ps %%zmm27, %%zmm6, %%zmm2\n\t"
            "vfmadd231ps %%zmm27, %%zmm7, %%zmm3\n\t"
            "vpermps %%zmm8, %%zmm20, %%zmm4\n\t"
            "vpermps %%zmm9, %%zmm20, %%zmm5\n\t"
            "vpermps %%zmm10, %%zmm20, %%zmm6\n\t"
            "vpermps %%zmm11, %%zmm20, %%zmm7\n\t"
            "vfmadd231ps %%zmm28, %%zmm4, %%zmm0\n\t"
            "vfmadd231ps %%zmm28, %%zmm5, %%zmm1\n\t"
            "vfmadd231ps %%zmm28, %%zmm6, %%zmm2\n\t"
            "vfmadd231ps %%zmm28, %%zmm7, %%zmm3\n\t"
            "vpermps %%zmm8, %%zmm21, %%zmm4\n\t"
            "vpermps %%zmm9, %%zmm21, %%zmm5\n\t"
            "vpermps %%zmm10, %%zmm21, %%zmm6\n\t"
            "vpermps %%zmm11, %%zmm21, %%zmm7\n\t"
            "vfmadd231ps %%zmm29, %%zmm4, %%zmm0\n\t"
            "vfmadd231ps %%zmm29, %%zmm5, %%zmm1\n\t"
            "vfmadd231ps %%zmm29, %%zmm6, %%zmm2\n\t"
            "vfmadd231ps %%zmm29, %%zmm7, %%zmm3\n\t"
            "vpermps %%zmm8, %%zmm22, %%zmm4\n\t"
            "vpermps %%zmm9, %%zmm22, %%zmm5\n\t"
            "vpermps %%zmm10, %%zmm22, %%zmm6\n\t"
            "vpermps %%zmm11, %%zmm22, %%zmm7\n\t"
            "vfmadd231ps %%zmm30, %%zmm4, %%zmm0\n\t"
            "vfmadd231ps %%zmm30, %%zmm5, %%zmm1\n\t"
            "vfmadd231ps %%zmm30, %%zmm6, %%zmm2\n\t"
            "vfmadd231ps %%zmm30, %%zmm7, %%zmm3\n\t"
            "vpermps %%zmm8, %%zmm23, %%zmm4\n\t"
            "vpermps %%zmm9, %%zmm23, %%zmm5\n\t"
            "vpermps %%zmm10, %%zmm23, %%zmm6\n\t"
            "vpermps %%zmm11, %%zmm23, %%zmm7\n\t"
            "vfmadd231ps %%zmm31, %%zmm4, %%zmm0\n\t"
            "vfmadd231ps %%zmm31, %%zmm5, %%zmm1\n\t"
            "vfmadd231ps %%zmm31, %%zmm6, %%zmm2\n\t"
            "vfmadd231ps %%zmm31, %%zmm7, %%zmm3\n\t"
            "vmovups %%zmm0, 0(%[c])\n\t"
            "vmovups %%zmm1, 64(%[c])\n\t"
            "vmovups %%zmm2, 128(%[c])\n\t"
            "vmovups %%zmm3, 192(%[c])\n\t"
        : : [a] "r"(a), [b] "r"(b), [c] "r"(c), [idx] "r"(idx) : "memory", "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm23", "zmm24", "zmm25", "zmm26", "zmm27", "zmm28", "zmm29", "zmm30", "zmm31");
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
