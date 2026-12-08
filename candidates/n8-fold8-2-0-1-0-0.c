/* Davis. AVX-512VL folds each scalar broadcast directly into the multiply-add and uses its extra vector registers to retain every B row. */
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
static __attribute__((target("avx512f,avx512vl"))) inline void wide8(const float *a, const float *b, float *c) {
    __asm__ volatile (
            "vmovups 0(%[b]), %%ymm24\n\t"
            "vmovups 32(%[b]), %%ymm25\n\t"
            "vmovups 64(%[b]), %%ymm26\n\t"
            "vmovups 96(%[b]), %%ymm27\n\t"
            "vmovups 128(%[b]), %%ymm28\n\t"
            "vmovups 160(%[b]), %%ymm29\n\t"
            "vmovups 192(%[b]), %%ymm30\n\t"
            "vmovups 224(%[b]), %%ymm31\n\t"
            "vmulps 0(%[a])%{1to8%}, %%ymm24, %%ymm0\n\t"
            "vmulps 32(%[a])%{1to8%}, %%ymm24, %%ymm1\n\t"
            "vmulps 64(%[a])%{1to8%}, %%ymm24, %%ymm2\n\t"
            "vmulps 96(%[a])%{1to8%}, %%ymm24, %%ymm3\n\t"
            "vmulps 128(%[a])%{1to8%}, %%ymm24, %%ymm4\n\t"
            "vmulps 160(%[a])%{1to8%}, %%ymm24, %%ymm5\n\t"
            "vmulps 192(%[a])%{1to8%}, %%ymm24, %%ymm6\n\t"
            "vmulps 224(%[a])%{1to8%}, %%ymm24, %%ymm7\n\t"
            "vfmadd231ps 4(%[a])%{1to8%}, %%ymm25, %%ymm0\n\t"
            "vfmadd231ps 36(%[a])%{1to8%}, %%ymm25, %%ymm1\n\t"
            "vfmadd231ps 68(%[a])%{1to8%}, %%ymm25, %%ymm2\n\t"
            "vfmadd231ps 100(%[a])%{1to8%}, %%ymm25, %%ymm3\n\t"
            "vfmadd231ps 132(%[a])%{1to8%}, %%ymm25, %%ymm4\n\t"
            "vfmadd231ps 164(%[a])%{1to8%}, %%ymm25, %%ymm5\n\t"
            "vfmadd231ps 196(%[a])%{1to8%}, %%ymm25, %%ymm6\n\t"
            "vfmadd231ps 228(%[a])%{1to8%}, %%ymm25, %%ymm7\n\t"
            "vfmadd231ps 8(%[a])%{1to8%}, %%ymm26, %%ymm0\n\t"
            "vfmadd231ps 40(%[a])%{1to8%}, %%ymm26, %%ymm1\n\t"
            "vfmadd231ps 72(%[a])%{1to8%}, %%ymm26, %%ymm2\n\t"
            "vfmadd231ps 104(%[a])%{1to8%}, %%ymm26, %%ymm3\n\t"
            "vfmadd231ps 136(%[a])%{1to8%}, %%ymm26, %%ymm4\n\t"
            "vfmadd231ps 168(%[a])%{1to8%}, %%ymm26, %%ymm5\n\t"
            "vfmadd231ps 200(%[a])%{1to8%}, %%ymm26, %%ymm6\n\t"
            "vfmadd231ps 232(%[a])%{1to8%}, %%ymm26, %%ymm7\n\t"
            "vfmadd231ps 12(%[a])%{1to8%}, %%ymm27, %%ymm0\n\t"
            "vfmadd231ps 44(%[a])%{1to8%}, %%ymm27, %%ymm1\n\t"
            "vfmadd231ps 76(%[a])%{1to8%}, %%ymm27, %%ymm2\n\t"
            "vfmadd231ps 108(%[a])%{1to8%}, %%ymm27, %%ymm3\n\t"
            "vfmadd231ps 140(%[a])%{1to8%}, %%ymm27, %%ymm4\n\t"
            "vfmadd231ps 172(%[a])%{1to8%}, %%ymm27, %%ymm5\n\t"
            "vfmadd231ps 204(%[a])%{1to8%}, %%ymm27, %%ymm6\n\t"
            "vfmadd231ps 236(%[a])%{1to8%}, %%ymm27, %%ymm7\n\t"
            "vmulps 16(%[a])%{1to8%}, %%ymm28, %%ymm8\n\t"
            "vmulps 48(%[a])%{1to8%}, %%ymm28, %%ymm9\n\t"
            "vmulps 80(%[a])%{1to8%}, %%ymm28, %%ymm10\n\t"
            "vmulps 112(%[a])%{1to8%}, %%ymm28, %%ymm11\n\t"
            "vmulps 144(%[a])%{1to8%}, %%ymm28, %%ymm12\n\t"
            "vmulps 176(%[a])%{1to8%}, %%ymm28, %%ymm13\n\t"
            "vmulps 208(%[a])%{1to8%}, %%ymm28, %%ymm14\n\t"
            "vmulps 240(%[a])%{1to8%}, %%ymm28, %%ymm15\n\t"
            "vfmadd231ps 20(%[a])%{1to8%}, %%ymm29, %%ymm8\n\t"
            "vfmadd231ps 52(%[a])%{1to8%}, %%ymm29, %%ymm9\n\t"
            "vfmadd231ps 84(%[a])%{1to8%}, %%ymm29, %%ymm10\n\t"
            "vfmadd231ps 116(%[a])%{1to8%}, %%ymm29, %%ymm11\n\t"
            "vfmadd231ps 148(%[a])%{1to8%}, %%ymm29, %%ymm12\n\t"
            "vfmadd231ps 180(%[a])%{1to8%}, %%ymm29, %%ymm13\n\t"
            "vfmadd231ps 212(%[a])%{1to8%}, %%ymm29, %%ymm14\n\t"
            "vfmadd231ps 244(%[a])%{1to8%}, %%ymm29, %%ymm15\n\t"
            "vfmadd231ps 24(%[a])%{1to8%}, %%ymm30, %%ymm8\n\t"
            "vfmadd231ps 56(%[a])%{1to8%}, %%ymm30, %%ymm9\n\t"
            "vfmadd231ps 88(%[a])%{1to8%}, %%ymm30, %%ymm10\n\t"
            "vfmadd231ps 120(%[a])%{1to8%}, %%ymm30, %%ymm11\n\t"
            "vfmadd231ps 152(%[a])%{1to8%}, %%ymm30, %%ymm12\n\t"
            "vfmadd231ps 184(%[a])%{1to8%}, %%ymm30, %%ymm13\n\t"
            "vfmadd231ps 216(%[a])%{1to8%}, %%ymm30, %%ymm14\n\t"
            "vfmadd231ps 248(%[a])%{1to8%}, %%ymm30, %%ymm15\n\t"
            "vfmadd231ps 28(%[a])%{1to8%}, %%ymm31, %%ymm8\n\t"
            "vfmadd231ps 60(%[a])%{1to8%}, %%ymm31, %%ymm9\n\t"
            "vfmadd231ps 92(%[a])%{1to8%}, %%ymm31, %%ymm10\n\t"
            "vfmadd231ps 124(%[a])%{1to8%}, %%ymm31, %%ymm11\n\t"
            "vfmadd231ps 156(%[a])%{1to8%}, %%ymm31, %%ymm12\n\t"
            "vfmadd231ps 188(%[a])%{1to8%}, %%ymm31, %%ymm13\n\t"
            "vfmadd231ps 220(%[a])%{1to8%}, %%ymm31, %%ymm14\n\t"
            "vfmadd231ps 252(%[a])%{1to8%}, %%ymm31, %%ymm15\n\t"
            "vaddps %%ymm8, %%ymm0, %%ymm0\n\t"
            "vmovups %%ymm0, 0(%[c])\n\t"
            "vaddps %%ymm9, %%ymm1, %%ymm1\n\t"
            "vmovups %%ymm1, 32(%[c])\n\t"
            "vaddps %%ymm10, %%ymm2, %%ymm2\n\t"
            "vmovups %%ymm2, 64(%[c])\n\t"
            "vaddps %%ymm11, %%ymm3, %%ymm3\n\t"
            "vmovups %%ymm3, 96(%[c])\n\t"
            "vaddps %%ymm12, %%ymm4, %%ymm4\n\t"
            "vmovups %%ymm4, 128(%[c])\n\t"
            "vaddps %%ymm13, %%ymm5, %%ymm5\n\t"
            "vmovups %%ymm5, 160(%[c])\n\t"
            "vaddps %%ymm14, %%ymm6, %%ymm6\n\t"
            "vmovups %%ymm6, 192(%[c])\n\t"
            "vaddps %%ymm15, %%ymm7, %%ymm7\n\t"
            "vmovups %%ymm7, 224(%[c])\n\t"
        : : [a] "r"(a),[b] "r"(b),[c] "r"(c) : "memory", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "ymm16", "ymm17", "ymm18", "ymm19", "ymm20", "ymm21", "ymm22", "ymm23", "ymm24", "ymm25", "ymm26", "ymm27", "ymm28", "ymm29", "ymm30", "ymm31");
}

__attribute__((aligned(64)))
void challenge_gemm(const float * restrict A, const float * restrict B, float * restrict C,
                    int M, int N, int K) {
#if defined(__AVX512F__) && defined(__AVX512VL__)
    if (__builtin_expect(((M ^ 8) | (N ^ 8) | (K ^ 8)) == 0, 1)) {
        wide8(A, B, C);
        return;
    }
#elif defined(__x86_64__)
    if (__builtin_expect(((M ^ 8) | (N ^ 8) | (K ^ 8)) == 0, 1) && __builtin_cpu_supports("avx512vl")) {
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
