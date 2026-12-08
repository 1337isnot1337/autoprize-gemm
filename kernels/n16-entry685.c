/*
 * FP32 GEMM with a 4x16 register tile for the 16x16x16 shape.
 * Public schedules used in the derivation:
 *   rpinho, avx2-zen3-lookahead-wrap-earlystore-n16
 *   https://autoprize.org/api/submission?id=478
 *   froid, froid-zen3-4bptr-earlyst-n16-v5
 *   https://autoprize.org/api/submission?id=584
 *   1337isnot1337 (Cinna Davis), Davis lookahead tile 16
 *   https://autoprize.org/api/submission?id=289
 */
#include <stddef.h>

static __attribute__((noinline, cold)) void gemm_fallback(
    const float *restrict A, const float *restrict B, float *restrict C,
    int M, int N, int K) {
    if (M <= 0 || N <= 0)
        return;

    for (int i = 0; i < M; ++i) {
        float *ci = C + (size_t)i * N;
        for (int j = 0; j < N; ++j)
            ci[j] = 0.0f;
        for (int k = 0; k < K; ++k) {
            float a = A[(size_t)i * K + k];
            const float *bk = B + (size_t)k * N;
            for (int j = 0; j < N; ++j)
                ci[j] += a * bk[j];
        }
    }
}

__attribute__((aligned(64)))
void challenge_gemm(const float *restrict A, const float *restrict B,
                    float *restrict C, int M, int N, int K) {
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 16) | (N ^ 16) | (K ^ 16)) == 0, 1)) {
        const float *a = A + 32;
        const float *b = B + 32;
        float *c = C + 32;
        unsigned tiles = 4;

        /* Advance only A and C at the four-row boundary. Every B address
         * uses the same base and a displacement fixed by the depth step. */
        __asm__ volatile (
            /* Keep B[0] in ymm12/13 and B[1] in ymm10/11 for all four row tiles. */
            "vmovups -128(%[b]), %%ymm12\n\t"
            "vmovups -96(%[b]), %%ymm13\n\t"
            "vmovups -64(%[b]), %%ymm10\n\t"
            "vmovups -32(%[b]), %%ymm11\n\t"
            ".p2align 5\n\t"
            "1:\n\t"
            /* k = 0. */
            "vbroadcastss 64(%[a]), %%ymm14\n\t"
            "vbroadcastss -128(%[a]), %%ymm15\n\t"
            "vmulps %%ymm12, %%ymm14, %%ymm6\n\t"
            "vmulps %%ymm13, %%ymm14, %%ymm7\n\t"
            "vbroadcastss 0(%[a]), %%ymm14\n\t"
            "vmulps %%ymm12, %%ymm15, %%ymm0\n\t"
            "vmulps %%ymm13, %%ymm15, %%ymm1\n\t"
            "vbroadcastss -64(%[a]), %%ymm15\n\t"
            "vmulps %%ymm12, %%ymm14, %%ymm4\n\t"
            "vmulps %%ymm13, %%ymm14, %%ymm5\n\t"
            "vbroadcastss 68(%[a]), %%ymm14\n\t"
            "vmulps %%ymm12, %%ymm15, %%ymm2\n\t"
            "vmulps %%ymm13, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -124(%[a]), %%ymm15\n\t"
            /* Start refilling ymm8/9 while the resident B[1] is in use. */
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"
            "vbroadcastss 4(%[a]), %%ymm14\n\t"
            "vmovups 0(%[b]), %%ymm8\n\t"
            "vmovups 32(%[b]), %%ymm9\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"
            "vbroadcastss -60(%[a]), %%ymm15\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
            "vbroadcastss 72(%[a]), %%ymm14\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -120(%[a]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
            "vbroadcastss 8(%[a]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
            "vbroadcastss -56(%[a]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
            "vbroadcastss 76(%[a]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -116(%[a]), %%ymm15\n\t"
            "vmovups 64(%[b]), %%ymm8\n\t"
            "vmovups 96(%[b]), %%ymm9\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
            "vbroadcastss 12(%[a]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
            "vbroadcastss -52(%[a]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
            "vbroadcastss 80(%[a]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -112(%[a]), %%ymm15\n\t"
            "vmovups 128(%[b]), %%ymm8\n\t"
            "vmovups 160(%[b]), %%ymm9\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
            "vbroadcastss 16(%[a]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
            "vbroadcastss -48(%[a]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
            "vbroadcastss 84(%[a]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -108(%[a]), %%ymm15\n\t"
            "vmovups 192(%[b]), %%ymm8\n\t"
            "vmovups 224(%[b]), %%ymm9\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
            "vbroadcastss 20(%[a]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
            "vbroadcastss -44(%[a]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
            "vbroadcastss 88(%[a]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -104(%[a]), %%ymm15\n\t"
            "vmovups 256(%[b]), %%ymm8\n\t"
            "vmovups 288(%[b]), %%ymm9\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
            "vbroadcastss 24(%[a]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
            "vbroadcastss -40(%[a]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
            "vbroadcastss 92(%[a]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -100(%[a]), %%ymm15\n\t"
            "vmovups 320(%[b]), %%ymm8\n\t"
            "vmovups 352(%[b]), %%ymm9\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
            "vbroadcastss 28(%[a]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
            "vbroadcastss -36(%[a]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
            "vbroadcastss 96(%[a]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -96(%[a]), %%ymm15\n\t"
            "vmovups 384(%[b]), %%ymm8\n\t"
            "vmovups 416(%[b]), %%ymm9\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
            "vbroadcastss 32(%[a]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
            "vbroadcastss -32(%[a]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
            "vbroadcastss 100(%[a]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -92(%[a]), %%ymm15\n\t"
            "vmovups 448(%[b]), %%ymm8\n\t"
            "vmovups 480(%[b]), %%ymm9\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
            "vbroadcastss 36(%[a]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
            "vbroadcastss -28(%[a]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
            "vbroadcastss 104(%[a]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -88(%[a]), %%ymm15\n\t"
            "vmovups 512(%[b]), %%ymm8\n\t"
            "vmovups 544(%[b]), %%ymm9\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
            "vbroadcastss 40(%[a]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
            "vbroadcastss -24(%[a]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
            "vbroadcastss 108(%[a]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -84(%[a]), %%ymm15\n\t"
            "vmovups 576(%[b]), %%ymm8\n\t"
            "vmovups 608(%[b]), %%ymm9\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
            "vbroadcastss 44(%[a]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
            "vbroadcastss -20(%[a]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
            "vbroadcastss 112(%[a]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -80(%[a]), %%ymm15\n\t"
            "vmovups 640(%[b]), %%ymm8\n\t"
            "vmovups 672(%[b]), %%ymm9\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
            "vbroadcastss 48(%[a]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
            "vbroadcastss -16(%[a]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
            "vbroadcastss 116(%[a]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -76(%[a]), %%ymm15\n\t"
            "vmovups 704(%[b]), %%ymm8\n\t"
            "vmovups 736(%[b]), %%ymm9\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
            "vbroadcastss 52(%[a]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
            "vbroadcastss -12(%[a]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
            "vbroadcastss 120(%[a]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -72(%[a]), %%ymm15\n\t"
            "vmovups 768(%[b]), %%ymm8\n\t"
            "vmovups 800(%[b]), %%ymm9\n\t"
            /* k = 14. */
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
            "vbroadcastss 56(%[a]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
            "vbroadcastss -8(%[a]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
            "vbroadcastss 124(%[a]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -68(%[a]), %%ymm15\n\t"
            "vmovups 832(%[b]), %%ymm8\n\t"
            "vmovups 864(%[b]), %%ymm9\n\t"
            /* k = 15 and the cross-tile transition. */
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
            "vbroadcastss 60(%[a]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
            "vbroadcastss -4(%[a]), %%ymm15\n\t"
            "vmovups %%ymm6, 64(%[c])\n\t"
            "vmovups %%ymm7, 96(%[c])\n\t"
            "vmovups %%ymm0, -128(%[c])\n\t"
            "vmovups %%ymm1, -96(%[c])\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vmovups %%ymm4, 0(%[c])\n\t"
            "vmovups %%ymm5, 32(%[c])\n\t"
            "vmovups %%ymm2, -64(%[c])\n\t"
            "vmovups %%ymm3, -32(%[c])\n\t"
            "addq $256, %[a]\n\t"
            "addq $256, %[c]\n\t"
            "decl %[tiles]\n\t"
            "jnz 1b\n\t"
            : [a] "+&r"(a), [c] "+&r"(c), [tiles] "+&r"(tiles)
            : [b] "r"(b)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7",
              "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14",
              "ymm15", "cc", "memory"
        );
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}
