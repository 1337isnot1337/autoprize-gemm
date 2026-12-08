/* Derived from froid's AutoPrize #759 4x16 AVX2/FMA kernel.
 * https://autoprize.org/api/submission?id=759
 * Cross-tile depth-30/31 and depth-0/1 handoff for the 32-square case.
 * The shared half-panel loop follows kosters #470.
 * https://autoprize.org/api/submission?id=470
 * Resident depth-zero B follows runner2 #633.
 * https://autoprize.org/api/submission?id=633
 */
#include <stddef.h>

#define EDGE_A(K, SIDE, P, A) \
    "vbroadcastss " EDGE_##SIDE "+" #K "(%[" #P "]), %%ymm" #A "\n\t"
#define EDGE_F(A, B0, B1, C0, C1) \
    "vfmadd231ps " B0 ", %%ymm" #A ", %%ymm" #C0 "\n\t" \
    "vfmadd231ps " B1 ", %%ymm" #A ", %%ymm" #C1 "\n\t"
#define EDGE_M(A, B0, B1, C0, C1) \
    "vmulps " B0 ", %%ymm" #A ", %%ymm" #C0 "\n\t" \
    "vmulps " B1 ", %%ymm" #A ", %%ymm" #C1 "\n\t"
#define EDGE_STORE(SIDE, P, C0, C1) \
    "vmovups %%ymm" #C0 ", " EDGE_##SIDE "(%[" #P "])\n\t" \
    "vmovups %%ymm" #C1 ", " EDGE_##SIDE "+32(%[" #P "])\n\t"
#define EDGE_L "-128"
#define EDGE_H "0"

#define K4_32_V9(K, B0, B1, NB0, NB1, NBREG, NBOFF) \
            EDGE_A(K, L, a0, 12) \
            EDGE_A(K, H, a0, 13) \
            EDGE_F(12, B0, B1, 0, 1) \
            EDGE_A(K, L, a2, 12) \
            EDGE_F(13, B0, B1, 2, 3) \
            EDGE_A(K, H, a2, 13) \
            EDGE_F(12, B0, B1, 4, 5) \
            "vfmadd231ps " B0 ", %%ymm13, %%ymm6\n\t" \
            "vmovups " #NBOFF "(" NBREG "), " NB0 "\n\t" \
            "vfmadd231ps " B1 ", %%ymm13, %%ymm7\n\t" \
            "vmovups " #NBOFF "+32(" NBREG "), " NB1 "\n\t"

static __attribute__((noinline, cold)) void
gemm_fallback(const float *restrict A, const float *restrict B, float *restrict C,
              int M, int N, int K) {
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) {
            float s = 0.0f;
            for (int k = 0; k < K; ++k)
                s += A[(size_t)i * K + k] * B[(size_t)k * N + j];
            C[(size_t)i * N + j] = s;
        }
}

__attribute__((hot, aligned(64)))
void challenge_gemm(const float *restrict A, const float *restrict B,
                    float *restrict C, int M, int N, int K) {
    if (M <= 0 || N <= 0) return;
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 32) | (N ^ 32) | (K ^ 32)) != 0, 0)) {
        gemm_fallback(A, B, C, M, N, K);
        return;
    }
    const float *a0 = A + 32;
    const float *a2 = A + 96;
    const float *b0 = B + 96;
    const float *b1 = B + 160;
    float *c0 = C + 32;
    float *c2 = C + 96;
    long panels = 2, mcnt, kcnt;
    /* YMM0..7 hold the four pairs of C accumulators. YMM8..11 carry
       moving B, YMM12/13 broadcast A, and YMM14/15 keep the successor
       tile's B[0] available across the whole panel. */
    __asm__ __volatile__ (
        "4:\n\t"
        "mov $8, %[mcnt]\n\t"
        /* Seed depths 0/1 before the first tile. */
        "vmovups -384(%[b0]), %%ymm14\n\t"
        "vmovups -352(%[b0]), %%ymm15\n\t"
        "vmovups -256(%[b0]), %%ymm10\n\t"
        "vmovups -224(%[b0]), %%ymm11\n\t"
        EDGE_A(0, L, a0, 12)
        EDGE_A(0, H, a0, 13)
        EDGE_M(12, "%%ymm14", "%%ymm15", 0, 1)
        EDGE_A(0, L, a2, 12)
        EDGE_M(13, "%%ymm14", "%%ymm15", 2, 3)
        EDGE_A(0, H, a2, 13)
        EDGE_M(12, "%%ymm14", "%%ymm15", 4, 5)
        "vmovups -128(%[b0]), %%ymm8\n\t"
        EDGE_M(13, "%%ymm14", "%%ymm15", 6, 7)
        "vmovups -96(%[b0]), %%ymm9\n\t"
        K4_32_V9( 4, "%%ymm10", "%%ymm11", "%%ymm10", "%%ymm11", "%[b0]",    0)
        "jmp 3f\n\t"
        ".p2align 5\n\t"
        "2:\n\t"
        /* Drain and seed with two A scratch registers.
           Reuse the retired B[30] bank for the successor B[1].
           Store each old C pair before seeding the new pair. */
        "sub $3584, %[b0]\n\t"
        "sub $3584, %[b1]\n\t"
        EDGE_A(24, L, a0, 12)
        EDGE_A(24, H, a0, 13)
        EDGE_F(12, "%%ymm8", "%%ymm9", 0, 1)
        EDGE_A(28, L, a0, 12)
        EDGE_F(13, "%%ymm8", "%%ymm9", 2, 3)
        EDGE_A(28, H, a0, 13)
        EDGE_F(12, "%%ymm10", "%%ymm11", 0, 1)
        EDGE_A(24, L, a2, 12)
        EDGE_F(13, "%%ymm10", "%%ymm11", 2, 3)
        EDGE_A(24, H, a2, 13)
        "add $416, %[a0]\n\t"
        EDGE_F(12, "%%ymm8", "%%ymm9", 4, 5)
        EDGE_A(28, L, a2, 12)
        EDGE_F(13, "%%ymm8", "%%ymm9", 6, 7)
        EDGE_A(0, L, a0, 13)
        "vmovups -256(%[b0]), %%ymm8\n\t"
        EDGE_STORE(L, c0, 0, 1)
        EDGE_M(13, "%%ymm14", "%%ymm15", 0, 1)
        EDGE_A(4, L, a0, 13)
        "vmovups -224(%[b0]), %%ymm9\n\t"
        EDGE_F(12, "%%ymm10", "%%ymm11", 4, 5)
        EDGE_A(28, H, a2, 12)
        EDGE_F(13, "%%ymm8", "%%ymm9", 0, 1)
        EDGE_STORE(H, c0, 2, 3)
        EDGE_A(0, H, a0, 13)
        EDGE_F(12, "%%ymm10", "%%ymm11", 6, 7)
        "add $416, %[a2]\n\t"
        EDGE_A(0, L, a2, 12)
        EDGE_M(13, "%%ymm14", "%%ymm15", 2, 3)
        EDGE_A(4, H, a0, 13)
        "vmovups 0(%[b0]), %%ymm10\n\t"
        EDGE_STORE(L, c2, 4, 5)
        EDGE_M(12, "%%ymm14", "%%ymm15", 4, 5)
        EDGE_A(4, L, a2, 12)
        "vmovups 32(%[b0]), %%ymm11\n\t"
        EDGE_F(13, "%%ymm8", "%%ymm9", 2, 3)
        EDGE_A(0, H, a2, 13)
        EDGE_F(12, "%%ymm8", "%%ymm9", 4, 5)
        EDGE_STORE(H, c2, 6, 7)
        EDGE_M(13, "%%ymm14", "%%ymm15", 6, 7)
        EDGE_A(4, H, a2, 13)
        /* Refill B[2] as the final successor B[1] uses retire. */
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm6\n\t"
        "vmovups -128(%[b0]), %%ymm8\n\t"
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm7\n\t"
        "vmovups -96(%[b0]), %%ymm9\n\t"
        "add $512, %[c0]\n\t"
        "add $512, %[c2]\n\t"
        "3:\n\t"
        /* Depths 2..29 with the #759 two-pointer moving B schedule. */
        K4_32_V9( 8, "%%ymm8",  "%%ymm9",  "%%ymm8",  "%%ymm9",  "%[b1]", -128)
        K4_32_V9(12, "%%ymm10", "%%ymm11", "%%ymm10", "%%ymm11", "%[b1]",    0)
        "add $512, %[b0]\n\t" "add $512, %[b1]\n\t"
        K4_32_V9(16, "%%ymm8",  "%%ymm9",  "%%ymm8",  "%%ymm9",  "%[b0]", -128)
        K4_32_V9(20, "%%ymm10", "%%ymm11", "%%ymm10", "%%ymm11", "%[b0]",    0)
        K4_32_V9(24, "%%ymm8",  "%%ymm9",  "%%ymm8",  "%%ymm9",  "%[b1]", -128)
        K4_32_V9(28, "%%ymm10", "%%ymm11", "%%ymm10", "%%ymm11", "%[b1]",    0)
        "add $512, %[b0]\n\t" "add $512, %[b1]\n\t"
        "add $32, %[a0]\n\t"  "add $32, %[a2]\n\t"
        "mov $2, %[kcnt]\n\t"
        ".p2align 5\n\t"
        "1:\n\t"
        K4_32_V9( 0, "%%ymm8",  "%%ymm9",  "%%ymm8",  "%%ymm9",  "%[b0]", -128)
        K4_32_V9( 4, "%%ymm10", "%%ymm11", "%%ymm10", "%%ymm11", "%[b0]",    0)
        K4_32_V9( 8, "%%ymm8",  "%%ymm9",  "%%ymm8",  "%%ymm9",  "%[b1]", -128)
        K4_32_V9(12, "%%ymm10", "%%ymm11", "%%ymm10", "%%ymm11", "%[b1]",    0)
        "add $512, %[b0]\n\t" "add $512, %[b1]\n\t"
        K4_32_V9(16, "%%ymm8",  "%%ymm9",  "%%ymm8",  "%%ymm9",  "%[b0]", -128)
        K4_32_V9(20, "%%ymm10", "%%ymm11", "%%ymm10", "%%ymm11", "%[b0]",    0)
        K4_32_V9(24, "%%ymm8",  "%%ymm9",  "%%ymm8",  "%%ymm9",  "%[b1]", -128)
        K4_32_V9(28, "%%ymm10", "%%ymm11", "%%ymm10", "%%ymm11", "%[b1]",    0)
        "add $512, %[b0]\n\t" "add $512, %[b1]\n\t"
        "add $32, %[a0]\n\t"  "add $32, %[a2]\n\t"
        "dec %[kcnt]\n\t" "jnz 1b\n\t"
        K4_32_V9( 0, "%%ymm8",  "%%ymm9",  "%%ymm8",  "%%ymm9",  "%[b0]", -128)
        K4_32_V9( 4, "%%ymm10", "%%ymm11", "%%ymm10", "%%ymm11", "%[b0]",    0)
        K4_32_V9( 8, "%%ymm8",  "%%ymm9",  "%%ymm8",  "%%ymm9",  "%[b1]", -128)
        K4_32_V9(12, "%%ymm10", "%%ymm11", "%%ymm10", "%%ymm11", "%[b1]",    0)
        "add $512, %[b0]\n\t" "add $512, %[b1]\n\t"
        K4_32_V9(16, "%%ymm8",  "%%ymm9",  "%%ymm8",  "%%ymm9",  "%[b0]", -128)
        K4_32_V9(20, "%%ymm10", "%%ymm11", "%%ymm10", "%%ymm11", "%[b0]",    0)
        "dec %[mcnt]\n\t"
        "jnz 2b\n\t"
        /* Final row tile: drain without touching successor A or B. */
        EDGE_A(24, L, a0, 12)
        EDGE_A(24, H, a0, 13)
        EDGE_A(24, L, a2, 14)
        EDGE_A(24, H, a2, 15)
        EDGE_F(12, "%%ymm8", "%%ymm9", 0, 1)
        EDGE_F(13, "%%ymm8", "%%ymm9", 2, 3)
        EDGE_F(14, "%%ymm8", "%%ymm9", 4, 5)
        EDGE_F(15, "%%ymm8", "%%ymm9", 6, 7)
        EDGE_A(28, L, a0, 12)
        EDGE_A(28, H, a0, 13)
        EDGE_A(28, L, a2, 14)
        EDGE_A(28, H, a2, 15)
        EDGE_F(12, "%%ymm10", "%%ymm11", 0, 1)
        EDGE_STORE(L, c0, 0, 1)
        EDGE_F(13, "%%ymm10", "%%ymm11", 2, 3)
        EDGE_STORE(H, c0, 2, 3)
        EDGE_F(14, "%%ymm10", "%%ymm11", 4, 5)
        EDGE_STORE(L, c2, 4, 5)
        EDGE_F(15, "%%ymm10", "%%ymm11", 6, 7)
        EDGE_STORE(H, c2, 6, 7)
        /* Rebase from the last tile to the first tile of the right panel. */
        "dec %[panels]\n\t"
        "jz 5f\n\t"
        "sub $3680, %[a0]\n\t" "sub $3680, %[a2]\n\t"
        "sub $3520, %[b0]\n\t" "sub $3520, %[b1]\n\t"
        "sub $3520, %[c0]\n\t" "sub $3520, %[c2]\n\t"
        "jmp 4b\n\t"
        "5:\n\t"
        : [a0] "+r"(a0), [a2] "+r"(a2), [b0] "+r"(b0), [b1] "+r"(b1),
          [c0] "+r"(c0), [c2] "+r"(c2), [panels] "+r"(panels),
          [mcnt] "=&r"(mcnt), [kcnt] "=&r"(kcnt)
        :
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","memory","cc"
    );
    return;
#endif
    gemm_fallback(A, B, C, M, N, K);
}
