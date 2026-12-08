/*
 * The four-row stripe traversal is adapted from Davis's AutoPrize #525
 * (https://autoprize.org/api/submission?id=525) and its direct B-view port
 * in parent-mix/directstripe.py. That lineage includes tcb_dna's #456
 * (https://autoprize.org/api/submission?id=456).
 *
 * This 64x64 specialization reads A and B in their native row-major layout.
 * A four-row stripe is evaluated as 24, 24, and 16 output columns.
 * All tile accumulators stay in registers until the final stores.
 */
#include <stddef.h>

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)

#define CLEAR(REG) "vxorps %%" #REG ", %%" #REG ", %%" #REG "\n\t"
#define LOAD_B(K, J, REG) "vmovups 256*" #K "+" #J "(%[b]), %%" #REG "\n\t"
#define LOAD_A(K, ROW, REG) "vbroadcastss 4*" #K "+" #ROW "(%[a]), %%" #REG "\n\t"
#define FMA(B, A, C) "vfmadd231ps %%" #B ", %%" #A ", %%" #C "\n\t"
#define STORE(REG, OFFSET) "vmovups %%" #REG ", " #OFFSET "(%[c])\n\t"

#define ROW24(K, ROW, C0, C1, C2)                                      \
    LOAD_A(K, ROW, ymm15) FMA(ymm12, ymm15, C0) FMA(ymm13, ymm15, C1)   \
    FMA(ymm14, ymm15, C2)

#define DEPTH24(K)                                                     \
    LOAD_B(K, 0, ymm12) LOAD_B(K, 32, ymm13) LOAD_B(K, 64, ymm14)       \
    ROW24(K, 0, ymm0, ymm1, ymm2)                                      \
    ROW24(K, 256, ymm3, ymm4, ymm5)                                    \
    ROW24(K, 512, ymm6, ymm7, ymm8)                                    \
    ROW24(K, 768, ymm9, ymm10, ymm11)

#define ROW16(K, ROW, C0, C1)                                          \
    LOAD_A(K, ROW, ymm10) FMA(ymm8, ymm10, C0) FMA(ymm9, ymm10, C1)

#define DEPTH16(K)                                                     \
    LOAD_B(K, 0, ymm8) LOAD_B(K, 32, ymm9)                               \
    ROW16(K, 0, ymm0, ymm1)                                            \
    ROW16(K, 256, ymm2, ymm3)                                          \
    ROW16(K, 512, ymm4, ymm5)                                          \
    ROW16(K, 768, ymm6, ymm7)

/* Each iteration takes four FP32 values from each of four A rows and
 * four 256-byte B rows. Only the pointers and vector registers advance. */
#define FOUR_DEPTH_STEPS(STEP)                                         \
    ".p2align 5\n\t" "1:\n\t"                                          \
    STEP(0) STEP(1) STEP(2) STEP(3)                                     \
    "addq $16, %[a]\n\t" "addq $1024, %[b]\n\t"                         \
    "cmpq %[end], %[a]\n\t" "jne 1b\n\t"

static inline __attribute__((always_inline)) void tile_4x24(
    const float *a, const float *b, float *c) {
    const float *end = a + 64;
    __asm__ volatile (
        CLEAR(ymm0) CLEAR(ymm1) CLEAR(ymm2) CLEAR(ymm3)
        CLEAR(ymm4) CLEAR(ymm5) CLEAR(ymm6) CLEAR(ymm7)
        CLEAR(ymm8) CLEAR(ymm9) CLEAR(ymm10) CLEAR(ymm11)
        FOUR_DEPTH_STEPS(DEPTH24)
        STORE(ymm0, 0)   STORE(ymm1, 32)  STORE(ymm2, 64)
        STORE(ymm3, 256) STORE(ymm4, 288) STORE(ymm5, 320)
        STORE(ymm6, 512) STORE(ymm7, 544) STORE(ymm8, 576)
        STORE(ymm9, 768) STORE(ymm10, 800) STORE(ymm11, 832)
        : [a] "+&r" (a), [b] "+&r" (b)
        : [end] "r" (end), [c] "r" (c)
        : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7",
          "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14",
          "ymm15", "cc", "memory"
    );
}

static inline __attribute__((always_inline)) void tile_4x16(
    const float *a, const float *b, float *c) {
    const float *end = a + 64;
    __asm__ volatile (
        CLEAR(ymm0) CLEAR(ymm1) CLEAR(ymm2) CLEAR(ymm3)
        CLEAR(ymm4) CLEAR(ymm5) CLEAR(ymm6) CLEAR(ymm7)
        FOUR_DEPTH_STEPS(DEPTH16)
        STORE(ymm0, 0)   STORE(ymm1, 32)
        STORE(ymm2, 256) STORE(ymm3, 288)
        STORE(ymm4, 512) STORE(ymm5, 544)
        STORE(ymm6, 768) STORE(ymm7, 800)
        : [a] "+&r" (a), [b] "+&r" (b)
        : [end] "r" (end), [c] "r" (c)
        : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7",
          "ymm8", "ymm9", "ymm10", "cc", "memory"
    );
}

static void product64(const float *a, const float *b, float *c) {
    for (int i = 0; i < 64; i += 4) {
        const float *left = a + i * 64;
        float *out = c + i * 64;
        for (int j = 0; j < 48; j += 24)
            tile_4x24(left, b + j, out + j);
        tile_4x16(left, b + 48, out + 48);
    }
}

#undef FOUR_DEPTH_STEPS
#undef DEPTH16
#undef ROW16
#undef DEPTH24
#undef ROW24
#undef STORE
#undef FMA
#undef LOAD_A
#undef LOAD_B
#undef CLEAR
#endif

void challenge_gemm(const float *restrict a, const float *restrict b,
                    float *restrict c, int m, int n, int k) {
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
    if (m == 64 && n == 64 && k == 64) {
        product64(a, b, c);
        return;
    }
#endif
    if (m <= 0 || n <= 0) return;
    if (k <= 0) {
        for (size_t i = 0; i < (size_t)m * n; ++i) c[i] = 0.0f;
        return;
    }
    for (int i = 0; i < m; ++i) {
        float *out = c + (size_t)i * n;
        const float *left = a + (size_t)i * k;
        for (int j = 0; j < n; ++j) out[j] = 0.0f;
        for (int depth = 0; depth < k; ++depth) {
            const float *right = b + (size_t)depth * n;
            for (int j = 0; j < n; ++j) out[j] += left[depth] * right[j];
        }
    }
}
