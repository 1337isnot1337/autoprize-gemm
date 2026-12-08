/*
 * Derived from mustafa najm's 2x32 A-register mixed-depth kernel, #440
 * https://autoprize.org/api/submission?id=440
 * The native B view follows Davis's local parent-mix direct-stripe64
 * experiment, whose mixed-depth source lineage is tcb_dna #456
 * https://autoprize.org/api/submission?id=456
 *
 * The 64x64x64 path uses conventional FP32 FMAs. Each A scalar lives in a
 * broadcast register across a full 32-column tile. The staggered three-row
 * schedule starts the next depth in registers retired by the last column
 * group, reusing each B vector across three rows without scratch space.
 */
#include <stddef.h>

static __attribute__((noinline, cold)) void gemm_fallback(
    const float *restrict a, const float *restrict b, float *restrict c,
    int m, int n, int k)
{
    if (m <= 0 || n <= 0)
        return;
    enum { width_limit = 16 };
    for (int i = 0; i < m; ++i) {
        float *out = c + (size_t)i * n;
        for (int j = 0; j < n;) {
            const int width = n - j < width_limit ? n - j : width_limit;
            double sum[width_limit] = {0.0};
            for (int p = 0; p < k; ++p) {
                const double left = a[(size_t)i * k + p];
                const float *right = b + (size_t)p * n + j;
                for (int col = 0; col < width; ++col)
                    sum[col] += left * (double)right[col];
            }
            for (int col = 0; col < width; ++col)
                out[j + col] = (float)sum[col];
            j += width;
        }
    }
}

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)

#define BROADCAST(base, depth, reg) \
    "vbroadcastss " #base "+" #depth "(%[a]), %%ymm" #reg "\n\t"
#define LOAD(depth, col, reg) \
    "vmovups " #depth "+" #col "(%[b]), %%ymm" #reg "\n\t"
#define FMA(a, b, c) \
    "vfmadd231ps %%ymm" #b ", %%ymm" #a ", %%ymm" #c "\n\t"
#define ZERO(reg) \
    "vxorps %%ymm" #reg ", %%ymm" #reg ", %%ymm" #reg "\n\t"
#define STORE(off, reg) \
    "vmovups %%ymm" #reg ", " #off "(%[c])\n\t"

#define ZERO2 ZERO(0) ZERO(1) ZERO(2) ZERO(3) ZERO(4) ZERO(5) ZERO(6) ZERO(7)
#define ZERO3 ZERO2 ZERO(8) ZERO(9) ZERO(10) ZERO(11)
#define STORE2 \
    STORE(0, 0) STORE(32, 1) STORE(64, 2) STORE(96, 3) \
    STORE(256, 4) STORE(288, 5) STORE(320, 6) STORE(352, 7)
#define STORE3 STORE2 STORE(512, 8) STORE(544, 9) STORE(576, 10) STORE(608, 11)
#define CLOBBERS \
    "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", \
    "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", \
    "cc", "memory"

#define DIRECT2_COL(bo, col, c0, c1) \
    LOAD(bo, col, 12) FMA(8, 12, c0) FMA(9, 12, c1)
#define DIRECT2(ao, bo) \
    BROADCAST(0, ao, 8) BROADCAST(256, ao, 9) \
    DIRECT2_COL(bo, 0, 0, 4) DIRECT2_COL(bo, 32, 1, 5) \
    DIRECT2_COL(bo, 64, 2, 6) DIRECT2_COL(bo, 96, 3, 7)

static inline __attribute__((always_inline)) void tile2(
    const float *a, const float *b, float *c)
{
    unsigned groups = 16;
    __asm__ volatile (
        ZERO2
        ".p2align 5\n\t"
        "1:\n\t"
        DIRECT2(0, 0) DIRECT2(4, 256) DIRECT2(8, 512) DIRECT2(12, 768)
        "addq $16, %[a]\n\t"
        "addq $1024, %[b]\n\t"
        "decl %[groups]\n\t"
        "jnz 1b\n\t"
        STORE2
        : [a] "+&r"(a), [b] "+&r"(b), [groups] "+&r"(groups)
        : [c] "r"(c)
        : CLOBBERS);
}

#define HEAD3(ao, bo, a0, a1, a2, b0) \
    BROADCAST(0, ao, a0) BROADCAST(256, ao, a1) BROADCAST(512, ao, a2) \
    LOAD(bo, 0, b0)
#define FMA3(a0, a1, a2, b0, c0, c1, c2) \
    FMA(a0, b0, c0) FMA(a1, b0, c1) FMA(a2, b0, c2)
#define BODY3(bo, a0, a1, a2, b0) \
    FMA3(a0, a1, a2, b0, 0, 4, 8) LOAD(bo, 32, b0) \
    FMA3(a0, a1, a2, b0, 1, 5, 9) LOAD(bo, 64, b0) \
    FMA3(a0, a1, a2, b0, 2, 6, 10) LOAD(bo, 96, b0)
#define TAIL3(bo, a0, a1, a2, b0) \
    BODY3(bo, a0, a1, a2, b0) FMA3(a0, a1, a2, b0, 3, 7, 11)
/* Rotates (a0,a1,a2,b0) to (a1,a2,b0,a0). Four depths restore the
 * register roles at the back edge. No load runs beyond depth 63. */
#define PIPE3(bo, next_a, next_b, a0, a1, a2, b0) \
    BODY3(bo, a0, a1, a2, b0) \
    FMA(a0, b0, 3) LOAD(next_b, 0, a0) \
    FMA(a1, b0, 7) BROADCAST(0, next_a, a1) \
    FMA(a2, b0, 11) BROADCAST(256, next_a, a2) BROADCAST(512, next_a, b0)

static inline __attribute__((always_inline)) void tile3(
    const float *a, const float *b, float *c)
{
    unsigned groups = 15;
    __asm__ volatile (
        ZERO3
        HEAD3(0, 0, 12, 13, 14, 15)
        ".p2align 5\n\t"
        "1:\n\t"
        PIPE3(  0,  4,  256, 12, 13, 14, 15)
        PIPE3(256,  8,  512, 13, 14, 15, 12)
        PIPE3(512, 12,  768, 14, 15, 12, 13)
        PIPE3(768, 16, 1024, 15, 12, 13, 14)
        "addq $16, %[a]\n\t"
        "addq $1024, %[b]\n\t"
        "decl %[groups]\n\t"
        "jnz 1b\n\t"
        PIPE3(  0,  4,  256, 12, 13, 14, 15)
        PIPE3(256,  8,  512, 13, 14, 15, 12)
        PIPE3(512, 12,  768, 14, 15, 12, 13)
        TAIL3(768, 15, 12, 13, 14)
        STORE3
        : [a] "+&r"(a), [b] "+&r"(b), [groups] "+&r"(groups)
        : [c] "r"(c)
        : CLOBBERS);
}
#endif

void challenge_gemm(const float *restrict a, const float *restrict b,
                    float *restrict c, int m, int n, int k)
{
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
    if (m == 64 && n == 64 && k == 64) {
        /* Finish both 32-column panels while the same A rows are hot.
         * Twenty three-row tiles cover rows 0–59. Two two-row tiles finish
         * rows 60–63 with the straight direct schedule.
         */
        for (int i = 0; i < 60; i += 3) {
            tile3(a + i * 64, b, c + i * 64);
            tile3(a + i * 64, b + 32, c + i * 64 + 32);
        }
        for (int i = 60; i < 64; i += 2) {
            tile2(a + i * 64, b, c + i * 64);
            tile2(a + i * 64, b + 32, c + i * 64 + 32);
        }
        return;
    }
#endif
    gemm_fallback(a, b, c, m, n, k);
}
