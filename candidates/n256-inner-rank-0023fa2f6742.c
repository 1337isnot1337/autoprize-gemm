/* Single-level canonical output: P3 closes C12 by reading the completed C22 while the rank product is still in registers. */
/* The selected inner coordinates use the mixed kernel from Davis #540 and tcb_dna #755. The others use the five-row ordinary FMA tile. Both share the two-level operand basis and the output decode. */
/*
 * Two Winograd levels with 128x128 products and fixed 5x16 AVX2/FMA
 * tiles (3x16 row tail). The 12-addition inner schedule uses A21+A22
 * and B12-B11 as input coordinates and C12-C22 as an output coordinate.
 * Encode during operand packing and decode during outer recombination.
 * Rank-specific epilogues keep the leaf free of mode branches.
 *
 * Cross-level basis from agent-large/BASIS-HANDOFF.md.
 * Rank schedule from Davis #540, https://autoprize.org/api/submission?id=540.
 * Davis credits tcb_dna #456, https://autoprize.org/api/submission?id=456,
 * and kosters #472, https://autoprize.org/api/submission?id=472.
 */
#include <stddef.h>
#include <stdint.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

static __attribute__((noinline, cold)) void gemm_fallback(
    const float * restrict A, const float * restrict B, float * restrict C,
    int M, int N, int K) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0) {
        for (size_t i = 0; i < (size_t)M * N; ++i) C[i] = 0.0f;
        return;
    }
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

#if defined(__AVX2__) && defined(__FMA__)

enum {PANEL = 128 * 16, B_STRIDE = PANEL + 16, ROWS = 5};

typedef struct { __m256 lo, hi; } row16;

/* 5 rows by sixteen columns. Use four depths per B increment and eight
 * per A stripe. Each row contributes two independent FMA chains. */
static inline void product_5(const float *a, const float *b, row16 *result) {
    a += 16;
    b += 32;
    int groups = 16;
    __m256 c0l, c0h, c1l, c1h, c2l, c2h, c3l, c3h, c4l, c4h;
    __asm__ volatile (
        "vxorps %[c0l], %[c0l], %[c0l]\n\t"
        "vxorps %[c0h], %[c0h], %[c0h]\n\t"
        "vxorps %[c1l], %[c1l], %[c1l]\n\t"
        "vxorps %[c1h], %[c1h], %[c1h]\n\t"
        "vxorps %[c2l], %[c2l], %[c2l]\n\t"
        "vxorps %[c2h], %[c2h], %[c2h]\n\t"
        "vxorps %[c3l], %[c3l], %[c3l]\n\t"
        "vxorps %[c3h], %[c3h], %[c3h]\n\t"
        "vxorps %[c4l], %[c4l], %[c4l]\n\t"
        "vxorps %[c4h], %[c4h], %[c4h]\n\t"
        ".p2align 5\n\t"
        "1:\n\t"
        "vmovaps -128(%[b]), %%ymm12\n\t"
        "vmovaps -96(%[b]), %%ymm13\n\t"
        "vbroadcastss -64(%[a]), %%ymm14\n\t"
        "vbroadcastss -32(%[a]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c0l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c0h]\n\t"
        "vbroadcastss 0(%[a]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %[c1l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %[c1h]\n\t"
        "vbroadcastss 32(%[a]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c2l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c2h]\n\t"
        "vbroadcastss 64(%[a]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %[c3l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %[c3h]\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c4l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c4h]\n\t"
        "vmovaps -64(%[b]), %%ymm12\n\t"
        "vmovaps -32(%[b]), %%ymm13\n\t"
        "vbroadcastss -60(%[a]), %%ymm14\n\t"
        "vbroadcastss -28(%[a]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c0l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c0h]\n\t"
        "vbroadcastss 4(%[a]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %[c1l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %[c1h]\n\t"
        "vbroadcastss 36(%[a]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c2l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c2h]\n\t"
        "vbroadcastss 68(%[a]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %[c3l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %[c3h]\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c4l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c4h]\n\t"
        "vmovaps 0(%[b]), %%ymm12\n\t"
        "vmovaps 32(%[b]), %%ymm13\n\t"
        "vbroadcastss -56(%[a]), %%ymm14\n\t"
        "vbroadcastss -24(%[a]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c0l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c0h]\n\t"
        "vbroadcastss 8(%[a]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %[c1l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %[c1h]\n\t"
        "vbroadcastss 40(%[a]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c2l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c2h]\n\t"
        "vbroadcastss 72(%[a]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %[c3l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %[c3h]\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c4l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c4h]\n\t"
        "vmovaps 64(%[b]), %%ymm12\n\t"
        "vmovaps 96(%[b]), %%ymm13\n\t"
        "vbroadcastss -52(%[a]), %%ymm14\n\t"
        "vbroadcastss -20(%[a]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c0l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c0h]\n\t"
        "vbroadcastss 12(%[a]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %[c1l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %[c1h]\n\t"
        "vbroadcastss 44(%[a]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c2l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c2h]\n\t"
        "vbroadcastss 76(%[a]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %[c3l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %[c3h]\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c4l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c4h]\n\t"
        "addq $256, %[b]\n\t"
        "vmovaps -128(%[b]), %%ymm12\n\t"
        "vmovaps -96(%[b]), %%ymm13\n\t"
        "vbroadcastss -48(%[a]), %%ymm14\n\t"
        "vbroadcastss -16(%[a]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c0l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c0h]\n\t"
        "vbroadcastss 16(%[a]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %[c1l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %[c1h]\n\t"
        "vbroadcastss 48(%[a]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c2l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c2h]\n\t"
        "vbroadcastss 80(%[a]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %[c3l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %[c3h]\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c4l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c4h]\n\t"
        "vmovaps -64(%[b]), %%ymm12\n\t"
        "vmovaps -32(%[b]), %%ymm13\n\t"
        "vbroadcastss -44(%[a]), %%ymm14\n\t"
        "vbroadcastss -12(%[a]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c0l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c0h]\n\t"
        "vbroadcastss 20(%[a]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %[c1l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %[c1h]\n\t"
        "vbroadcastss 52(%[a]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c2l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c2h]\n\t"
        "vbroadcastss 84(%[a]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %[c3l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %[c3h]\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c4l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c4h]\n\t"
        "vmovaps 0(%[b]), %%ymm12\n\t"
        "vmovaps 32(%[b]), %%ymm13\n\t"
        "vbroadcastss -40(%[a]), %%ymm14\n\t"
        "vbroadcastss -8(%[a]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c0l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c0h]\n\t"
        "vbroadcastss 24(%[a]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %[c1l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %[c1h]\n\t"
        "vbroadcastss 56(%[a]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c2l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c2h]\n\t"
        "vbroadcastss 88(%[a]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %[c3l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %[c3h]\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c4l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c4h]\n\t"
        "vmovaps 64(%[b]), %%ymm12\n\t"
        "vmovaps 96(%[b]), %%ymm13\n\t"
        "vbroadcastss -36(%[a]), %%ymm14\n\t"
        "vbroadcastss -4(%[a]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c0l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c0h]\n\t"
        "vbroadcastss 28(%[a]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %[c1l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %[c1h]\n\t"
        "vbroadcastss 60(%[a]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c2l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c2h]\n\t"
        "vbroadcastss 92(%[a]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %[c3l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %[c3h]\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c4l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c4h]\n\t"
        "addq $256, %[b]\n\t"
        "addq $160, %[a]\n\t"
        "decl %[groups]\n\t"
        "jnz 1b\n\t"
        : [a] "+&r"(a), [b] "+&r"(b), [groups] "+&r"(groups),
          [c0l] "=&x"(c0l), [c0h] "=&x"(c0h),
          [c1l] "=&x"(c1l), [c1h] "=&x"(c1h),
          [c2l] "=&x"(c2l), [c2h] "=&x"(c2h),
          [c3l] "=&x"(c3l), [c3h] "=&x"(c3h),
          [c4l] "=&x"(c4l), [c4h] "=&x"(c4h)
        :
        : "cc", "memory", "ymm12", "ymm13", "ymm14", "ymm15"
    );
    result[0] = (row16){c0l, c0h};
    result[1] = (row16){c1l, c1h};
    result[2] = (row16){c2l, c2h};
    result[3] = (row16){c3l, c3h};
    result[4] = (row16){c4l, c4h};
}

/* 3 rows by sixteen columns. Use four depths per B increment and eight
 * per A stripe. Each row contributes two independent FMA chains. */
static inline void product_3(const float *a, const float *b, row16 *result) {
    a += 16;
    b += 32;
    int groups = 16;
    __m256 c0l, c0h, c1l, c1h, c2l, c2h;
    __asm__ volatile (
        "vxorps %[c0l], %[c0l], %[c0l]\n\t"
        "vxorps %[c0h], %[c0h], %[c0h]\n\t"
        "vxorps %[c1l], %[c1l], %[c1l]\n\t"
        "vxorps %[c1h], %[c1h], %[c1h]\n\t"
        "vxorps %[c2l], %[c2l], %[c2l]\n\t"
        "vxorps %[c2h], %[c2h], %[c2h]\n\t"
        ".p2align 5\n\t"
        "1:\n\t"
        "vmovaps -128(%[b]), %%ymm12\n\t"
        "vmovaps -96(%[b]), %%ymm13\n\t"
        "vbroadcastss -64(%[a]), %%ymm14\n\t"
        "vbroadcastss -32(%[a]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c0l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c0h]\n\t"
        "vbroadcastss 0(%[a]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %[c1l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %[c1h]\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c2l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c2h]\n\t"
        "vmovaps -64(%[b]), %%ymm12\n\t"
        "vmovaps -32(%[b]), %%ymm13\n\t"
        "vbroadcastss -60(%[a]), %%ymm14\n\t"
        "vbroadcastss -28(%[a]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c0l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c0h]\n\t"
        "vbroadcastss 4(%[a]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %[c1l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %[c1h]\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c2l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c2h]\n\t"
        "vmovaps 0(%[b]), %%ymm12\n\t"
        "vmovaps 32(%[b]), %%ymm13\n\t"
        "vbroadcastss -56(%[a]), %%ymm14\n\t"
        "vbroadcastss -24(%[a]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c0l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c0h]\n\t"
        "vbroadcastss 8(%[a]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %[c1l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %[c1h]\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c2l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c2h]\n\t"
        "vmovaps 64(%[b]), %%ymm12\n\t"
        "vmovaps 96(%[b]), %%ymm13\n\t"
        "vbroadcastss -52(%[a]), %%ymm14\n\t"
        "vbroadcastss -20(%[a]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c0l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c0h]\n\t"
        "vbroadcastss 12(%[a]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %[c1l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %[c1h]\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c2l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c2h]\n\t"
        "addq $256, %[b]\n\t"
        "vmovaps -128(%[b]), %%ymm12\n\t"
        "vmovaps -96(%[b]), %%ymm13\n\t"
        "vbroadcastss -48(%[a]), %%ymm14\n\t"
        "vbroadcastss -16(%[a]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c0l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c0h]\n\t"
        "vbroadcastss 16(%[a]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %[c1l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %[c1h]\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c2l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c2h]\n\t"
        "vmovaps -64(%[b]), %%ymm12\n\t"
        "vmovaps -32(%[b]), %%ymm13\n\t"
        "vbroadcastss -44(%[a]), %%ymm14\n\t"
        "vbroadcastss -12(%[a]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c0l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c0h]\n\t"
        "vbroadcastss 20(%[a]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %[c1l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %[c1h]\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c2l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c2h]\n\t"
        "vmovaps 0(%[b]), %%ymm12\n\t"
        "vmovaps 32(%[b]), %%ymm13\n\t"
        "vbroadcastss -40(%[a]), %%ymm14\n\t"
        "vbroadcastss -8(%[a]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c0l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c0h]\n\t"
        "vbroadcastss 24(%[a]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %[c1l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %[c1h]\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c2l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c2h]\n\t"
        "vmovaps 64(%[b]), %%ymm12\n\t"
        "vmovaps 96(%[b]), %%ymm13\n\t"
        "vbroadcastss -36(%[a]), %%ymm14\n\t"
        "vbroadcastss -4(%[a]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c0l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c0h]\n\t"
        "vbroadcastss 28(%[a]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %[c1l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %[c1h]\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %[c2l]\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %[c2h]\n\t"
        "addq $256, %[b]\n\t"
        "addq $160, %[a]\n\t"
        "decl %[groups]\n\t"
        "jnz 1b\n\t"
        : [a] "+&r"(a), [b] "+&r"(b), [groups] "+&r"(groups),
          [c0l] "=&x"(c0l), [c0h] "=&x"(c0h),
          [c1l] "=&x"(c1l), [c1h] "=&x"(c1h),
          [c2l] "=&x"(c2l), [c2h] "=&x"(c2h)
        :
        : "cc", "memory", "ymm12", "ymm13", "ymm14", "ymm15"
    );
    result[0] = (row16){c0l, c0h};
    result[1] = (row16){c1l, c1h};
    result[2] = (row16){c2l, c2h};
}

static inline void write_rank(float *c, int ld, __m256 v) {
    (void)ld;
    _mm256_storeu_ps(c, v);
}

static inline void add_rank(float *c, int ld, __m256 v) {
    (void)ld;
    _mm256_storeu_ps(c, _mm256_loadu_ps(c) + v);
}

static inline void sub_rank(float *c, int ld, __m256 v) {
    (void)ld;
    _mm256_storeu_ps(c, _mm256_loadu_ps(c) - v);
}

static inline void rank_minus(float *c, int ld, __m256 v) {
    (void)ld;
    _mm256_storeu_ps(c, (v - _mm256_loadu_ps(c)) + _mm256_loadu_ps(c+128*ld));
}

static inline void first_rank(float *c, int ld, __m256 v) {
    float *c21 = c + 128 * ld;
    __m256 u = v + _mm256_loadu_ps(c21) + _mm256_loadu_ps(c + 128);
    _mm256_storeu_ps(c, v);
    _mm256_storeu_ps(c21, u);
    _mm256_storeu_ps(c21 + 128, u + _mm256_loadu_ps(c21 + 128));
}

#define FINISH_ROW(EPILOGUE, R) \
    EPILOGUE(c + (R) * ld, ld, prod[R].lo); \
    EPILOGUE(c + (R) * ld + 8, ld, prod[R].hi);

#define DEFINE_PANEL(name, EPILOGUE) \
static __attribute__((noinline)) void name(const float *a, const float *b, float *c, int ld) { \
    for (int i = 0; i < 125; i += ROWS) { \
        row16 prod[ROWS]; \
        product_5(a, b, prod); \
        FINISH_ROW(EPILOGUE, 0) FINISH_ROW(EPILOGUE, 1) FINISH_ROW(EPILOGUE, 2) FINISH_ROW(EPILOGUE, 3) FINISH_ROW(EPILOGUE, 4) \
        a += ROWS * 128; \
        c += ROWS * ld; \
    } \
    row16 prod[3]; product_3(a, b, prod); FINISH_ROW(EPILOGUE, 0) FINISH_ROW(EPILOGUE, 1) FINISH_ROW(EPILOGUE, 2) \
}
DEFINE_PANEL(run_panel_store, write_rank)
DEFINE_PANEL(run_panel_sub, sub_rank)
DEFINE_PANEL(add_to_output, add_rank)
DEFINE_PANEL(rank_minus_output, rank_minus)
DEFINE_PANEL(combine_first_rank, first_rank)

/*
 * Outer Winograd operands enter the inner basis directly during packing.
 * Quadrant indices use row-major order at both levels. At the inner
 * level, encode A21+A22 and B12-B11 before forming the seven operands.
 */
#define TRK128_SWAP_ROW(ro, oa, c0, c1) \
    "vbroadcastss " #ro "+" #oa "(%[a]),   %%ymm12\n\t" \
    "vbroadcastss " #ro "+" #oa "+4(%[a]), %%ymm13\n\t" \
    "vaddps %%ymm8,  %%ymm12, %%ymm14\n\t" \
    "vaddps %%ymm9,  %%ymm12, %%ymm12\n\t" \
    "vaddps %%ymm10, %%ymm13, %%ymm15\n\t" \
    "vaddps %%ymm11, %%ymm13, %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%" c0 "\n\t" \
    "vfmadd231ps %%ymm13, %%ymm12, %%" c1 "\n\t"

#define SSP128_STEP(oa) \
    "vmovaps -128(%[bp]), %%ymm8\n\t" \
    "vmovaps  -96(%[bp]), %%ymm9\n\t" \
    "vbroadcastss    -64+" #oa "(%[a]), %%ymm12\n\t" \
    "vbroadcastss  -32+" #oa "(%[a]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss 0+" #oa "(%[a]), %%ymm14\n\t" \
    "vmovaps  -64(%[bp]), %%ymm10\n\t" \
    "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss 32+" #oa "(%[a]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t" \
    "vmovaps  -32(%[bp]), %%ymm11\n\t" \
    "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t" \
    "vbroadcastss    -60+" #oa "(%[a]), %%ymm12\n\t" \
    "vbroadcastss  -28+" #oa "(%[a]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm10, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss 4+" #oa "(%[a]), %%ymm14\n\t" \
    "vmovaps   64(%[bp]), %%ymm8\n\t" \
    "vfmadd231ps %%ymm11, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss 36+" #oa "(%[a]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm10, %%ymm13, %%ymm2\n\t" \
    "vmovaps   96(%[bp]), %%ymm9\n\t" \
    "vfmadd231ps %%ymm11, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t" \
    "vmovaps    0(%[bp]), %%ymm10\n\t" \
    "vmovaps   32(%[bp]), %%ymm11\n\t" \
    TRK128_SWAP_ROW(-64, oa + 8, "ymm0", "ymm1") \
    TRK128_SWAP_ROW(-32, oa + 8, "ymm2", "ymm3") \
    TRK128_SWAP_ROW(0, oa + 8, "ymm4", "ymm5") \
    TRK128_SWAP_ROW(32, oa + 8, "ymm6", "ymm7") \
    "addq $256, %[bp]\n\t"

#define SSP128_CORE \
    "vmovaps   0(%[ne]), %%ymm8\n\t" "vmovaps  32(%[ne]), %%ymm9\n\t" \
    "vbroadcastss  0(%[xp]), %%ymm12\n\t" "vbroadcastss  4(%[xp]), %%ymm13\n\t" \
    "vsubps %%ymm12, %%ymm8, %%ymm0\n\t" "vbroadcastss  8(%[xp]), %%ymm14\n\t" \
    "vsubps %%ymm12, %%ymm9, %%ymm1\n\t" "vbroadcastss 12(%[xp]), %%ymm15\n\t" \
    "vsubps %%ymm13, %%ymm8, %%ymm2\n\t" "vsubps %%ymm13, %%ymm9, %%ymm3\n\t" \
    "vsubps %%ymm14, %%ymm8, %%ymm4\n\t" "vsubps %%ymm14, %%ymm9, %%ymm5\n\t" \
    "vsubps %%ymm15, %%ymm8, %%ymm6\n\t" "vsubps %%ymm15, %%ymm9, %%ymm7\n\t" \
    "movq $8, %[gcnt]\n\t" ".p2align 5\n\t" "1:\n\t" \
    SSP128_STEP(0) \
    SSP128_STEP(16) \
    SSP128_STEP(128) \
    SSP128_STEP(144) \
    "addq $256, %[a]\n\t" "decq %[gcnt]\n\t" "jnz 1b\n\t"

static __attribute__((noinline)) void mixed_run_panel_store(const float * restrict A128, const float * restrict Bp, float * restrict Ccol, int ldc, const float * restrict xi, const float * restrict ne) {
    long ldc_b = (long)ldc * 4;
    const float *a = A128+16, *bp = Bp + 32, *xp = xi;
    float *cp = Ccol;
    ptrdiff_t icnt = 32, gcnt = 0;
    __asm__ __volatile__ (
        ".p2align 5\n\t" "2:\n\t"
        SSP128_CORE
        "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "subq $8192, %[bp]\n\t" "addq $16, %[xp]\n\t"
        "decq %[icnt]\n\t" "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
        : [ldc] "r"(ldc_b), [ne] "r"(ne)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
    );
}
static __attribute__((noinline)) void mixed_run_panel_sub(const float * restrict A128, const float * restrict Bp, float * restrict Ccol, int ldc, const float * restrict xi, const float * restrict ne) {
    long ldc_b = (long)ldc * 4;
    const float *a = A128+16, *bp = Bp + 32, *xp = xi;
    float *cp = Ccol;
    ptrdiff_t icnt = 32, gcnt = 0;
    __asm__ __volatile__ (
        ".p2align 5\n\t" "2:\n\t"
        SSP128_CORE
        "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t" "vsubps %%ymm0, %%ymm8, %%ymm0\n\t" "vsubps %%ymm1, %%ymm9, %%ymm1\n\t"
        "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t" "vsubps %%ymm2, %%ymm8, %%ymm2\n\t" "vsubps %%ymm3, %%ymm9, %%ymm3\n\t"
        "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t" "vsubps %%ymm4, %%ymm8, %%ymm4\n\t" "vsubps %%ymm5, %%ymm9, %%ymm5\n\t"
        "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t" "vsubps %%ymm6, %%ymm8, %%ymm6\n\t" "vsubps %%ymm7, %%ymm9, %%ymm7\n\t"
        "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "subq $8192, %[bp]\n\t" "addq $16, %[xp]\n\t"
        "decq %[icnt]\n\t" "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
        : [ldc] "r"(ldc_b), [ne] "r"(ne)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
    );
}
static __attribute__((noinline)) void mixed_add_to_output(const float * restrict A128, const float * restrict Bp, float * restrict Ccol, int ldc, const float * restrict xi, const float * restrict ne) {
    long ldc_b = (long)ldc * 4;
    const float *a = A128+16, *bp = Bp + 32, *xp = xi;
    float *cp = Ccol;
    ptrdiff_t icnt = 32, gcnt = 0;
    __asm__ __volatile__ (
        ".p2align 5\n\t" "2:\n\t"
        SSP128_CORE
        "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t" "vaddps %%ymm0, %%ymm8, %%ymm0\n\t" "vaddps %%ymm1, %%ymm9, %%ymm1\n\t"
        "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t" "vaddps %%ymm2, %%ymm8, %%ymm2\n\t" "vaddps %%ymm3, %%ymm9, %%ymm3\n\t"
        "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t" "vaddps %%ymm4, %%ymm8, %%ymm4\n\t" "vaddps %%ymm5, %%ymm9, %%ymm5\n\t"
        "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t" "vaddps %%ymm6, %%ymm8, %%ymm6\n\t" "vaddps %%ymm7, %%ymm9, %%ymm7\n\t"
        "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "subq $8192, %[bp]\n\t" "addq $16, %[xp]\n\t"
        "decq %[icnt]\n\t" "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
        : [ldc] "r"(ldc_b), [ne] "r"(ne)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
    );
}
static __attribute__((noinline)) void mixed_rank_minus_output(const float * restrict A128, const float * restrict Bp, float * restrict Ccol, int ldc, const float * restrict xi, const float * restrict ne) {
    long ldc_b = (long)ldc * 4;
    const float *a = A128+16, *bp = Bp + 32, *xp = xi;
    float *cp = Ccol;
    ptrdiff_t icnt = 32, gcnt = 0;
    __asm__ __volatile__ (
        ".p2align 5\n\t" "2:\n\t"
        SSP128_CORE
        "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t" "vsubps %%ymm8, %%ymm0, %%ymm0\n\t" "vsubps %%ymm9, %%ymm1, %%ymm1\n\t"
        "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t" "vsubps %%ymm8, %%ymm2, %%ymm2\n\t" "vsubps %%ymm9, %%ymm3, %%ymm3\n\t"
        "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t" "vsubps %%ymm8, %%ymm4, %%ymm4\n\t" "vsubps %%ymm9, %%ymm5, %%ymm5\n\t"
        "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t" "vsubps %%ymm8, %%ymm6, %%ymm6\n\t" "vsubps %%ymm9, %%ymm7, %%ymm7\n\t"
        "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "subq $8192, %[bp]\n\t" "addq $16, %[xp]\n\t"
        "decq %[icnt]\n\t" "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
        : [ldc] "r"(ldc_b), [ne] "r"(ne)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
    );
}
static __attribute__((noinline)) void mixed_combine_first_rank(const float * restrict A128, const float * restrict Bp, float * restrict Ccol, int ldc, const float * restrict xi, const float * restrict ne) {
    long ldc_b = (long)ldc * 4;
    const float *a = A128+16, *bp = Bp + 32, *xp = xi;
    float *cp=Ccol,*dp=Ccol+128*ldc;
    ptrdiff_t icnt = 32, gcnt = 0;
    __asm__ __volatile__ (
        ".p2align 5\n\t" "2:\n\t"
        SSP128_CORE
        "vmovups %%ymm0, 0(%[cp])\n\t"
        "vaddps 0(%[dp]), %%ymm0, %%ymm8\n\t"
        "vaddps 512(%[cp]), %%ymm8, %%ymm8\n\t"
        "vmovups %%ymm8, 0(%[dp])\n\t"
        "vaddps 512(%[dp]), %%ymm8, %%ymm9\n\t"
        "vmovups %%ymm9, 512(%[dp])\n\t"
        "vmovups %%ymm1, 32(%[cp])\n\t"
        "vaddps 32(%[dp]), %%ymm1, %%ymm8\n\t"
        "vaddps 544(%[cp]), %%ymm8, %%ymm8\n\t"
        "vmovups %%ymm8, 32(%[dp])\n\t"
        "vaddps 544(%[dp]), %%ymm8, %%ymm9\n\t"
        "vmovups %%ymm9, 544(%[dp])\n\t"
        "addq %[ldc], %[cp]\n\t"
        "addq %[ldc], %[dp]\n\t"
        "vmovups %%ymm2, 0(%[cp])\n\t"
        "vaddps 0(%[dp]), %%ymm2, %%ymm8\n\t"
        "vaddps 512(%[cp]), %%ymm8, %%ymm8\n\t"
        "vmovups %%ymm8, 0(%[dp])\n\t"
        "vaddps 512(%[dp]), %%ymm8, %%ymm9\n\t"
        "vmovups %%ymm9, 512(%[dp])\n\t"
        "vmovups %%ymm3, 32(%[cp])\n\t"
        "vaddps 32(%[dp]), %%ymm3, %%ymm8\n\t"
        "vaddps 544(%[cp]), %%ymm8, %%ymm8\n\t"
        "vmovups %%ymm8, 32(%[dp])\n\t"
        "vaddps 544(%[dp]), %%ymm8, %%ymm9\n\t"
        "vmovups %%ymm9, 544(%[dp])\n\t"
        "addq %[ldc], %[cp]\n\t"
        "addq %[ldc], %[dp]\n\t"
        "vmovups %%ymm4, 0(%[cp])\n\t"
        "vaddps 0(%[dp]), %%ymm4, %%ymm8\n\t"
        "vaddps 512(%[cp]), %%ymm8, %%ymm8\n\t"
        "vmovups %%ymm8, 0(%[dp])\n\t"
        "vaddps 512(%[dp]), %%ymm8, %%ymm9\n\t"
        "vmovups %%ymm9, 512(%[dp])\n\t"
        "vmovups %%ymm5, 32(%[cp])\n\t"
        "vaddps 32(%[dp]), %%ymm5, %%ymm8\n\t"
        "vaddps 544(%[cp]), %%ymm8, %%ymm8\n\t"
        "vmovups %%ymm8, 32(%[dp])\n\t"
        "vaddps 544(%[dp]), %%ymm8, %%ymm9\n\t"
        "vmovups %%ymm9, 544(%[dp])\n\t"
        "addq %[ldc], %[cp]\n\t"
        "addq %[ldc], %[dp]\n\t"
        "vmovups %%ymm6, 0(%[cp])\n\t"
        "vaddps 0(%[dp]), %%ymm6, %%ymm8\n\t"
        "vaddps 512(%[cp]), %%ymm8, %%ymm8\n\t"
        "vmovups %%ymm8, 0(%[dp])\n\t"
        "vaddps 512(%[dp]), %%ymm8, %%ymm9\n\t"
        "vmovups %%ymm9, 512(%[dp])\n\t"
        "vmovups %%ymm7, 32(%[cp])\n\t"
        "vaddps 32(%[dp]), %%ymm7, %%ymm8\n\t"
        "vaddps 544(%[cp]), %%ymm8, %%ymm8\n\t"
        "vmovups %%ymm8, 32(%[dp])\n\t"
        "vaddps 544(%[dp]), %%ymm8, %%ymm9\n\t"
        "vmovups %%ymm9, 544(%[dp])\n\t"
        "addq %[ldc], %[cp]\n\t"
        "addq %[ldc], %[dp]\n\t"
        "subq $8192, %[bp]\n\t" "addq $16, %[xp]\n\t"
        "decq %[icnt]\n\t" "jnz 2b\n\t"
        : [dp] "+&r"(dp), [a] "+&r"(a), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
        : [ldc] "r"(ldc_b), [ne] "r"(ne)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
    );
}
static void row_correction(const float *a,float *xi){
    for(int i=0;i<128;i+=4){__m256 acc=_mm256_setzero_ps();
        for(int k=0;k<128;k+=8){const float *p=a+i*128+k*4;
            __m256 u=_mm256_shuffle_ps(_mm256_load_ps(p),_mm256_load_ps(p+8),0xee),v=_mm256_shuffle_ps(_mm256_load_ps(p+16),_mm256_load_ps(p+24),0xee);
            acc=_mm256_fmadd_ps(_mm256_shuffle_ps(u,v,0x88),_mm256_shuffle_ps(u,v,0xdd),acc);}
        _mm_store_ps(xi+i,_mm_add_ps(_mm256_castps256_ps128(acc),_mm256_extractf128_ps(acc,1)));}
}
static void column_correction(const float *b,float *eta){__m256 l=_mm256_setzero_ps(),h=l;for(int k=2;k<128;k+=4){l=_mm256_fnmadd_ps(_mm256_load_ps(b+16*k),_mm256_load_ps(b+16*k+16),l);h=_mm256_fnmadd_ps(_mm256_load_ps(b+16*k+8),_mm256_load_ps(b+16*k+24),h);} _mm256_store_ps(eta,l);_mm256_store_ps(eta+8,h);}

enum {P7, P6, P5, P1, P3, P4, P2, PRODUCTS};
enum {LEFT_STRIDE = (128 + ROWS) * 128 + 16, PANELS_PER_GROUP = 4};
static _Thread_local _Alignas(64) struct {
    float xi[PRODUCTS][128],eta[PRODUCTS][PANELS_PER_GROUP][16];
    float left[PRODUCTS][LEFT_STRIDE];
    float right[PRODUCTS][PANELS_PER_GROUP][B_STRIDE];


} work;

typedef enum {Q11, Q12, Q21, Q22, A7, A5, A6, A3, B7, B5, B6, B4} operand;

static inline __m256 outer_value(const float *v,operand form){(void)form;return _mm256_loadu_ps(v);}

/* Form each left operand in the stripe read by the fixed-size leaf. */
#define DEFINE_LEFT(name, form) \
static __attribute__((noinline)) void name(const float *a) { \
    for (int i = 0; i < 128; i += ROWS) { \
        int rows = 128 - i < ROWS ? 128 - i : ROWS; \
        for (int k = 0; k < 128; k += 8) { \
            for (int r = 0; r < rows; ++r) { \
                const float *v = a + (i+r)*256+k; \
                int p = i*128 + k*ROWS + r*8; \
                __m256 a11 = outer_value(v, form); \
                __m256 a12 = outer_value(v + 128, form); \
                __m256 a21 = outer_value(v + 128*256, form); \
                __m256 a22 = outer_value(v + 128*256+128, form); \
                __m256 s = a21 + a22, u = s - a11; \
                _mm256_store_ps(work.left[P7] + p, u); \
                _mm256_store_ps(work.left[P6] + p, a22 - u); \
                _mm256_store_ps(work.left[P5] + p, s); \
                _mm256_store_ps(work.left[P1] + ((i+r)/4)*512+k*4+((i+r)%4)*8, a11); \
                _mm256_store_ps(work.left[P3] + p, a12 - u); \
                _mm256_store_ps(work.left[P4] + p, a22); \
                _mm256_store_ps(work.left[P2] + p, a12); \
            } \
        } \
    } \
    row_correction(work.left[P1],work.xi[P1]); \
}

/* Split the right operands into consecutive 16-column panels. */
#define DEFINE_RIGHT(name, form) \
static __attribute__((noinline)) void name(const float *b, int col, int panel) { \
    for (int k = 0; k < 128; ++k) { \
        for (int j = 0; j < 16; j += 8) { \
            const float *v = b + k*256+col+j; \
            int p = k*16+j; \
            __m256 b11 = outer_value(v, form); \
            __m256 b12 = outer_value(v + 128, form); \
            __m256 b21 = outer_value(v + 128*256, form); \
            __m256 b22 = outer_value(v + 128*256+128, form); \
            __m256 t = b12 - b11, u = b22 - t; \
            _mm256_store_ps(work.right[P7][panel] + p, u); \
            _mm256_store_ps(work.right[P6][panel] + p, u - b11); \
            _mm256_store_ps(work.right[P5][panel] + p, t); \
            _mm256_store_ps(work.right[P1][panel] + p, b11); \
            _mm256_store_ps(work.right[P3][panel] + p, b22); \
            _mm256_store_ps(work.right[P4][panel] + p, u - b21); \
            _mm256_store_ps(work.right[P2][panel] + p, b21); \
        } \
    } \
    column_correction(work.right[P1][panel],work.eta[P1][panel]); \
}

DEFINE_LEFT(pack_a7, A7)
DEFINE_LEFT(pack_a5, A5)
DEFINE_LEFT(pack_a6, A6)
DEFINE_LEFT(pack_a3, A3)
DEFINE_LEFT(pack_a1, Q11)
DEFINE_LEFT(pack_a4, Q22)
DEFINE_LEFT(pack_a2, Q12)
DEFINE_RIGHT(pack_b7, B7)
DEFINE_RIGHT(pack_b5, B5)
DEFINE_RIGHT(pack_b6, B6)
DEFINE_RIGHT(pack_b3, Q22)
DEFINE_RIGHT(pack_b1, Q11)
DEFINE_RIGHT(pack_b4, B4)
DEFINE_RIGHT(pack_b2, Q21)

#define RUN_RANK(leaf, rank, output) \
    for (int p = 0; p < PANELS_PER_GROUP; ++p) \
        leaf(work.left[rank], work.right[rank][p], output + (j+p)*16, ldc);

#define RUN_MIXED(leaf,rank,output) \
    for (int p=0;p<PANELS_PER_GROUP;++p) \
        leaf(work.left[rank],work.right[rank][p],output+(j+p)*16,ldc,work.xi[rank],work.eta[rank][p]);

static __attribute__((noinline)) void inner(const float *restrict b, float *restrict c,
        int ldc, void (*pack_right)(const float *, int, int)) {
    float *c11 = c, *c12 = c+128, *c21 = c+128*ldc, *c22 = c21+128;
    for (int j = 0; j < 8; j += PANELS_PER_GROUP) {
        for (int p = 0; p < PANELS_PER_GROUP; ++p)
            pack_right(b, (j+p)*16, p);
        RUN_RANK(run_panel_store, P7, c21)
        RUN_RANK(run_panel_store, P6, c12)
        RUN_RANK(run_panel_store, P5, c22)
        RUN_MIXED(mixed_combine_first_rank, P1, c11)
        RUN_RANK(rank_minus_output, P3, c12)
        RUN_RANK(run_panel_sub, P4, c21)
        RUN_RANK(add_to_output, P2, c11)
    }
}

static void strassen_512(const float *a,const float *b,float *c){
    pack_a1(a);inner(b,c,256,pack_b1);

}
#endif
#if defined(__AVX2__) && defined(__FMA__)
enum { DIM=256, COUNT=DIM*DIM };
static _Thread_local _Alignas(64) float balanced_a[COUNT],balanced_b[COUNT];

static inline unsigned max_bits(const float *p){
    __m256i z=_mm256_setzero_si256(),x=z,y=z,w=z,abs=_mm256_set1_epi32(0x7fffffff);
    for(int i=0;i<COUNT;i+=32){
        z=_mm256_max_epu32(z,_mm256_and_si256(abs,_mm256_loadu_si256((const __m256i *)(p+i))));
        x=_mm256_max_epu32(x,_mm256_and_si256(abs,_mm256_loadu_si256((const __m256i *)(p+i+8))));
        y=_mm256_max_epu32(y,_mm256_and_si256(abs,_mm256_loadu_si256((const __m256i *)(p+i+16))));
        w=_mm256_max_epu32(w,_mm256_and_si256(abs,_mm256_loadu_si256((const __m256i *)(p+i+24))));
    }
    z=_mm256_max_epu32(_mm256_max_epu32(z,x),_mm256_max_epu32(y,w));
    __m128i v=_mm_max_epu32(_mm256_castsi256_si128(z),_mm256_extracti128_si256(z,1));
    v=_mm_max_epu32(v,_mm_shuffle_epi32(v,0x4e));return (unsigned)_mm_cvtsi128_si32(_mm_max_epu32(v,_mm_shuffle_epi32(v,0xb1)));
}
static inline float as_float(unsigned u){float f;__builtin_memcpy(&f,&u,4);return f;}
static inline float pow2_normal(int e){return as_float((unsigned)(e+127)<<23);}
static __attribute__((noinline)) void scaled_copy(const float *x,float *y,int exponent){
    const int e=exponent>127?127:(exponent < -126?-126:exponent);
    const int rem=exponent-e, f=rem>127?127:(rem < -126?-126:rem);
    __m256 h=_mm256_set1_ps(pow2_normal(e));
    if(!rem){for(int i=0;i<COUNT;i+=8)_mm256_storeu_ps(y+i,_mm256_mul_ps(h,_mm256_loadu_ps(x+i)));return;}
    __m256 l=_mm256_set1_ps(pow2_normal(f)),last=_mm256_set1_ps(pow2_normal(rem-f));
    for(int i=0;i<COUNT;i+=8){__m256 v=_mm256_loadu_ps(x+i);__asm__("vmulps %1,%0,%0" : "+x"(v) : "x"(h));__asm__("vmulps %1,%0,%0" : "+x"(v) : "x"(l));_mm256_storeu_ps(y+i,_mm256_mul_ps(v,last));}
}
static inline int norm_exceeds(const float *c,float threshold){
    __m256 mask=_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff)),t=_mm256_set1_ps(threshold);
    for(int i=0;i<COUNT;i+=32){
        __m256 a=_mm256_max_ps(_mm256_and_ps(mask,_mm256_loadu_ps(c+i)),_mm256_and_ps(mask,_mm256_loadu_ps(c+i+8)));
        __m256 b=_mm256_max_ps(_mm256_and_ps(mask,_mm256_loadu_ps(c+i+16)),_mm256_and_ps(mask,_mm256_loadu_ps(c+i+24)));
        if(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_max_ps(a,b),t,_CMP_GT_OQ)))return 1;
    }
    return 0;
}
/* FP32 product residual by FMA and error-free TwoSum. Explicit instructions
   preserve the residual when the caller builds the entire file with fast-math. */
static inline __attribute__((always_inline)) void accurate_step(__m256 a,__m256 b,__m256 *hi,__m256 *lo){
    __m256 p,e,t,b1,err,d,s=*hi,l=*lo;
    __asm__ ("vmulps %[a],%[b],%[p]\n\t" "vmovaps %[p],%[e]\n\t" "vfmsub231ps %[a],%[b],%[e]\n\t"
             "vaddps %[p],%[s],%[t]\n\t" "vsubps %[s],%[t],%[b1]\n\t" "vsubps %[b1],%[t],%[err]\n\t"
             "vsubps %[err],%[s],%[err]\n\t" "vsubps %[b1],%[p],%[d]\n\t" "vaddps %[d],%[err],%[err]\n\t"
             "vaddps %[e],%[err],%[err]\n\t" "vaddps %[err],%[l],%[l]"
             : [p] "=&x"(p),[e] "=&x"(e),[t] "=&x"(t),[b1] "=&x"(b1),[err] "=&x"(err),[d] "=&x"(d),[l] "+&x"(l)
             : [s] "x"(s),[a] "x"(a),[b] "x"(b));
    *hi=t;*lo=l;
}
static __attribute__((noinline)) void accurate_product(const float *a,const float *b,float *c,const int *ids,int nk){
    _Alignas(64) float panel[DIM*16];
    for(int j=0;j<DIM;j+=16){
        for(int k=0;k<nk;++k){_mm256_store_ps(panel+k*16,_mm256_loadu_ps(b+ids[k]*DIM+j));_mm256_store_ps(panel+k*16+8,_mm256_loadu_ps(b+ids[k]*DIM+j+8));}
        for(int i=0;i<DIM;++i){__m256 h0=_mm256_setzero_ps(),l0=h0,h1=h0,l1=h0;
            for(int k=0;k<nk;++k){__m256 x=_mm256_set1_ps(a[i*DIM+ids[k]]);accurate_step(x,_mm256_load_ps(panel+k*16),&h0,&l0);accurate_step(x,_mm256_load_ps(panel+k*16+8),&h1,&l1);}
            _mm256_storeu_ps(c+i*DIM+j,_mm256_add_ps(h0,l0));_mm256_storeu_ps(c+i*DIM+j+8,_mm256_add_ps(h1,l1));
        }
    }
}

/* Repeated TwoSum preserves four successively smaller FP32 components for
   cancellation that would be amplified by a large final exponent restore. */
static inline __attribute__((always_inline)) __m256 two_add(__m256 *acc,__m256 p){
    __m256 t,h,b,e,s=*acc;
    __asm__("vaddps %[p],%[s],%[t]\n\t" "vsubps %[s],%[t],%[b]\n\t" "vsubps %[b],%[t],%[h]\n\t"
            "vsubps %[h],%[s],%[h]\n\t" "vsubps %[b],%[p],%[e]\n\t" "vaddps %[h],%[e],%[e]"
            : [t] "=&x"(t),[h] "=&x"(h),[b] "=&x"(b),[e] "=&x"(e) : [s] "x"(s),[p] "x"(p));*acc=t;return e;
}
static inline __attribute__((always_inline)) void insert_term(__m256 *a,__m256 *b,__m256 *c,__m256 *d,__m256 term){
    term=two_add(a,term);term=two_add(b,term);term=two_add(c,term);*d=_mm256_add_ps(*d,term);
}
static __attribute__((noinline)) void extended_product(const float *a,const float *b,float *c,const int *ids,int nk){
    _Alignas(64) float panel[DIM*8];
    for(int j=0;j<DIM;j+=8){
        for(int k=0;k<nk;++k)_mm256_store_ps(panel+8*k,_mm256_loadu_ps(b+ids[k]*DIM+j));
        for(int i=0;i<DIM;++i){__m256 s0=_mm256_setzero_ps(),s1=s0,s2=s0,s3=s0;
            for(int k=0;k<nk;++k){__m256 x=_mm256_set1_ps(a[i*DIM+ids[k]]),y=_mm256_load_ps(panel+k*8),p,e;
                __asm__("vmulps %[x],%[y],%[p]\n\t" "vmovaps %[p],%[e]\n\t" "vfmsub231ps %[x],%[y],%[e]"
                        : [p] "=&x"(p),[e] "=&x"(e):[x] "x"(x),[y] "x"(y));
                insert_term(&s0,&s1,&s2,&s3,p);insert_term(&s0,&s1,&s2,&s3,e);
            }
            /* Renormalize from the leading component. Merely adding the tail
               first would lose it when the leading two components cancel. */
            __m256 carry=two_add(&s0,s1);carry=two_add(&s2,carry);s3=_mm256_add_ps(s3,carry);
            carry=two_add(&s0,s2);s3=_mm256_add_ps(s3,carry);
            _mm256_storeu_ps(c+i*DIM+j,_mm256_add_ps(s0,s3));
        }
    }
}
static inline int value_exponent(unsigned u){return u<0x800000u?(31-__builtin_clz(u)-149):((int)(u>>23)-127);}
static inline __m256 mul_stage(__m256 x,__m256 y){__asm__("vmulps %1,%0,%0":"+x"(x):"x"(y));return x;}
/* Determine the true range of matching contraction coordinates before a
   global downscale can discard their products. A zero column or row contributes
   exactly zero; the compensated summation skips it in both operands. */
static __attribute__((noinline)) void recover_original(const float *a,const float *b,float *c){
    _Alignas(64) unsigned am[DIM]={0},bm[DIM];int indices[DIM],ne=0,top=-10000;
    __m256i mask=_mm256_set1_epi32(0x7fffffff);
    for(int row=0;row<DIM;++row){__m256i maxi=_mm256_setzero_si256();
        for(int j=0;j<DIM;j+=8){
            __m256i va=_mm256_and_si256(mask,_mm256_loadu_si256((const __m256i*)(a+row*DIM+j)));
            __m256i vb=_mm256_and_si256(mask,_mm256_loadu_si256((const __m256i*)(b+row*DIM+j)));
            _mm256_store_si256((__m256i*)(am+j),_mm256_max_epu32(va,_mm256_load_si256((const __m256i*)(am+j))));maxi=_mm256_max_epu32(maxi,vb);
        }
        __m128i m=_mm_max_epu32(_mm256_castsi256_si128(maxi),_mm256_extracti128_si256(maxi,1));m=_mm_max_epu32(m,_mm_shuffle_epi32(m,0x4e));m=_mm_max_epu32(m,_mm_shuffle_epi32(m,0xb1));bm[row]=(unsigned)_mm_cvtsi128_si32(m);
    }
    for(int k=0;k<DIM;++k)if(am[k]&&bm[k]){indices[ne++]=k;int e=value_exponent(am[k])+value_exponent(bm[k])+2;top=e>top?e:top;}
    if(!ne){__builtin_memset(c,0,(size_t)COUNT*sizeof(*c));return;}
    int shift=(top>85 || top < -85)?top:0;
    if(shift){
        _Alignas(64) float alpha[3][DIM],beta[3][DIM];
        for(int k=0;k<DIM;++k){
            if(!am[k]||!bm[k]){for(int z=0;z<3;++z)alpha[z][k]=beta[z][k]=0;continue;}
            int x=(value_exponent(bm[k])-value_exponent(am[k])-shift)/2,y=-shift-x;
            for(int z=0;z<3;++z){int u=x>127?127:x< -126?-126:x,v=y>127?127:y< -126?-126:y;alpha[z][k]=pow2_normal(u);beta[z][k]=pow2_normal(v);x-=u;y-=v;}
        }
        for(int k=0;k<DIM;++k){__m256 y0=_mm256_set1_ps(beta[0][k]),y1=_mm256_set1_ps(beta[1][k]),y2=_mm256_set1_ps(beta[2][k]);
            for(int j=0;j<DIM;j+=8){__m256 x=_mm256_loadu_ps(a+k*DIM+j),y=_mm256_loadu_ps(b+k*DIM+j);
                x=mul_stage(x,_mm256_load_ps(alpha[0]+j));x=mul_stage(x,_mm256_load_ps(alpha[1]+j));x=mul_stage(x,_mm256_load_ps(alpha[2]+j));
                y=mul_stage(y,y0);y=mul_stage(y,y1);y=mul_stage(y,y2);
                _mm256_store_ps(balanced_a+k*DIM+j,x);_mm256_store_ps(balanced_b+k*DIM+j,y);
            }
        }
        a=balanced_a;b=balanced_b;
    }
    accurate_product(a,b,c,indices,ne);
    if(shift>45 && !norm_exceeds(c,0x1p-14f))extended_product(a,b,c,indices,ne);
    if(shift)scaled_copy(c,c,shift);
}
static void guarded_product(const float *a,const float *b,float *c){
    const float *source_a=a,*source_b=b;
    unsigned u=max_bits(a),v=max_bits(b);
    if(u>=0x7f800000u || v>=0x7f800000u){gemm_fallback(a,b,c,DIM,DIM,DIM);return;}
    if(u==0 || v==0){__builtin_memset(c,0,(size_t)COUNT*sizeof(*c));return;}
    int ea=u<0x800000u?(31-__builtin_clz(u)-149):((int)(u>>23)-127);
    int eb=v<0x800000u?(31-__builtin_clz(v)-149):((int)(v>>23)-127),sa=0,sb=0;
    /* Keeping normalized operands near unity also prevents overflow in the
       quadratic row/column correction terms when both inputs are large. */
    unsigned before=_mm_getcsr();int gradual=(ea < -80 || eb < -80 || ea > 80 || eb > 80);
    if(gradual)_mm_setcsr(before & ~0x8040u);
    if(ea < -40 || eb < -40 || ea > 40 || eb > 40){sa=-ea;sb=-eb;}
    else if(ea-eb>1 || eb-ea>1){sa=(eb-ea)/2;sb=-sa;}
    if(sa){scaled_copy(a,balanced_a,sa);a=balanced_a;}
    if(sb){scaled_copy(b,balanced_b,sb);b=balanced_b;}
    float am=pow2_normal(ea+sa+1),bm=pow2_normal(eb+sb+1);
    strassen_512(a,b,c);
    /* n*max|A|*max|B| is an upper bound on every absolute dot sum. A small
       output on this scale indicates cancellation or little overlapping support.
       This is a conditioning screen, not a universal forward-error bound. */
    if(!norm_exceeds(c,(am*bm)*(DIM*(1.0f/64.0f))))recover_original(source_a,source_b,c);
    else if(sa+sb)scaled_copy(c,c,-sa-sb);
    if(gradual)_mm_setcsr((_mm_getcsr()&0x3fu)|(before&~0x3fu));
}
#endif

__attribute__((aligned(64)))
void challenge_gemm(const float * restrict A, const float * restrict B, float * restrict C,
                    int M, int N, int K) {
#if defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 256) | (N ^ 256) | (K ^ 256)) == 0, 1)) {
        guarded_product(A,B,C);
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}
