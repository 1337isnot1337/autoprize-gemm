/*
 * 16x16 FP32 GEMM. Centered 4x16 SIMD tiles and rolling lookahead from
 * mustafa najm #504, with cross-tile A lookahead from froid #758.
 * runner2 #600 supplies the fixed-B-base and early-store comparison.
 * Related resident-B schedules are Davis/rpinho #685 and tcb_dna #762.
 * Two eight-depth blocks share eight accumulators. One B row stays
 * resident across all four tiles. Two A broadcasts cross the tile boundary.
 */
#include <stddef.h>

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
#define Y(n) "%%ymm" #n
#define A(off, r) "vbroadcastss " #off "(%[a]), " Y(r) "\n\t"
#define NEXT_A(off, r) "vbroadcastss " #off "(%[next]), " Y(r) "\n\t"
#define B(base, off, l, h)                       \
    "vmovups " #off "(%[" #base "]), " Y(l) "\n\t" \
    "vmovups " #off "+32(%[" #base "]), " Y(h) "\n\t"
#define C(off, l, h)                             \
    "vmovups " Y(l) ", " #off "(%[c])\n\t"      \
    "vmovups " Y(h) ", " #off "+32(%[c])\n\t"
#define PRODUCT(op, bl, bh, ar, cl, ch)          \
    op " " Y(bl) ", " Y(ar) ", " Y(cl) "\n\t"  \
    op " " Y(bh) ", " Y(ar) ", " Y(ch) "\n\t"
#define SEED(ar, cl, ch) PRODUCT("vmulps", 12, 13, ar, cl, ch)
#define FMA(bl, bh, ar, cl, ch) PRODUCT("vfmadd231ps", bl, bh, ar, cl, ch)

#define STEP(k, bl, bh, nl, nh, base, off) \
    FMA(bl, bh, 14, 6, 7)                 \
    A((k)*4, 14)                         \
    B(base, off, nl, nh)                  \
    FMA(bl, bh, 15, 0, 1)                 \
    A(-64+(k)*4, 15)                     \
    FMA(bl, bh, 14, 4, 5)                 \
    A(64+(k+1)*4, 14)                    \
    FMA(bl, bh, 15, 2, 3)                 \
    A(-128+(k+1)*4, 15)

#define SEAM_ADDRESS                     \
    "leaq 256(%[a]), %[next]\n\t"       \
    "decq %[count]\n\t"                 \
    "cmovzq %[a], %[next]\n\t"

#define FINISH_15                        \
    FMA(8, 9, 14, 6, 7)                  \
    A(60, 14)                            \
    FMA(8, 9, 15, 0, 1)                  \
    A(-4, 15)                            \
    C(64, 6, 7)                          \
    NEXT_A(64, 10)                       \
    FMA(8, 9, 14, 4, 5)                  \
    C(-128, 0, 1)                        \
    NEXT_A(-128, 11)                     \
    FMA(8, 9, 15, 2, 3)                  \
    C(0, 4, 5)                           \
    C(-64, 2, 3)
#endif

static __attribute__((noinline, cold)) void
gemm_fallback(const float *restrict a, const float *restrict b,
              float *restrict c, int m, int n, int depth)
{
    if (m <= 0 || n <= 0)
        return;
    for (int i = 0; i < m; ++i) {
        float *row = c + (size_t)i * n;
        for (int j = 0; j < n; ++j)
            row[j] = 0.0f;
        for (int k = 0; k < depth; ++k) {
            const float coeff = a[(size_t)i * depth + k];
            const float *brow = b + (size_t)k * n;
            for (int j = 0; j < n; ++j)
                row[j] += coeff * brow[j];
        }
    }
}

__attribute__((aligned(64)))
void challenge_gemm(const float *restrict a, const float *restrict b,
                    float *restrict c, int m, int n, int depth)
{
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((m ^ 16) | (n ^ 16) | (depth ^ 16)) == 0, 1)) {
        const float *ap = a + 32;
        const float *b0 = b + 32, *b4 = b + 96;
        const float *b8 = b + 160, *b12 = b + 224;
        const float *next;
        float *cp = c + 32;
        ptrdiff_t count = 4;

        __asm__ volatile (
            B(b0, -128, 12, 13)
            A(64, 10)
            A(-128, 11)
            ".p2align 5\n\t"
            "1:\n\t"

            /* Depths 0..7. B[0] lives in ymm12:13 throughout.
             * ymm10:11 enter with k=0 broadcasts for local rows 3 and 0. */
            SEED(10, 6, 7)
            A(0, 14)
            B(b0, -64, 8, 9)
            SEED(11, 0, 1)
            A(-64, 15)
            SEED(14, 4, 5)
            A(68, 14)
            SEED(15, 2, 3)
            A(-124, 15)
            STEP(1, 8, 9, 10, 11, b0, 0)
            STEP(2, 10, 11, 8, 9, b0, 64)
            STEP(3, 8, 9, 10, 11, b4, -128)
            STEP(4, 10, 11, 8, 9, b4, -64)
            STEP(5, 8, 9, 10, 11, b4, 0)
            STEP(6, 10, 11, 8, 9, b4, 64)
            STEP(7, 8, 9, 10, 11, b8, -128)

            /* Depths 8..15. Keep the same accumulators and B pipeline. */
            SEAM_ADDRESS
            STEP(8, 10, 11, 8, 9, b8, -64)
            STEP(9, 8, 9, 10, 11, b8, 0)
            STEP(10, 10, 11, 8, 9, b8, 64)
            STEP(11, 8, 9, 10, 11, b12, -128)
            STEP(12, 10, 11, 8, 9, b12, -64)
            STEP(13, 8, 9, 10, 11, b12, 0)
            STEP(14, 10, 11, 8, 9, b12, 64)

            /* On the last tile, next equals a, so these broadcasts stay in bounds. */
            FINISH_15
            "movq %[next], %[a]\n\t"
            "leaq 256(%[c]), %[c]\n\t"
            "jnz 1b\n\t"
            : [a] "+&r"(ap), [c] "+&r"(cp), [count] "+&r"(count), [next] "=&r"(next)
            : [b0] "r"(b0), [b4] "r"(b4), [b8] "r"(b8), [b12] "r"(b12)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7",
              "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15",
              "cc", "memory"
        );
        return;
    }
#endif
    gemm_fallback(a, b, c, m, n, depth);
}
