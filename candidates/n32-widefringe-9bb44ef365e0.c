/*
 * AutoPrize FP32 GEMM, size 32.
 * froid #759: direct row-major B, two depth cursors with signed disp8 loads,
 * eight-depth blocks, and B seeds carried across four-row tiles.
 * rpinho #125: two alternating B banks for a 4x16 tile.
 * kosters #470: reload each A register after its last use and overlap stores.
 * 1337isnot1337 #581 (after rpinho #449): full-width bottom row pairs.
 *
 * This hybrid shares the half-panel exit, then uses full-width row pairs
 * for the bottom four rows. All depths are accumulated in ascending order.
 */
#include <stddef.h>

static __attribute__((cold, noinline)) void
gemm_other(const float *restrict A, const float *restrict B,
           float *restrict C, int M, int N, int K)
{
    if (M <= 0 || N <= 0)
        return;
    for (int i = 0; i < M; ++i) {
        float *row = C + (size_t)i * N;
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k)
                sum += A[(size_t)i * K + k] * B[(size_t)k * N + j];
            row[j] = sum;
        }
    }
}

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)

#define Y_(n) "%%ymm" #n
#define Y(n) Y_(n)
#define S_(n) #n
#define S(n) S_(n)
#define I(s) s "\n\t"

#define ALOAD(d, a, y) I("vbroadcastss " S(d) "(%[" #a "]), " Y(y))
#define BLOAD(d, b, y) I("vmovups " S(d) "(%[" #b "]), " Y(y))
#define STORE(y, d, c) I("vmovups " Y(y) ", " S(d) "(%[" #c "])")
#define OP(op, b, a, c) I(op " " Y(b) ", " Y(a) ", " Y(c))
#define MUL(b, a, c) OP("vmulps", b, a, c)
#define FMA(b, a, c) OP("vfmadd231ps", b, a, c)
#define ADD(d, p) I("addq $" S(d) ", %[" #p "]")
#define LEA(d, p, q) I("leaq " S(d) "(%[" #p "]), %[" #q "]")

/*
 * B points to the next depth consumed by the next step. The two bank
 * registers differ from the current pair. A is reloaded in place.
 */
#define HALF_STEP(op, a, lo, hi, nlo, nhi, p, d) \
    op(lo, 12, 0) op(hi, 12, 1) ALOAD(a-128, a1, 12) \
    BLOAD(d, p, nlo) \
    op(lo, 13, 2) op(hi, 13, 3) ALOAD(a, a1, 13) \
    BLOAD(d+32, p, nhi) \
    op(lo, 14, 4) op(hi, 14, 5) ALOAD(a-128, a3, 14) \
    op(lo, 15, 6) op(hi, 15, 7) ALOAD(a, a3, 15)

#define B_CURSORS LEA(256, seed, b0) LEA(512, seed, b1)
#define B_ADVANCE ADD(512, b0) ADD(512, b1)
#define HALF_SEED(d, lo, hi) BLOAD(d, seed, lo) BLOAD(d+32, seed, hi)
#define HALF_FIRST \
    MUL(8, 12, 0) MUL(9, 12, 1) ALOAD(-124, a1, 12) \
    MUL(8, 13, 2) MUL(9, 13, 3) ALOAD(4, a1, 13) \
    MUL(8, 14, 4) MUL(9, 14, 5) ALOAD(-124, a3, 14) \
    MUL(8, 15, 6) MUL(9, 15, 7) ALOAD(4, a3, 15)
#define HALF_DEPTHS_1_4 \
    HALF_STEP(FMA, 8, 10, 11, 8, 9, b0, -128) \
    HALF_STEP(FMA, 12, 8, 9, 10, 11, b0, 0) \
    HALF_STEP(FMA, 16, 10, 11, 8, 9, b1, -128) \
    HALF_STEP(FMA, 20, 8, 9, 10, 11, b1, 0) \
    B_ADVANCE

/*
 * In a full-width tile, a B vector can be reloaded as soon as both
 * rows consume it. This uses four B registers for all 32 columns.
 */
#define FULL_LANE(op, r, c0, c1, d, p) \
    op(r, 12, c0) op(r, 13, c1) BLOAD(d, p, r)

/*
 * Keep the row-0 broadcast until column vectors 2 and 3 have consumed it.
 * The last vector uses that value before loading the successor broadcast.
 */
#define FULL_STEP(op, a, p, d) \
    FULL_LANE(op, 8, 0, 4, d, p) \
    FULL_LANE(op, 9, 1, 5, d+32, p) \
    FULL_LANE(op, 10, 2, 6, d+64, p) \
    op(11, 12, 3) ALOAD(a-128, a1, 12) \
    op(11, 13, 7) BLOAD(d+96, p, 11) ALOAD(a, a1, 13)

#define FULL_DEPTHS_1_4 \
    FULL_STEP(FMA, 8, b0, -128) \
    FULL_STEP(FMA, 12, b0, 0) \
    FULL_STEP(FMA, 16, b1, -128) \
    FULL_STEP(FMA, 20, b1, 0) \
    B_ADVANCE

static inline __attribute__((always_inline)) void
gemm32(const float *A, const float *B, float *C)
{
    const float *a1 = A + 32, *a3 = A + 96;
    const float *seed = B + 32, *other = B + 48;
    const float *b0, *b1;
    float *c1 = C + 32, *c3 = C + 96;
    unsigned panels = 2, rows = 7, chunks;

    __asm__ volatile (
        HALF_SEED(-128, 8, 9) HALF_SEED(0, 10, 11)
        I(".p2align 5")
        I("2:")
        B_CURSORS
        ALOAD(-128, a1, 12) ALOAD(0, a1, 13)
        ALOAD(-128, a3, 14) ALOAD(0, a3, 15)
        HALF_FIRST
        I("movl $3, %[chunks]")
        I(".p2align 5")
        I("1:")
        HALF_DEPTHS_1_4
        HALF_STEP(FMA, 24, 10, 11, 8, 9, b0, -128)
        HALF_STEP(FMA, 28, 8, 9, 10, 11, b0, 0)
        HALF_STEP(FMA, 32, 10, 11, 8, 9, b1, -128)
        HALF_STEP(FMA, 36, 8, 9, 10, 11, b1, 0)
        B_ADVANCE
        ADD(32, a1) ADD(32, a3)
        I("decl %[chunks]") I("jnz 1b")

        /* Depths 25..30, then the common 4x16 retirement and B seed. */
        HALF_DEPTHS_1_4
        HALF_STEP(FMA, 24, 10, 11, 8, 9, b0, -128)
        HALF_STEP(FMA, 28, 8, 9, 10, 11, b0, 0)
        I("decl %[rows]")
        I("cmovzq %[other], %[seed]")
        FMA(10, 12, 0) FMA(11, 12, 1)
        FMA(10, 13, 2) FMA(11, 13, 3)
        STORE(0, -128, c1) STORE(1, -96, c1)
        FMA(10, 14, 4) FMA(11, 14, 5)
        HALF_SEED(-128, 8, 9)
        FMA(10, 15, 6) FMA(11, 15, 7)
        HALF_SEED(0, 10, 11)
        STORE(2, 0, c1) STORE(3, 32, c1)
        STORE(4, -128, c3) STORE(5, -96, c3)
        STORE(6, 0, c3) STORE(7, 32, c3)
        LEA(416, a1, a1) LEA(416, a3, a3)
        LEA(512, c1, c1) LEA(512, c3, c3)
        I("jnz 2b")

        I("decl %[panels]") I("jz 3f")
        ADD(-3584, a1) ADD(-3584, a3)
        ADD(-3520, c1) ADD(-3520, c3)
        LEA(-64, seed, other)
        I("movl $7, %[rows]")
        I("jmp 2b")

        /*
         * Right-panel retirement selected the left seeds again. The first
         * two vectors of B[0] are already live. The rest of this tile
         * and its successor use both halves in a single accumulation.
         */
        I("3:")
        ADD(-64, c1)
        I("movl $2, %[rows]")
        I(".p2align 5")
        I("5:")
        B_CURSORS
        BLOAD(-64, seed, 10) BLOAD(-32, seed, 11)
        ALOAD(-128, a1, 12) ALOAD(0, a1, 13)
        FULL_STEP(MUL, 4, seed, 0)
        I("movl $3, %[chunks]")
        I(".p2align 5")
        I("4:")
        FULL_DEPTHS_1_4
        FULL_STEP(FMA, 24, b0, -128)
        FULL_STEP(FMA, 28, b0, 0)
        FULL_STEP(FMA, 32, b1, -128)
        FULL_STEP(FMA, 36, b1, 0)
        B_ADVANCE
        ADD(32, a1)
        I("decl %[chunks]") I("jnz 4b")

        FULL_DEPTHS_1_4
        FULL_STEP(FMA, 24, b0, -128)
        FULL_STEP(FMA, 28, b0, 0)
        FULL_LANE(FMA, 8, 0, 4, -128, seed)
        FULL_LANE(FMA, 9, 1, 5, -96, seed)
        FMA(10, 12, 2) FMA(10, 13, 6)
        FMA(11, 12, 3) FMA(11, 13, 7)
        STORE(0, -128, c1) STORE(1, -96, c1)
        STORE(2, -64, c1) STORE(3, -32, c1)
        STORE(4, 0, c1) STORE(5, 32, c1)
        STORE(6, 64, c1) STORE(7, 96, c1)
        ADD(160, a1) ADD(256, c1)
        I("decl %[rows]") I("jnz 5b")
        : [a1] "+&r"(a1), [a3] "+&r"(a3), [b0] "=&r"(b0),
          [b1] "=&r"(b1), [seed] "+&r"(seed), [other] "+&r"(other),
          [c1] "+&r"(c1), [c3] "+&r"(c3), [rows] "+&r"(rows),
          [panels] "+&r"(panels), [chunks] "=&r"(chunks)
        :
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15",
          "memory","cc"
    );
}
#endif

__attribute__((hot, aligned(64)))
void challenge_gemm(const float *restrict A, const float *restrict B,
                    float *restrict C, int M, int N, int K)
{
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 32) | (N ^ 32) | (K ^ 32)) == 0, 1)) {
        gemm32(A, B, C);
        return;
    }
#endif
    gemm_other(A, B, C, M, N, K);
}
