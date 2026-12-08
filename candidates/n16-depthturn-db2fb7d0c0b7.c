/* Both B rows survive each turn. Start two successor rows during
 * storeback with both resident depths. Unroll all four tiles.
 */
#include <stddef.h>

/*
 * Derived from mustafa najm's AutoPrize #504, zen3-disp8-singleasm-n16-v2.
 * It supplies the 4x16 tile, centered A/B/C bases, and two-A lookahead.
 * Related schedules: froid #758 (work across tile boundaries and early
 * stores), runner2 #600 (fixed B addressing), and fleet/16-return
 * (alternating depth from a different parent).
 */

static __attribute__((noinline, cold)) void gemm_fallback(
    const float *restrict A, const float *restrict B, float *restrict C,
    int M, int N, int K)
{
    if (M <= 0 || N <= 0)
        return;
    for (int i = 0; i < M; ++i) {
        float *ci = C + (size_t)i * N;
        for (int j = 0; j < N; ++j)
            ci[j] = 0.0f;
        for (int k = 0; k < K; ++k) {
            const float a = A[(size_t)i * K + k];
            const float *bk = B + (size_t)k * N;
            for (int j = 0; j < N; ++j)
                ci[j] += a * bk[j];
        }
    }
}

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
#define YMM(n) "%%ymm" #n
#define ACAST(r, k, y) \
    "vbroadcastss " #r "+4*(" #k ")(%[a]), " YMM(y) "\n\t"
#define BLOAD(base, lo, hi, left, right) \
    "vmovups " #lo "(%[" #base "]), " YMM(left) "\n\t" \
    "vmovups " #hi "(%[" #base "]), " YMM(right) "\n\t"
#define MUL(left, right, a, lo, hi) \
    "vmulps " YMM(left) ", " YMM(a) ", " YMM(lo) "\n\t" \
    "vmulps " YMM(right) ", " YMM(a) ", " YMM(hi) "\n\t"
#define FMA(left, right, a, lo, hi) \
    "vfmadd231ps " YMM(left) ", " YMM(a) ", " YMM(lo) "\n\t" \
    "vfmadd231ps " YMM(right) ", " YMM(a) ", " YMM(hi) "\n\t"
#define STORE(lo, hi, off, off2) \
    "vmovups " YMM(lo) ", " #off "(%[c])\n\t" \
    "vmovups " YMM(hi) ", " #off2 "(%[c])\n\t"

/* Local output rows 3, 0, 2, 1, in the issue order of #504. */
#define HEAD(k, next, left, right) \
    ACAST(64, k, 14) \
    ACAST(-128, k, 15) \
    MUL(left, right, 14, 6, 7) \
    ACAST(0, k, 14) \
    MUL(left, right, 15, 0, 1) \
    ACAST(-64, k, 15) \
    MUL(left, right, 14, 4, 5) \
    ACAST(64, next, 14) \
    MUL(left, right, 15, 2, 3) \
    ACAST(-128, next, 15)

/* Refill the other B bank. TAIL leaves both endpoint depths live. */
#define STEP(k, next, left, right, refill) \
    FMA(left, right, 14, 6, 7) \
    ACAST(0, k, 14) \
    refill \
    FMA(left, right, 15, 0, 1) \
    ACAST(-64, k, 15) \
    FMA(left, right, 14, 4, 5) \
    ACAST(64, next, 14) \
    FMA(left, right, 15, 2, 3) \
    ACAST(-128, next, 15)

#define TAIL(k, left, right) \
    FMA(left, right, 14, 6, 7) \
    ACAST(0, k, 14) \
    FMA(left, right, 15, 0, 1) \
    ACAST(-64, k, 15) \
    STORE(6, 7, 64, 96) \
    FMA(left, right, 14, 4, 5) \
    STORE(0, 1, -128, -96) \
    FMA(left, right, 15, 2, 3) \
    STORE(4, 5, 0, 32) \
    STORE(2, 3, -64, -32)

/* The same two B banks finish the old row tile and start the new one.
 * The old C base stays live until all old rows have been stored.
 */
#define TURN(k, second, left, right, second_l, second_r) \
    FMA(left, right, 14, 6, 7) \
    ACAST(0, k, 14) \
    FMA(left, right, 15, 0, 1) \
    ACAST(-64, k, 15) \
    "addq $256, %[a]\n\t" \
    STORE(6, 7, 64, 96) \
    ACAST(64, k, 12) \
    ACAST(-128, k, 13) \
    FMA(left, right, 14, 4, 5) \
    STORE(0, 1, -128, -96) \
    MUL(left, right, 12, 6, 7) \
    MUL(left, right, 13, 0, 1) \
    ACAST(64, second, 12) \
    ACAST(-128, second, 13) \
    FMA(left, right, 15, 2, 3) \
    FMA(second_l, second_r, 12, 6, 7) \
    STORE(4, 5, 0, 32) \
    FMA(second_l, second_r, 13, 0, 1) \
    STORE(2, 3, -64, -32) \
    "addq $256, %[c]\n\t"

/* Finish the two-depth head for local rows 2 and 1 and restore lookahead. */
#define RESUME(k, second, third, left, right, second_l, second_r, refill) \
    ACAST(0, k, 14) \
    ACAST(-64, k, 15) \
    MUL(left, right, 14, 4, 5) \
    ACAST(0, second, 14) \
    MUL(left, right, 15, 2, 3) \
    ACAST(-64, second, 15) \
    refill \
    FMA(second_l, second_r, 14, 4, 5) \
    ACAST(64, third, 14) \
    FMA(second_l, second_r, 15, 2, 3) \
    ACAST(-128, third, 15)

#define FORWARD_REST \
    STEP( 2,  3,  8,  9, BLOAD(b0, 64, 96, 10, 11)) \
    STEP( 3,  4, 10, 11, BLOAD(b1, -128, -96, 8, 9)) \
    STEP( 4,  5,  8,  9, BLOAD(b1, -64, -32, 10, 11)) \
    STEP( 5,  6, 10, 11, BLOAD(b1, 0, 32, 8, 9)) \
    STEP( 6,  7,  8,  9, BLOAD(b1, 64, 96, 10, 11)) \
    STEP( 7,  8, 10, 11, BLOAD(b2, -128, -96, 8, 9)) \
    STEP( 8,  9,  8,  9, BLOAD(b2, -64, -32, 10, 11)) \
    STEP( 9, 10, 10, 11, BLOAD(b2, 0, 32, 8, 9)) \
    STEP(10, 11,  8,  9, BLOAD(b2, 64, 96, 10, 11)) \
    STEP(11, 12, 10, 11, BLOAD(b3, -128, -96, 8, 9)) \
    STEP(12, 13,  8,  9, BLOAD(b3, -64, -32, 10, 11)) \
    STEP(13, 14, 10, 11, BLOAD(b3, 0, 32, 8, 9)) \
    STEP(14, 15,  8,  9, BLOAD(b3, 64, 96, 10, 11))

#define BACKWARD_REST \
    STEP(13, 12, 10, 11, BLOAD(b3, -128, -96, 8, 9)) \
    STEP(12, 11,  8,  9, BLOAD(b2, 64, 96, 10, 11)) \
    STEP(11, 10, 10, 11, BLOAD(b2, 0, 32, 8, 9)) \
    STEP(10,  9,  8,  9, BLOAD(b2, -64, -32, 10, 11)) \
    STEP( 9,  8, 10, 11, BLOAD(b2, -128, -96, 8, 9)) \
    STEP( 8,  7,  8,  9, BLOAD(b1, 64, 96, 10, 11)) \
    STEP( 7,  6, 10, 11, BLOAD(b1, 0, 32, 8, 9)) \
    STEP( 6,  5,  8,  9, BLOAD(b1, -64, -32, 10, 11)) \
    STEP( 5,  4, 10, 11, BLOAD(b1, -128, -96, 8, 9)) \
    STEP( 4,  3,  8,  9, BLOAD(b0, 64, 96, 10, 11)) \
    STEP( 3,  2, 10, 11, BLOAD(b0, 0, 32, 8, 9)) \
    STEP( 2,  1,  8,  9, BLOAD(b0, -64, -32, 10, 11)) \
    STEP( 1,  0, 10, 11, BLOAD(b0, -128, -96, 8, 9))

#endif

__attribute__((aligned(64)))
void challenge_gemm(const float *restrict A, const float *restrict B,
                    float *restrict C, int M, int N, int K)
{
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 16) | (N ^ 16) | (K ^ 16)) == 0, 1)) {
        const float *a = A + 32;
        const float *const b0 = B + 32;
        const float *const b1 = B + 96;
        const float *const b2 = B + 160;
        const float *const b3 = B + 224;
        float *c = C + 32;
        __asm__ __volatile__(
            BLOAD(b0, -128, -96, 8, 9)
            BLOAD(b0, -64, -32, 10, 11)
            HEAD(0, 1, 8, 9)
            STEP(1, 2, 10, 11, BLOAD(b0, 0, 32, 8, 9))
            FORWARD_REST
            TURN(15, 14, 10, 11, 8, 9)
            RESUME(15, 14, 13, 10, 11, 8, 9, BLOAD(b3, -64, -32, 10, 11))
            BACKWARD_REST
            TURN(0, 1, 8, 9, 10, 11)
            RESUME(0, 1, 2, 8, 9, 10, 11, BLOAD(b0, 0, 32, 8, 9))
            FORWARD_REST
            TURN(15, 14, 10, 11, 8, 9)
            RESUME(15, 14, 13, 10, 11, 8, 9, BLOAD(b3, -64, -32, 10, 11))
            BACKWARD_REST
            TAIL(0, 8, 9)
            : [a] "+&r"(a), [c] "+&r"(c)
            : [b0] "r"(b0), [b1] "r"(b1), [b2] "r"(b2), [b3] "r"(b3)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11", "ymm12","ymm13","ymm14","ymm15","cc","memory");
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}
