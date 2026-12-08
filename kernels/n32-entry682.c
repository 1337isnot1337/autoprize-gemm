/* AutoPrize FP32 GEMM: direct 2x32 row tiles with a shared B edge.
 * Two-row, full-width blocking from mustafa najm, submission #441:
 * https://autoprize.org/api/submission?id=441
 * Successor edge seeding adapted from 1337isnot1337, submission #512:
 * https://autoprize.org/api/submission?id=512
 * The #512 pipeline derives from rpinho, submission #449:
 * https://autoprize.org/api/submission?id=449
 */
#include <stddef.h>
#include <stdint.h>

static __attribute__((noinline, cold)) void gemm_fallback(
    const float *restrict A, const float *restrict B, float *restrict C,
    int M, int N, int K)
{
    if (M <= 0 || N <= 0) return;
    for (int i = 0; i < M; ++i) {
        float *ci = C + (size_t)i * N;
        for (int j = 0; j < N; ++j) ci[j] = 0.0f;
        for (int k = 0; k < K; ++k) {
            float a = A[(size_t)i * K + k];
            const float *bk = B + (size_t)k * N;
            for (int j = 0; j < N; ++j) ci[j] += a * bk[j];
        }
    }
}

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
/* ymm0..7 own C, ymm8/9 and ymm14/15 alternate A broadcasts, and
 * ymm10..13 carry one full B row. A is biased by 16 floats. */
#define A0(K, R) "vbroadcastss 4*(" #K "-16)(%[a]), %%ymm" #R "\n\t"
#define A1(K, R) "vbroadcastss 4*(" #K "-16)(%[a1]), %%ymm" #R "\n\t"
#define B(K, COL, R) "vmovups 128*(" #K ")+" #COL "(%[b]), %%ymm" #R "\n\t"
#define MUL(BR, AR, D) "vmulps %%ymm" #BR ", %%ymm" #AR ", %%ymm" #D "\n\t"
#define FMA(BR, AR, D) "vfmadd231ps %%ymm" #BR ", %%ymm" #AR ", %%ymm" #D "\n\t"
#define STORE(R, DISP) "vmovups %%ymm" #R ", " #DISP "(%[c])\n\t"

#define LOAD_B(K) B(K, 0, 10) B(K, 32, 11) B(K, 64, 12) B(K, 96, 13)
#define SEED() \
    MUL(10, 8, 0) MUL(10, 9, 4) MUL(11, 8, 1) MUL(11, 9, 5) \
    MUL(12, 8, 2) MUL(12, 9, 6) MUL(13, 8, 3) MUL(13, 9, 7)

/* Consume the current B chunk just before replacing it with its successor. */
#define STEP(K, AR0, AR1, NEXT0, NEXT1) \
    FMA(10, AR0, 0) FMA(10, AR1, 4) B(K, 0, 10) A0(K, NEXT0) \
    FMA(11, AR0, 1) FMA(11, AR1, 5) B(K, 32, 11) A1(K, NEXT1) \
    FMA(12, AR0, 2) FMA(12, AR1, 6) B(K, 64, 12) \
    FMA(13, AR0, 3) FMA(13, AR1, 7) B(K, 96, 13)
#define STEP_PAIR(K1, K2) STEP(K1, 14, 15, 8, 9) STEP(K2, 8, 9, 14, 15)

#define ADVANCE_A() "addq $256, %[a]\n\t" "addq $256, %[a1]\n\t"
#define ADVANCE_C() "addq $256, %[c]\n\t"
#define TURN_COLUMN(BR, R0, R1, D0, D1) \
    FMA(BR, 14, R0) FMA(BR, 15, R1) STORE(R0, D0) STORE(R1, D1) \
    MUL(BR, 8, R0) MUL(BR, 9, R1)
#define TURN(K) \
    ADVANCE_A() A0(K, 8) A1(K, 9) \
    TURN_COLUMN(10, 0, 4, 0, 128) TURN_COLUMN(11, 1, 5, 32, 160) \
    TURN_COLUMN(12, 2, 6, 64, 192) TURN_COLUMN(13, 3, 7, 96, 224) \
    ADVANCE_C()
#define FINISH_COLUMN(BR, R0, R1, D0, D1) \
    FMA(BR, 14, R0) FMA(BR, 15, R1) STORE(R0, D0) STORE(R1, D1)
static inline __attribute__((always_inline)) void gemm32_turn(
    const float *A, const float *B, float *C)
{
    const float *a = A + 16;
    const float *a1 = A + 48;
    int pairs = 8;
    __asm__ __volatile__(
        /* Only the first tile reads B[0] at entry. */
        LOAD_B(0) A0(0, 8) A1(0, 9) SEED()
        ".p2align 5\n\t"
        "1:\n\t"
        LOAD_B(1) A0(1, 14) A1(1, 15)
        STEP_PAIR(2,   3) STEP_PAIR(4,   5) STEP_PAIR(6,   7)
        STEP_PAIR(8,   9) STEP_PAIR(10, 11) STEP_PAIR(12, 13)
        STEP_PAIR(14, 15) STEP_PAIR(16, 17) STEP_PAIR(18, 19)
        STEP_PAIR(20, 21) STEP_PAIR(22, 23) STEP_PAIR(24, 25)
        STEP_PAIR(26, 27) STEP_PAIR(28, 29) STEP_PAIR(30, 31)
        /* B[31] survives the turn. The current tile's final B
         * is the next tile's first B, with no reload. */
        TURN(31)
        LOAD_B(30) A0(30, 14) A1(30, 15)
        STEP_PAIR(29, 28) STEP_PAIR(27, 26) STEP_PAIR(25, 24)
        STEP_PAIR(23, 22) STEP_PAIR(21, 20) STEP_PAIR(19, 18)
        STEP_PAIR(17, 16) STEP_PAIR(15, 14) STEP_PAIR(13, 12)
        STEP_PAIR(11, 10) STEP_PAIR(9,   8) STEP_PAIR(7,   6)
        STEP_PAIR(5,   4) STEP_PAIR(3,   2) STEP_PAIR(1,   0)
        "decl %[pairs]\n\t"
        "jz 2f\n\t"
        TURN(0)
        "jmp 1b\n\t"
        /* The final tile writes C without touching a successor. */
        "2:\n\t"
        FINISH_COLUMN(10, 0, 4, 0, 128) FINISH_COLUMN(11, 1, 5, 32, 160)
        FINISH_COLUMN(12, 2, 6, 64, 192) FINISH_COLUMN(13, 3, 7, 96, 224)
        : [a] "+&r"(a), [a1] "+&r"(a1), [c] "+&r"(C), [pairs] "+&r"(pairs)
        : [b] "r"(B)
        : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7",
          "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15",
          "cc", "memory");
}

#define RESIDENT_A0(K, R) "vbroadcastss 4*(" #K "-32)(%[a]), %%ymm" #R "\n\t"
#define RESIDENT_A1(K, R) "vbroadcastss 4*(" #K ")(%[a]), %%ymm" #R "\n\t"
#define RESIDENT_STORE(R, DISP) "vmovups %%ymm" #R ", (" #DISP "-128)(%[c])\n\t"
#define SEED_ROW0() MUL(12, 8, 0) MUL(13, 8, 1) MUL(14, 8, 2) MUL(15, 8, 3)
#define SEED_ROW1() MUL(12, 9, 4) MUL(13, 9, 5) MUL(14, 9, 6) MUL(15, 9, 7)
#define RESIDENT_SEED() RESIDENT_A0(0, 8) RESIDENT_A1(0, 9) SEED_ROW0() SEED_ROW1()
#define DOT(K) \
    RESIDENT_A0(K, 8) RESIDENT_A1(K, 9) B(K, 0, 10) B(K, 32, 11) \
    FMA(10, 8, 0) FMA(10, 9, 4) FMA(11, 8, 1) FMA(11, 9, 5) \
    B(K, 64, 10) B(K, 96, 11) \
    FMA(10, 8, 2) FMA(10, 9, 6) FMA(11, 8, 3) FMA(11, 9, 7)
/* The tail writes the first columns before finishing the remaining
 * columns. The last two groups still use B[31] in ymm10/11. */
#define TAIL_LEFT() \
    RESIDENT_A0(31, 8) RESIDENT_A1(31, 9) B(31, 0, 10) B(31, 32, 11) \
    FMA(10, 8, 0) FMA(10, 9, 4) FMA(11, 8, 1) FMA(11, 9, 5) \
    B(31, 64, 10) B(31, 96, 11) \
    RESIDENT_STORE(0, 0) RESIDENT_STORE(4, 128) RESIDENT_STORE(1, 32) RESIDENT_STORE(5, 160)
#define TAIL_ROW0() FMA(10, 8, 2) FMA(11, 8, 3) RESIDENT_STORE(2, 64) RESIDENT_STORE(3, 96)
#define TAIL_ROW1() FMA(10, 9, 6) FMA(11, 9, 7) RESIDENT_STORE(6, 192) RESIDENT_STORE(7, 224)

static inline __attribute__((always_inline)) void gemm32_resident(
    const float *A, const float *B, float *C)
{
    const float *a = A + 32;
    float *c = C + 32;
    int tiles = 16;
    __asm__ __volatile__(
        /* Only the head loads B[0]. */
        B(0, 0, 12) B(0, 32, 13) B(0, 64, 14) B(0, 96, 15)
        RESIDENT_SEED()
        ".p2align 5\n\t"
        "1:\n\t"
        DOT(1)  DOT(2)  DOT(3)  DOT(4)  DOT(5)  DOT(6)  DOT(7)  DOT(8)
        DOT(9)  DOT(10) DOT(11) DOT(12) DOT(13) DOT(14) DOT(15) DOT(16)
        DOT(17) DOT(18) DOT(19) DOT(20) DOT(21) DOT(22) DOT(23) DOT(24)
        DOT(25) DOT(26) DOT(27) DOT(28) DOT(29) DOT(30)
        TAIL_LEFT()
        "decl %[tiles]\n\t"
        "jz 2f\n\t"
        /* The old rows free their accumulators as each goes to C.
         * Seed the next rows with the B[0] vectors we already have. */
        TAIL_ROW0() TAIL_ROW1()
        "addq $256, %[a]\n\t"
        RESIDENT_A0(0, 8) RESIDENT_A1(0, 9)
        SEED_ROW0()
        "addq $256, %[c]\n\t"
        SEED_ROW1()
        "jmp 1b\n\t"

        /* Last tile: no successor reads or seeds. */
        "2:\n\t"
        TAIL_ROW0() TAIL_ROW1()
        : [a] "+&r"(a), [c] "+&r"(c), [tiles] "+&r"(tiles)
        : [b] "r"(B)
        : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7",
          "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15",
          "cc", "memory");
}
#endif

__attribute__((aligned(64)))
void challenge_gemm(const float *restrict A, const float *restrict B,
                    float *restrict C, int M, int N, int K)
{
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(M == 32 && N == 32 && K == 32, 1)) {
        /* Only B's address selects the schedule. Misaligned vector loads
         * benefit from more space between a B load and its first use. */
        if (((uintptr_t)B & 31) == 0)
            gemm32_resident(A, B, C);
        else
            gemm32_turn(A, B, C);
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}
