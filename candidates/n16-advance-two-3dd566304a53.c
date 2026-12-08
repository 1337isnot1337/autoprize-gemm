/* 16x16 row-major FP32 GEMM with two successor row products.
 *
 * Sources for the schedule:
 * 1337isnot1337, Davis lookahead tile 16, AutoPrize #289
 * https://autoprize.org/api/submission?id=289
 * froid, froid-zen3-4bptr-laab-n16-v6, AutoPrize #607
 * https://autoprize.org/api/submission?id=607
 *
 * Fixed A anchor with direct displacements for all four tiles.
 * B bases at rows 2 and 10 keep eight depths within signed byte displacements.
 * B rows 0 and 1 remain in YMM registers across all four tiles.
 * Two accumulator pairs are recycled immediately after their stores at
 * each of the first three tile boundaries. Both seeded rows coexist before
 * the last old row's FMAs. The final tile uses an exit with no lookahead.
 * All A displacements below are bytes relative to A + 32 floats.
 * Each output lane traverses k=0..15 in order, with a multiply then 15 FMAs.
 */
#include <stddef.h>

static __attribute__((noinline, cold)) void
gemm_fallback(const float *restrict A, const float *restrict B,
              float *restrict C, int M, int N, int K) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                sum += A[(size_t)i * K + k] * B[(size_t)k * N + j];
            }
            C[(size_t)i * N + j] = sum;
        }
    }
}

#if defined(__x86_64__) && defined(__AVX__) && defined(__FMA__)
#define TILE_BODY(bias) \
    /* Finish k=0 for this tile and start A broadcasts for k=1. */ \
    "vbroadcastss 0+" bias "(%[a]), %%ymm14\n\t" \
    "vbroadcastss 64+" bias "(%[a]), %%ymm15\n\t" \
    "vmulps %%ymm12, %%ymm14, %%ymm4\n\t" \
    "vmulps %%ymm13, %%ymm14, %%ymm5\n\t" \
    "vbroadcastss -124+" bias "(%[a]), %%ymm14\n\t" \
    "vmulps %%ymm12, %%ymm15, %%ymm6\n\t" \
    "vmulps %%ymm13, %%ymm15, %%ymm7\n\t" \
    "vbroadcastss -60+" bias "(%[a]), %%ymm15\n\t" \
    "vmovups 0(%[b0]), %%ymm8\n\t" \
    "vmovups 32(%[b0]), %%ymm9\n\t" \
    /* Two A broadcast registers lead the FMAs by two output rows. */ \
    "vfmadd231ps %%ymm10, %%ymm14, %%ymm0\n\t" \
    "vfmadd231ps %%ymm11, %%ymm14, %%ymm1\n\t" \
    "vbroadcastss 4+" bias "(%[a]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t" \
    "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t" \
    "vbroadcastss 68+" bias "(%[a]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t" \
    "vbroadcastss -120+" bias "(%[a]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t" \
    "vbroadcastss -56+" bias "(%[a]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm0\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm1\n\t" \
    "vbroadcastss 8+" bias "(%[a]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t" \
    "vbroadcastss 72+" bias "(%[a]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vbroadcastss -116+" bias "(%[a]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t" \
    "vbroadcastss -52+" bias "(%[a]), %%ymm15\n\t" \
    "vmovups 64(%[b0]), %%ymm8\n\t" \
    "vmovups 96(%[b0]), %%ymm9\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm0\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm1\n\t" \
    "vbroadcastss 12+" bias "(%[a]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t" \
    "vbroadcastss 76+" bias "(%[a]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vbroadcastss -112+" bias "(%[a]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t" \
    "vbroadcastss -48+" bias "(%[a]), %%ymm15\n\t" \
    "vmovups 128(%[b0]), %%ymm8\n\t" \
    "vmovups 160(%[b0]), %%ymm9\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm0\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm1\n\t" \
    "vbroadcastss 16+" bias "(%[a]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t" \
    "vbroadcastss 80+" bias "(%[a]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vbroadcastss -108+" bias "(%[a]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t" \
    "vbroadcastss -44+" bias "(%[a]), %%ymm15\n\t" \
    "vmovups 192(%[b0]), %%ymm8\n\t" \
    "vmovups 224(%[b0]), %%ymm9\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm0\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm1\n\t" \
    "vbroadcastss 20+" bias "(%[a]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t" \
    "vbroadcastss 84+" bias "(%[a]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vbroadcastss -104+" bias "(%[a]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t" \
    "vbroadcastss -40+" bias "(%[a]), %%ymm15\n\t" \
    "vmovups 256(%[b0]), %%ymm8\n\t" \
    "vmovups 288(%[b0]), %%ymm9\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm0\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm1\n\t" \
    "vbroadcastss 24+" bias "(%[a]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t" \
    "vbroadcastss 88+" bias "(%[a]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vbroadcastss -100+" bias "(%[a]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t" \
    "vbroadcastss -36+" bias "(%[a]), %%ymm15\n\t" \
    "vmovups 320(%[b0]), %%ymm8\n\t" \
    "vmovups 352(%[b0]), %%ymm9\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm0\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm1\n\t" \
    "vbroadcastss 28+" bias "(%[a]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t" \
    "vbroadcastss 92+" bias "(%[a]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vbroadcastss -96+" bias "(%[a]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t" \
    "vbroadcastss -32+" bias "(%[a]), %%ymm15\n\t" \
    "vmovups -128(%[b1]), %%ymm8\n\t" \
    "vmovups -96(%[b1]), %%ymm9\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm0\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm1\n\t" \
    "vbroadcastss 32+" bias "(%[a]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t" \
    "vbroadcastss 96+" bias "(%[a]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vbroadcastss -92+" bias "(%[a]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t" \
    "vbroadcastss -28+" bias "(%[a]), %%ymm15\n\t" \
    "vmovups -64(%[b1]), %%ymm8\n\t" \
    "vmovups -32(%[b1]), %%ymm9\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm0\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm1\n\t" \
    "vbroadcastss 36+" bias "(%[a]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t" \
    "vbroadcastss 100+" bias "(%[a]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vbroadcastss -88+" bias "(%[a]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t" \
    "vbroadcastss -24+" bias "(%[a]), %%ymm15\n\t" \
    "vmovups 0(%[b1]), %%ymm8\n\t" \
    "vmovups 32(%[b1]), %%ymm9\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm0\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm1\n\t" \
    "vbroadcastss 40+" bias "(%[a]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t" \
    "vbroadcastss 104+" bias "(%[a]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vbroadcastss -84+" bias "(%[a]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t" \
    "vbroadcastss -20+" bias "(%[a]), %%ymm15\n\t" \
    "vmovups 64(%[b1]), %%ymm8\n\t" \
    "vmovups 96(%[b1]), %%ymm9\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm0\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm1\n\t" \
    "vbroadcastss 44+" bias "(%[a]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t" \
    "vbroadcastss 108+" bias "(%[a]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vbroadcastss -80+" bias "(%[a]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t" \
    "vbroadcastss -16+" bias "(%[a]), %%ymm15\n\t" \
    "vmovups 128(%[b1]), %%ymm8\n\t" \
    "vmovups 160(%[b1]), %%ymm9\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm0\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm1\n\t" \
    "vbroadcastss 48+" bias "(%[a]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t" \
    "vbroadcastss 112+" bias "(%[a]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vbroadcastss -76+" bias "(%[a]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t" \
    "vbroadcastss -12+" bias "(%[a]), %%ymm15\n\t" \
    "vmovups 192(%[b1]), %%ymm8\n\t" \
    "vmovups 224(%[b1]), %%ymm9\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm0\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm1\n\t" \
    "vbroadcastss 52+" bias "(%[a]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t" \
    "vbroadcastss 116+" bias "(%[a]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vbroadcastss -72+" bias "(%[a]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t" \
    "vbroadcastss -8+" bias "(%[a]), %%ymm15\n\t" \
    "vmovups 256(%[b1]), %%ymm8\n\t" \
    "vmovups 288(%[b1]), %%ymm9\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm0\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm1\n\t" \
    "vbroadcastss 56+" bias "(%[a]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t" \
    "vbroadcastss 120+" bias "(%[a]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vbroadcastss -68+" bias "(%[a]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t" \
    "vbroadcastss -4+" bias "(%[a]), %%ymm15\n\t" \
    "vmovups 320(%[b1]), %%ymm8\n\t" \
    "vmovups 352(%[b1]), %%ymm9\n\t"

#define TILE_EXIT_AND_SEED(bias) \
    /* k=15. Store old rows before reusing their accumulators. */ \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm0\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm1\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t" \
    "vmovups %%ymm0, -128(%[c])\n\t" \
    "vmovups %%ymm1, -96(%[c])\n\t" \
    "vbroadcastss 128+" bias "(%[a]), %%ymm14\n\t" \
    "vmovups %%ymm2, -64(%[c])\n\t" \
    "vmovups %%ymm3, -32(%[c])\n\t" \
    "vmulps %%ymm12, %%ymm14, %%ymm0\n\t" \
    "vmulps %%ymm13, %%ymm14, %%ymm1\n\t" \
    "vbroadcastss 60+" bias "(%[a]), %%ymm14\n\t" \
    "vbroadcastss 124+" bias "(%[a]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vbroadcastss 192+" bias "(%[a]), %%ymm14\n\t" \
    "vmulps %%ymm12, %%ymm14, %%ymm2\n\t" \
    "vmulps %%ymm13, %%ymm14, %%ymm3\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t" \
    "vmovups %%ymm4, 0(%[c])\n\t" \
    "vmovups %%ymm5, 32(%[c])\n\t" \
    "vmovups %%ymm6, 64(%[c])\n\t" \
    "vmovups %%ymm7, 96(%[c])\n\t" \
    "addq $256, %[c]\n\t"

__attribute__((hot, aligned(64)))
#endif
void challenge_gemm(const float *restrict A, const float *restrict B,
                    float *restrict C, int M, int N, int K) {
#if defined(__x86_64__) && defined(__AVX__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 16) | (N ^ 16) | (K ^ 16)) == 0, 1)) {
        const float *a = A + 32;
        const float *b0 = B + 32;
        const float *b1 = B + 160;
        float *c = C + 32;
        __asm__ volatile (
            "vmovups -128(%[b0]), %%ymm12\n\t"
            "vmovups -96(%[b0]), %%ymm13\n\t"
            "vmovups -64(%[b0]), %%ymm10\n\t"
            "vmovups -32(%[b0]), %%ymm11\n\t"
            // First tile only. Later tiles arrive with these two products already computed.
            "vbroadcastss -128(%[a]), %%ymm14\n\t"
            "vbroadcastss -64(%[a]), %%ymm15\n\t"
            "vmulps %%ymm12, %%ymm14, %%ymm0\n\t"
            "vmulps %%ymm13, %%ymm14, %%ymm1\n\t"
            "vmulps %%ymm12, %%ymm15, %%ymm2\n\t"
            "vmulps %%ymm13, %%ymm15, %%ymm3\n\t"
            TILE_BODY("0")
            TILE_EXIT_AND_SEED("0")
            TILE_BODY("256")
            TILE_EXIT_AND_SEED("256")
            TILE_BODY("512")
            TILE_EXIT_AND_SEED("512")
            TILE_BODY("768")
            // k=15. Store old rows before reusing their accumulators.
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm1\n\t"
            "vbroadcastss 828(%[a]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss 892(%[a]), %%ymm15\n\t"
            "vmovups %%ymm0, -128(%[c])\n\t"
            "vmovups %%ymm1, -96(%[c])\n\t"
            "vmovups %%ymm2, -64(%[c])\n\t"
            "vmovups %%ymm3, -32(%[c])\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"
            "vmovups %%ymm4, 0(%[c])\n\t"
            "vmovups %%ymm5, 32(%[c])\n\t"
            "vmovups %%ymm6, 64(%[c])\n\t"
            "vmovups %%ymm7, 96(%[c])\n\t"
            : [c] "+&r"(c)
            : [b0] "r"(b0), [b1] "r"(b1), [a] "r"(a)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory"
        );
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}

#undef TILE_BODY
#undef TILE_EXIT_AND_SEED
