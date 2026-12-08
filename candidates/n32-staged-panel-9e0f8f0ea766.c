/*
 * FP32 GEMM, packed 16-column panels.
 * Derived from froid's AutoPrize #759 (4x16 tile, alternating B registers,
 * unrolled depth and successor-tile seed).
 * https://autoprize.org/api/submission?id=759
 * Delayed output stores and B preloading also appear in rpinho #125 and
 * kosters #470. This variant copies each panel once, fuses the left copy
 * with its first tile, and uses a single compact B cursor for packed tiles.
 */
#include <stddef.h>

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__) && defined(__GNUC__)
#include <immintrin.h>

#define STR_(x) #x
#define STR(x) STR_(x)

#define ROW01(k) \
    "vbroadcastss " STR(k) "-128(%[a0]), %%ymm12\n\t" \
    "vbroadcastss " STR(k)      "(%[a0]), %%ymm13\n\t"
#define ROW2(k) "vbroadcastss " STR(k) "-128(%[a2]), %%ymm14\n\t"
#define ROW3(k) "vbroadcastss " STR(k)      "(%[a2]), %%ymm15\n\t"

#define ACCUM(op,b0,b1) \
    op b0 ", %%ymm12, %%ymm0\n\t" op b1 ", %%ymm12, %%ymm1\n\t" \
    op b0 ", %%ymm13, %%ymm2\n\t" op b1 ", %%ymm13, %%ymm3\n\t" \
    op b0 ", %%ymm14, %%ymm4\n\t" op b1 ", %%ymm14, %%ymm5\n\t" \
    op b0 ", %%ymm15, %%ymm6\n\t" op b1 ", %%ymm15, %%ymm7\n\t"

#define MUL "vmulps "
#define FMA "vfmadd231ps "
#define EVEN0 "%%ymm8"
#define EVEN1 "%%ymm9"
#define ODD0 "%%ymm10"
#define ODD1 "%%ymm11"

#define OUTPUT \
    "vmovups %%ymm0, -128(%[c0])\n\t" \
    "vmovups %%ymm1,  -96(%[c0])\n\t" \
    "vmovups %%ymm2,    0(%[c0])\n\t" \
    "vmovups %%ymm3,   32(%[c0])\n\t" \
    "vmovups %%ymm4, -128(%[c2])\n\t" \
    "vmovups %%ymm5,  -96(%[c2])\n\t" \
    "vmovups %%ymm6,    0(%[c2])\n\t" \
    "vmovups %%ymm7,   32(%[c2])\n\t"

#define CLOBBERS \
    "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", \
    "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", \
    "cc", "memory"

#define STREAM(op,k,b,p) \
    "vmovups " STR(b)      "(%[b]), %%ymm8\n\t" \
    "vmovups " STR(b) "+32(%[b]), %%ymm9\n\t" \
    ROW01(k) ROW2(k) \
    "vmovaps %%ymm8, " STR(p)      "(%[p])\n\t" \
    ROW3(k) \
    "vmovaps %%ymm9, " STR(p) "+32(%[p])\n\t" \
    ACCUM(op,EVEN0,EVEN1)

static inline void stream_first_tile(const float *a, const float *b,
                                     float *c, float *panel) {
    const float *a0 = a + 32;
    const float *a2 = a + 96;
    const float *direct = b + 32;
    float *packed = panel + 32;
    unsigned groups = 7;
    __asm__ volatile (
        STREAM(MUL,0,-128,-128)
        STREAM(FMA,4,   0, -64)
        "add $256, %[b]\n\t"
        STREAM(FMA,8,-128,   0)
        STREAM(FMA,12,  0,  64)
        "add $256, %[b]\n\t"
        "add $256, %[p]\n\t"
        "add $16, %[a0]\n\t"
        "add $16, %[a2]\n\t"
        ".p2align 5\n\t"
        "1:\n\t"
        STREAM(FMA,0,-128,-128)
        STREAM(FMA,4,   0, -64)
        "add $256, %[b]\n\t"
        STREAM(FMA,8,-128,   0)
        STREAM(FMA,12,  0,  64)
        "add $256, %[b]\n\t"
        "add $256, %[p]\n\t"
        "add $16, %[a0]\n\t"
        "add $16, %[a2]\n\t"
        "dec %[groups]\n\t"
        "jnz 1b\n\t"
        OUTPUT
        : [a0] "+&r"(a0), [a2] "+&r"(a2), [b] "+&r"(direct),
          [p] "+&r"(packed), [groups] "+&r"(groups)
        : [c0] "r"(c + 32), [c2] "r"(c + 96)
        : CLOBBERS
    );
}

static inline void stage_panel(const float *b, float *panel) {
    #pragma GCC unroll 4
    for (int k = 0; k < 32; ++k) {
        _mm256_store_ps(panel + 16*k, _mm256_loadu_ps(b + 32*k));
        _mm256_store_ps(panel + 16*k + 8, _mm256_loadu_ps(b + 32*k + 8));
    }
}

#define LOAD(offset,b0,b1) \
    "vmovaps " STR(offset)      "(%[bp]), " b0 "\n\t" \
    "vmovaps " STR(offset) "+32(%[bp]), " b1 "\n\t"

/* Load depth k+2 into the bank whose current values have just died. */
#define STEP(op,k,b0,b1,offset) \
    ROW01(k) \
    op b0 ", %%ymm12, %%ymm0\n\t" op b1 ", %%ymm12, %%ymm1\n\t" \
    ROW2(k) \
    op b0 ", %%ymm13, %%ymm2\n\t" op b1 ", %%ymm13, %%ymm3\n\t" \
    ROW3(k) \
    op b0 ", %%ymm14, %%ymm4\n\t" op b1 ", %%ymm14, %%ymm5\n\t" \
    op b0 ", %%ymm15, %%ymm6\n\t" \
    "vmovaps " STR(offset) "(%[bp]), " b0 "\n\t" \
    op b1 ", %%ymm15, %%ymm7\n\t" \
    "vmovaps " STR(offset) "+32(%[bp]), " b1 "\n\t"

#define ADVANCE_4     "add $256, %[bp]\n\t"
#define ADVANCE_A     "add $32, %[a0]\n\t" "add $32, %[a2]\n\t"

/* bp is centered on the third depth of a four-depth group. */
#define EIGHT(first_op) \
    STEP(first_op,0,EVEN0,EVEN1,    0) \
    STEP(FMA,     4,ODD0, ODD1,    64) \
    ADVANCE_4 \
    STEP(FMA,     8,EVEN0,EVEN1, -128) \
    STEP(FMA,    12,ODD0, ODD1,   -64) \
    STEP(FMA,    16,EVEN0,EVEN1,    0) \
    STEP(FMA,    20,ODD0, ODD1,    64) \
    ADVANCE_4 \
    STEP(FMA,    24,EVEN0,EVEN1, -128) \
    STEP(FMA,    28,ODD0, ODD1,   -64) \
    ADVANCE_A

static __attribute__((noinline)) void packed_tiles(const float *a, const float *panel,
                                                   float *c, unsigned tiles) {
    const float *a0 = a + 32;
    const float *a2 = a + 96;
    const float *bp = panel + 32;
    float *c0 = c + 32;
    float *c2 = c + 96;
    unsigned groups;
    __asm__ volatile (
        LOAD(-128,EVEN0,EVEN1)
        LOAD( -64,ODD0, ODD1)
        ".p2align 5\n\t"
        "2:\n\t"
        EIGHT(MUL)
        "mov $2, %[groups]\n\t"
        ".p2align 5\n\t"
        "1:\n\t"
        EIGHT(FMA)
        "dec %[groups]\n\t"
        "jnz 1b\n\t"
        STEP(FMA, 0,EVEN0,EVEN1,    0)
        STEP(FMA, 4,ODD0, ODD1,    64)
        ADVANCE_4
        STEP(FMA, 8,EVEN0,EVEN1, -128)
        STEP(FMA,12,ODD0, ODD1,   -64)
        STEP(FMA,16,EVEN0,EVEN1,    0)
        STEP(FMA,20,ODD0, ODD1,    64)
        "sub $1792, %[bp]\n\t"
        STEP(FMA,24,EVEN0,EVEN1, -128)
        ROW01(28) ROW2(28) ROW3(28)
        "add $416, %[a0]\n\t"
        "add $416, %[a2]\n\t"
        "vfmadd231ps %%ymm10, %%ymm12, %%ymm0\n\t"
        "vfmadd231ps %%ymm11, %%ymm12, %%ymm1\n\t"
        "vfmadd231ps %%ymm10, %%ymm13, %%ymm2\n\t"
        "vfmadd231ps %%ymm11, %%ymm13, %%ymm3\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"
        "vmovaps -64(%[bp]), %%ymm10\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"
        "vmovaps -32(%[bp]), %%ymm11\n\t"
        OUTPUT
        "add $512, %[c0]\n\t"
        "add $512, %[c2]\n\t"
        "dec %[tiles]\n\t"
        "jnz 2b\n\t"
        : [a0] "+&r"(a0), [a2] "+&r"(a2), [bp] "+&r"(bp),
          [c0] "+&r"(c0), [c2] "+&r"(c2), [tiles] "+&r"(tiles),
          [groups] "=&r"(groups)
        :
        : CLOBBERS
    );
}
#endif

static __attribute__((noinline, cold)) void
gemm_fallback(const float *restrict a, const float *restrict b,
              float *restrict c, int m, int n, int k) {
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            float sum = 0.0f;
            for (int d = 0; d < k; ++d)
                sum += a[(size_t)i*k + d] * b[(size_t)d*n + j];
            c[(size_t)i*n + j] = sum;
        }
    }
}

__attribute__((hot, aligned(64)))
void challenge_gemm(const float *restrict a, const float *restrict b,
                    float *restrict c, int m, int n, int k) {
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__) && defined(__GNUC__)
    if (__builtin_expect(m == 32 && n == 32 && k == 32, 1)) {
        _Alignas(64) float panel[32 * 16];
        stream_first_tile(a, b, c, panel);
        packed_tiles(a + 4*32, panel, c + 4*32, 7);
        stage_panel(b + 16, panel);
        packed_tiles(a, panel, c + 16, 8);
        return;
    }
#endif
    gemm_fallback(a, b, c, m, n, k);
}
