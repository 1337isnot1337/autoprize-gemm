/* Adapted from kosters, AutoPrize entry 297: https://autoprize.org/api/submission?id=297
   Fused output reconstruction, fixed-size 256 entry. */
#include <stddef.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

static __attribute__((noinline, cold)) void gemm_fallback(
    const float * restrict A, const float * restrict B, float * restrict C,
    int M, int N, int K) {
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

#define BP_STRIDE (128 * 16 + 16)

static struct {
    float Xb0[256 * 256];       float p00[16];
    float Yb0[256 * 256];       float p01[16];
    float Xb1[128 * 128];       float p0[16];
    float Yb1[8 * BP_STRIDE];   float p1[16];
    float Bp128[8 * BP_STRIDE]; float p2[16];
    float Acopy[128 * 128];     float p3[16];
    float xi[128];              float p4[16];
    float neg_eta[128];
} ws __attribute__((aligned(64)));

#define STD128_K(oa, ob) \
    "vmovaps " #ob "(%[bp]),    %%ymm8\n\t" \
    "vmovaps " #ob "+32(%[bp]), %%ymm9\n\t" \
    "vbroadcastss " #oa "(%[a]),      %%ymm12\n\t" \
    "vbroadcastss " #oa "+512(%[a]),  %%ymm13\n\t" \
    "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss " #oa "+1024(%[a]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss " #oa "+1536(%[a]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t" \
    "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"

#define TRK128_ROW(ro, oa, c0, c1) \
    "vbroadcastss " #ro "+" #oa "(%[a]),   %%ymm12\n\t" \
    "vbroadcastss " #ro "+" #oa "+4(%[a]), %%ymm13\n\t" \
    "vaddps %%ymm10, %%ymm12, %%ymm14\n\t" \
    "vaddps %%ymm8,  %%ymm13, %%ymm15\n\t" \
    "vaddps %%ymm11, %%ymm12, %%ymm12\n\t" \
    "vaddps %%ymm9,  %%ymm13, %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%" c0 "\n\t" \
    "vfmadd231ps %%ymm13, %%ymm12, %%" c1 "\n\t"

#define TRK128_PAIR(oa, ob) \
    "vmovaps " #ob "(%[bp]),    %%ymm8\n\t" \
    "vmovaps " #ob "+32(%[bp]), %%ymm9\n\t" \
    "vmovaps " #ob "+64(%[bp]), %%ymm10\n\t" \
    "vmovaps " #ob "+96(%[bp]), %%ymm11\n\t" \
    TRK128_ROW(   0, oa, "ymm0", "ymm1") \
    TRK128_ROW( 512, oa, "ymm2", "ymm3") \
    TRK128_ROW(1024, oa, "ymm4", "ymm5") \
    TRK128_ROW(1536, oa, "ymm6", "ymm7")

#define MIX128_CORE \
    "vmovaps   0(%[ne]), %%ymm8\n\t" \
    "vmovaps  32(%[ne]), %%ymm9\n\t" \
    "vbroadcastss  0(%[xp]), %%ymm12\n\t" \
    "vbroadcastss  4(%[xp]), %%ymm13\n\t" \
    "vsubps %%ymm12, %%ymm8, %%ymm0\n\t" \
    "vbroadcastss  8(%[xp]), %%ymm14\n\t" \
    "vsubps %%ymm12, %%ymm9, %%ymm1\n\t" \
    "vbroadcastss 12(%[xp]), %%ymm15\n\t" \
    "vsubps %%ymm13, %%ymm8, %%ymm2\n\t" \
    "vsubps %%ymm13, %%ymm9, %%ymm3\n\t" \
    "vsubps %%ymm14, %%ymm8, %%ymm4\n\t" \
    "vsubps %%ymm14, %%ymm9, %%ymm5\n\t" \
    "vsubps %%ymm15, %%ymm8, %%ymm6\n\t" \
    "vsubps %%ymm15, %%ymm9, %%ymm7\n\t" \
    ".p2align 5\n\t" \
    "1:\n\t" \
    STD128_K( 0, -128) TRK128_PAIR( 4,  -64) \
    STD128_K(12,   64) TRK128_PAIR(16,  128) \
    STD128_K(24,  256) TRK128_PAIR(28,  320) \
    STD128_K(36,  448) TRK128_PAIR(40,  512) \
    "addq $48,  %[a]\n\t" \
    "addq $768, %[bp]\n\t" \
    "decq %[gcnt]\n\t" \
    "jnz 1b\n\t" \
    STD128_K( 0, -128) TRK128_PAIR( 4,  -64) \
    STD128_K(12,   64) TRK128_PAIR(16,  128) \
    STD128_K(24,  256) STD128_K(28,  320)

static __attribute__((noinline)) void run_bp_128_store(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,
    const float * restrict xi, const float * restrict neg_eta)
{
    long ldc_b = (long)ldc * 4;
    for (int jb = 0; jb < 8; ++jb) {
        const float *bp_col = Bp + jb * BP_STRIDE;
        const float *ne = neg_eta + jb * 16;
        float *Ccol = C + jb * 16;
        #pragma GCC unroll 1
        for (int i = 0; i < 128; i += 4) {
            const float *a = A128 + i * 128;
            const float *bp = bp_col + 32;
            const float *xp = xi + i;
            float *cp = Ccol + (size_t)i * ldc;
            ptrdiff_t gcnt = 10;
            __asm__ __volatile__ (
                MIX128_CORE
                "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
                "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
                "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
                "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t"
                : [a] "+r"(a), [bp] "+r"(bp), [cp] "+r"(cp), [gcnt] "+r"(gcnt)
                : [ldc] "r"(ldc_b), [xp] "r"(xp), [ne] "r"(ne)
                : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
                  "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
            );
        }
    }
}

static __attribute__((noinline)) void recover_tiles_128(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc, float *restrict save,
    const float * restrict xi, const float * restrict neg_eta)
{
    long ldc_b = (long)ldc * 4;
    for (int jb = 0; jb < 8; ++jb) {
        const float *bp_col = Bp + jb * BP_STRIDE;
        const float *ne = neg_eta + jb * 16;
        float *Ccol = C + jb * 16;
        #pragma GCC unroll 1
        for (int i = 0; i < 128; i += 4) {
            const float *a = A128 + i * 128;
            const float *bp = bp_col + 32;
            const float *xp = xi + i;
            float *cp = Ccol + (size_t)i * ldc;
            ptrdiff_t gcnt = 10;
            float *dp=cp+128*ldc; float *sp=save+i*128+jb*16;
            __asm__ __volatile__ (
                MIX128_CORE
                "vmovups %%ymm0, 0(%[sp])\n\t"
                "vaddps 512(%[cp]), %%ymm0, %%ymm8\n\t"
                "vaddps 0(%[dp]), %%ymm8, %%ymm9\n\t"
                "vmovups 512(%[dp]), %%ymm10\n\t"
                "vmovups %%ymm9, 0(%[dp])\n\t"
                "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
                "vmovups %%ymm11, 512(%[dp])\n\t"
                "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
                "vaddps 0(%[cp]), %%ymm10, %%ymm11\n\t"
                "vmovups %%ymm11, 512(%[cp])\n\t"
                "vmovups %%ymm1, 32(%[sp])\n\t"
                "vaddps 544(%[cp]), %%ymm1, %%ymm8\n\t"
                "vaddps 32(%[dp]), %%ymm8, %%ymm9\n\t"
                "vmovups 544(%[dp]), %%ymm10\n\t"
                "vmovups %%ymm9, 32(%[dp])\n\t"
                "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
                "vmovups %%ymm11, 544(%[dp])\n\t"
                "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
                "vaddps 32(%[cp]), %%ymm10, %%ymm11\n\t"
                "vmovups %%ymm11, 544(%[cp])\n\t"
                "addq %[ldc], %[cp]\n\t"
                "addq %[ldc], %[dp]\n\t"
                "vmovups %%ymm2, 512(%[sp])\n\t"
                "vaddps 512(%[cp]), %%ymm2, %%ymm8\n\t"
                "vaddps 0(%[dp]), %%ymm8, %%ymm9\n\t"
                "vmovups 512(%[dp]), %%ymm10\n\t"
                "vmovups %%ymm9, 0(%[dp])\n\t"
                "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
                "vmovups %%ymm11, 512(%[dp])\n\t"
                "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
                "vaddps 0(%[cp]), %%ymm10, %%ymm11\n\t"
                "vmovups %%ymm11, 512(%[cp])\n\t"
                "vmovups %%ymm3, 544(%[sp])\n\t"
                "vaddps 544(%[cp]), %%ymm3, %%ymm8\n\t"
                "vaddps 32(%[dp]), %%ymm8, %%ymm9\n\t"
                "vmovups 544(%[dp]), %%ymm10\n\t"
                "vmovups %%ymm9, 32(%[dp])\n\t"
                "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
                "vmovups %%ymm11, 544(%[dp])\n\t"
                "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
                "vaddps 32(%[cp]), %%ymm10, %%ymm11\n\t"
                "vmovups %%ymm11, 544(%[cp])\n\t"
                "addq %[ldc], %[cp]\n\t"
                "addq %[ldc], %[dp]\n\t"
                "vmovups %%ymm4, 1024(%[sp])\n\t"
                "vaddps 512(%[cp]), %%ymm4, %%ymm8\n\t"
                "vaddps 0(%[dp]), %%ymm8, %%ymm9\n\t"
                "vmovups 512(%[dp]), %%ymm10\n\t"
                "vmovups %%ymm9, 0(%[dp])\n\t"
                "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
                "vmovups %%ymm11, 512(%[dp])\n\t"
                "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
                "vaddps 0(%[cp]), %%ymm10, %%ymm11\n\t"
                "vmovups %%ymm11, 512(%[cp])\n\t"
                "vmovups %%ymm5, 1056(%[sp])\n\t"
                "vaddps 544(%[cp]), %%ymm5, %%ymm8\n\t"
                "vaddps 32(%[dp]), %%ymm8, %%ymm9\n\t"
                "vmovups 544(%[dp]), %%ymm10\n\t"
                "vmovups %%ymm9, 32(%[dp])\n\t"
                "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
                "vmovups %%ymm11, 544(%[dp])\n\t"
                "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
                "vaddps 32(%[cp]), %%ymm10, %%ymm11\n\t"
                "vmovups %%ymm11, 544(%[cp])\n\t"
                "addq %[ldc], %[cp]\n\t"
                "addq %[ldc], %[dp]\n\t"
                "vmovups %%ymm6, 1536(%[sp])\n\t"
                "vaddps 512(%[cp]), %%ymm6, %%ymm8\n\t"
                "vaddps 0(%[dp]), %%ymm8, %%ymm9\n\t"
                "vmovups 512(%[dp]), %%ymm10\n\t"
                "vmovups %%ymm9, 0(%[dp])\n\t"
                "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
                "vmovups %%ymm11, 512(%[dp])\n\t"
                "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
                "vaddps 0(%[cp]), %%ymm10, %%ymm11\n\t"
                "vmovups %%ymm11, 512(%[cp])\n\t"
                "vmovups %%ymm7, 1568(%[sp])\n\t"
                "vaddps 544(%[cp]), %%ymm7, %%ymm8\n\t"
                "vaddps 32(%[dp]), %%ymm8, %%ymm9\n\t"
                "vmovups 544(%[dp]), %%ymm10\n\t"
                "vmovups %%ymm9, 32(%[dp])\n\t"
                "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
                "vmovups %%ymm11, 544(%[dp])\n\t"
                "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
                "vaddps 32(%[cp]), %%ymm10, %%ymm11\n\t"
                "vmovups %%ymm11, 544(%[cp])\n\t"

                 : [dp] "+&r"(dp), [a] "+&r"(a), [bp] "+&r"(bp), [cp] "+&r"(cp), [gcnt] "+&r"(gcnt)
                : [sp] "r"(sp), [ldc] "r"(ldc_b), [xp] "r"(xp), [ne] "r"(ne)
                : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
                  "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
            );
        }
    }
}

static __attribute__((noinline)) void run_bp_128_sub(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,
    const float * restrict xi, const float * restrict neg_eta)
{
    long ldc_b = (long)ldc * 4;
    for (int jb = 0; jb < 8; ++jb) {
        const float *bp_col = Bp + jb * BP_STRIDE;
        const float *ne = neg_eta + jb * 16;
        float *Ccol = C + jb * 16;
        #pragma GCC unroll 1
        for (int i = 0; i < 128; i += 4) {
            const float *a = A128 + i * 128;
            const float *bp = bp_col + 32;
            const float *xp = xi + i;
            float *cp = Ccol + (size_t)i * ldc;
            ptrdiff_t gcnt = 10;
            __asm__ __volatile__ (
                MIX128_CORE
                "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t"
                "vsubps %%ymm0, %%ymm8, %%ymm0\n\t" "vsubps %%ymm1, %%ymm9, %%ymm1\n\t"
                "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
                "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t"
                "vsubps %%ymm2, %%ymm8, %%ymm2\n\t" "vsubps %%ymm3, %%ymm9, %%ymm3\n\t"
                "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
                "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t"
                "vsubps %%ymm4, %%ymm8, %%ymm4\n\t" "vsubps %%ymm5, %%ymm9, %%ymm5\n\t"
                "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
                "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t"
                "vsubps %%ymm6, %%ymm8, %%ymm6\n\t" "vsubps %%ymm7, %%ymm9, %%ymm7\n\t"
                "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t"
                : [a] "+r"(a), [bp] "+r"(bp), [cp] "+r"(cp), [gcnt] "+r"(gcnt)
                : [ldc] "r"(ldc_b), [xp] "r"(xp), [ne] "r"(ne)
                : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
                  "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
            );
        }
    }
}

static __attribute__((noinline)) void run_bp_128_addx(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,
    const float * restrict xi, const float * restrict neg_eta, const float * restrict X128)
{
    long ldc_b = (long)ldc * 4;
    for (int jb = 0; jb < 8; ++jb) {
        const float *bp_col = Bp + jb * BP_STRIDE;
        const float *ne = neg_eta + jb * 16;
        float *Ccol = C + jb * 16;
        const float *Xcol = X128 + jb * 16;
        #pragma GCC unroll 1
        for (int i = 0; i < 128; i += 4) {
            const float *a = A128 + i * 128;
            const float *bp = bp_col + 32;
            const float *xp = xi + i;
            float *cp = Ccol + (size_t)i * ldc;
            const float *xsrc = Xcol + i * 128;
            ptrdiff_t gcnt = 10;
            __asm__ __volatile__ (
                MIX128_CORE
                "vaddps    0(%[x]), %%ymm0, %%ymm0\n\t" "vaddps   32(%[x]), %%ymm1, %%ymm1\n\t"
                "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
                "vaddps  512(%[x]), %%ymm2, %%ymm2\n\t" "vaddps  544(%[x]), %%ymm3, %%ymm3\n\t"
                "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
                "vaddps 1024(%[x]), %%ymm4, %%ymm4\n\t" "vaddps 1056(%[x]), %%ymm5, %%ymm5\n\t"
                "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
                "vaddps 1536(%[x]), %%ymm6, %%ymm6\n\t" "vaddps 1568(%[x]), %%ymm7, %%ymm7\n\t"
                "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t"
                : [a] "+r"(a), [bp] "+r"(bp), [cp] "+r"(cp), [gcnt] "+r"(gcnt)
                : [ldc] "r"(ldc_b), [xp] "r"(xp), [ne] "r"(ne), [x] "r"(xsrc)
                : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
                  "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
            );
        }
    }
}

#undef STD128_K
#undef TRK128_ROW
#undef TRK128_PAIR
#undef MIX128_CORE

#define W6 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f
static const float W128[128] __attribute__((aligned(64))) = {
    W6, W6, W6, W6, W6, W6, W6,
    W6, W6, W6, W6, W6, W6, W6,
    W6, W6, W6, W6, W6, W6, W6,
    0.0f, 0.0f
};
#undef W6

static inline __m256 shift1_256(__m256 lo, __m256 hi) {
    __m256 mid = _mm256_permute2f128_ps(lo, hi, 0x21);
    return _mm256_castsi256_ps(_mm256_alignr_epi8(_mm256_castps_si256(mid), _mm256_castps_si256(lo), 4));
}

static inline float hsum256_w6(__m256 acc, __m256 t) {
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    h = _mm_add_ss(h, _mm_movehdup_ps(h));
    // tail t has [k120..k127]: we need t[1]*t[2] + t[4]*t[5]
    __m128 lo = _mm256_castps256_ps128(t);
    __m128 hi = _mm256_extractf128_ps(t, 1);
    float a1 = _mm_cvtss_f32(_mm_shuffle_ps(lo, lo, 1));
    float a2 = _mm_cvtss_f32(_mm_shuffle_ps(lo, lo, 2));
    float b0 = _mm_cvtss_f32(hi);
    float b1 = _mm_cvtss_f32(_mm_shuffle_ps(hi, hi, 1));
    return _mm_cvtss_f32(h) + a1 * a2 + b0 * b1;
}

static __attribute__((noinline)) void copy_A_128_xi(const float * restrict A, int lda, float * restrict dst, float * restrict xi) {
    for (int i = 0; i < 128; ++i) {
        const float *s = A + (size_t)i * lda;
        float *d = dst + (size_t)i * 128;
        __m256 acc = _mm256_setzero_ps();
        __m256 cur = _mm256_loadu_ps(s);
        _mm256_store_ps(d, cur);
        for (int k = 0; k < 120; k += 8) {
            __m256 nxt = _mm256_loadu_ps(s + k + 8);
            _mm256_store_ps(d + k + 8, nxt);
            acc = _mm256_fmadd_ps(_mm256_mul_ps(cur, shift1_256(cur, nxt)), _mm256_load_ps(W128 + k), acc);
            cur = nxt;
        }
        xi[i] = hsum256_w6(acc, cur);
    }
}

static __attribute__((noinline)) void mat_add_128_xi(const float *X, int ldx, const float *Y, int ldy, float *dst, float * restrict xi) {
    for (int i = 0; i < 128; ++i) {
        const float *x = X + (size_t)i * ldx, *y = Y + (size_t)i * ldy;
        float *d = dst + (size_t)i * 128;
        __m256 acc = _mm256_setzero_ps();
        __m256 cur = _mm256_add_ps(_mm256_loadu_ps(x), _mm256_loadu_ps(y));
        _mm256_store_ps(d, cur);
        for (int k = 0; k < 120; k += 8) {
            __m256 nxt = _mm256_add_ps(_mm256_loadu_ps(x + k + 8), _mm256_loadu_ps(y + k + 8));
            _mm256_store_ps(d + k + 8, nxt);
            acc = _mm256_fmadd_ps(_mm256_mul_ps(cur, shift1_256(cur, nxt)), _mm256_load_ps(W128 + k), acc);
            cur = nxt;
        }
        xi[i] = hsum256_w6(acc, cur);
    }
}

static __attribute__((noinline)) void mat_sub_128_xi(const float *X, int ldx, const float *Y, int ldy, float *dst, float * restrict xi) {
    for (int i = 0; i < 128; ++i) {
        const float *x = X + (size_t)i * ldx, *y = Y + (size_t)i * ldy;
        float *d = dst + (size_t)i * 128;
        __m256 acc = _mm256_setzero_ps();
        __m256 cur = _mm256_sub_ps(_mm256_loadu_ps(x), _mm256_loadu_ps(y));
        _mm256_store_ps(d, cur);
        for (int k = 0; k < 120; k += 8) {
            __m256 nxt = _mm256_sub_ps(_mm256_loadu_ps(x + k + 8), _mm256_loadu_ps(y + k + 8));
            _mm256_store_ps(d + k + 8, nxt);
            acc = _mm256_fmadd_ps(_mm256_mul_ps(cur, shift1_256(cur, nxt)), _mm256_load_ps(W128 + k), acc);
            cur = nxt;
        }
        xi[i] = hsum256_w6(acc, cur);
    }
}

static __attribute__((noinline)) void pack_B_128_eta(const float * restrict B, int ldb, float * restrict Bp, float * restrict neg_eta) {
    __m256 z = _mm256_setzero_ps();
    const ptrdiff_t ld1 = ldb, ld2 = 2*ld1, ld3 = 3*ld1, ld4 = 4*ld1, ld5 = 5*ld1, ld6 = 6*ld1;
    for (int jb = 0; jb < 8; ++jb) {
        const float *b = B + jb * 16;
        float *dst = Bp + jb * BP_STRIDE;
        __m256 e0 = z, e1 = z;
        for (int g = 0; g < 21; ++g) {
            _mm256_store_ps(dst +  0, _mm256_loadu_ps(b + 0));
            _mm256_store_ps(dst +  8, _mm256_loadu_ps(b + 8));
            __m256 u0 = _mm256_loadu_ps(b + ld1 + 0), u1 = _mm256_loadu_ps(b + ld1 + 8);
            __m256 v0 = _mm256_loadu_ps(b + ld2 + 0), v1 = _mm256_loadu_ps(b + ld2 + 8);
            _mm256_store_ps(dst + 16, u0); _mm256_store_ps(dst + 24, u1);
            _mm256_store_ps(dst + 32, v0); _mm256_store_ps(dst + 40, v1);
            e0 = _mm256_fmadd_ps(u0, v0, e0); e1 = _mm256_fmadd_ps(u1, v1, e1);
            _mm256_store_ps(dst + 48, _mm256_loadu_ps(b + ld3 + 0));
            _mm256_store_ps(dst + 56, _mm256_loadu_ps(b + ld3 + 8));
            u0 = _mm256_loadu_ps(b + ld4 + 0); u1 = _mm256_loadu_ps(b + ld4 + 8);
            v0 = _mm256_loadu_ps(b + ld5 + 0); v1 = _mm256_loadu_ps(b + ld5 + 8);
            _mm256_store_ps(dst + 64, u0); _mm256_store_ps(dst + 72, u1);
            _mm256_store_ps(dst + 80, v0); _mm256_store_ps(dst + 88, v1);
            e0 = _mm256_fmadd_ps(u0, v0, e0); e1 = _mm256_fmadd_ps(u1, v1, e1);
            b += ld6; dst += 96;
        }
        _mm256_store_ps(dst +  0, _mm256_loadu_ps(b + 0));
        _mm256_store_ps(dst +  8, _mm256_loadu_ps(b + 8));
        _mm256_store_ps(dst + 16, _mm256_loadu_ps(b + ld1 + 0));
        _mm256_store_ps(dst + 24, _mm256_loadu_ps(b + ld1 + 8));
        _mm256_store_ps(neg_eta + jb * 16 + 0, _mm256_sub_ps(z, e0));
        _mm256_store_ps(neg_eta + jb * 16 + 8, _mm256_sub_ps(z, e1));
    }
}

static __attribute__((noinline)) void sub_packB_128_eta(
    const float * restrict X, int ldx, const float * restrict Y, int ldy,
    float * restrict Bp, float * restrict neg_eta)
{
    __m256 z = _mm256_setzero_ps();
    const ptrdiff_t lx1 = ldx, lx2 = 2*lx1, lx3 = 3*lx1, lx4 = 4*lx1, lx5 = 5*lx1, lx6 = 6*lx1;
    const ptrdiff_t ly1 = ldy, ly2 = 2*ly1, ly3 = 3*ly1, ly4 = 4*ly1, ly5 = 5*ly1, ly6 = 6*ly1;
    for (int jb = 0; jb < 8; ++jb) {
        const float *x = X + jb * 16, *y = Y + jb * 16;
        float *dst = Bp + jb * BP_STRIDE;
        __m256 e0 = z, e1 = z;
        for (int g = 0; g < 21; ++g) {
            _mm256_store_ps(dst +  0, _mm256_sub_ps(_mm256_loadu_ps(x + 0), _mm256_loadu_ps(y + 0)));
            _mm256_store_ps(dst +  8, _mm256_sub_ps(_mm256_loadu_ps(x + 8), _mm256_loadu_ps(y + 8)));
            __m256 u0 = _mm256_sub_ps(_mm256_loadu_ps(x + lx1 + 0), _mm256_loadu_ps(y + ly1 + 0));
            __m256 u1 = _mm256_sub_ps(_mm256_loadu_ps(x + lx1 + 8), _mm256_loadu_ps(y + ly1 + 8));
            __m256 v0 = _mm256_sub_ps(_mm256_loadu_ps(x + lx2 + 0), _mm256_loadu_ps(y + ly2 + 0));
            __m256 v1 = _mm256_sub_ps(_mm256_loadu_ps(x + lx2 + 8), _mm256_loadu_ps(y + ly2 + 8));
            _mm256_store_ps(dst + 16, u0); _mm256_store_ps(dst + 24, u1);
            _mm256_store_ps(dst + 32, v0); _mm256_store_ps(dst + 40, v1);
            e0 = _mm256_fmadd_ps(u0, v0, e0); e1 = _mm256_fmadd_ps(u1, v1, e1);
            _mm256_store_ps(dst + 48, _mm256_sub_ps(_mm256_loadu_ps(x + lx3 + 0), _mm256_loadu_ps(y + ly3 + 0)));
            _mm256_store_ps(dst + 56, _mm256_sub_ps(_mm256_loadu_ps(x + lx3 + 8), _mm256_loadu_ps(y + ly3 + 8)));
            u0 = _mm256_sub_ps(_mm256_loadu_ps(x + lx4 + 0), _mm256_loadu_ps(y + ly4 + 0));
            u1 = _mm256_sub_ps(_mm256_loadu_ps(x + lx4 + 8), _mm256_loadu_ps(y + ly4 + 8));
            v0 = _mm256_sub_ps(_mm256_loadu_ps(x + lx5 + 0), _mm256_loadu_ps(y + ly5 + 0));
            v1 = _mm256_sub_ps(_mm256_loadu_ps(x + lx5 + 8), _mm256_loadu_ps(y + ly5 + 8));
            _mm256_store_ps(dst + 64, u0); _mm256_store_ps(dst + 72, u1);
            _mm256_store_ps(dst + 80, v0); _mm256_store_ps(dst + 88, v1);
            e0 = _mm256_fmadd_ps(u0, v0, e0); e1 = _mm256_fmadd_ps(u1, v1, e1);
            x += lx6; y += ly6; dst += 96;
        }
        _mm256_store_ps(dst +  0, _mm256_sub_ps(_mm256_loadu_ps(x + 0), _mm256_loadu_ps(y + 0)));
        _mm256_store_ps(dst +  8, _mm256_sub_ps(_mm256_loadu_ps(x + 8), _mm256_loadu_ps(y + 8)));
        _mm256_store_ps(dst + 16, _mm256_sub_ps(_mm256_loadu_ps(x + lx1 + 0), _mm256_loadu_ps(y + ly1 + 0)));
        _mm256_store_ps(dst + 24, _mm256_sub_ps(_mm256_loadu_ps(x + lx1 + 8), _mm256_loadu_ps(y + ly1 + 8)));
        _mm256_store_ps(neg_eta + jb * 16 + 0, _mm256_sub_ps(z, e0));
        _mm256_store_ps(neg_eta + jb * 16 + 8, _mm256_sub_ps(z, e1));
    }
}

static __attribute__((noinline)) void sub_row_minus_packed_128_eta(
    const float * restrict X, int ldx, float * restrict Bp, float * restrict neg_eta)
{
    __m256 z = _mm256_setzero_ps();
    const ptrdiff_t lx1 = ldx, lx2 = 2*lx1, lx3 = 3*lx1, lx4 = 4*lx1, lx5 = 5*lx1, lx6 = 6*lx1;
    for (int jb = 0; jb < 8; ++jb) {
        const float *x = X + jb * 16;
        float *dst = Bp + jb * BP_STRIDE;
        __m256 e0 = z, e1 = z;
        for (int g = 0; g < 21; ++g) {
            _mm256_store_ps(dst +  0, _mm256_sub_ps(_mm256_loadu_ps(x + 0), _mm256_load_ps(dst +  0)));
            _mm256_store_ps(dst +  8, _mm256_sub_ps(_mm256_loadu_ps(x + 8), _mm256_load_ps(dst +  8)));
            __m256 u0 = _mm256_sub_ps(_mm256_loadu_ps(x + lx1 + 0), _mm256_load_ps(dst + 16));
            __m256 u1 = _mm256_sub_ps(_mm256_loadu_ps(x + lx1 + 8), _mm256_load_ps(dst + 24));
            __m256 v0 = _mm256_sub_ps(_mm256_loadu_ps(x + lx2 + 0), _mm256_load_ps(dst + 32));
            __m256 v1 = _mm256_sub_ps(_mm256_loadu_ps(x + lx2 + 8), _mm256_load_ps(dst + 40));
            _mm256_store_ps(dst + 16, u0); _mm256_store_ps(dst + 24, u1);
            _mm256_store_ps(dst + 32, v0); _mm256_store_ps(dst + 40, v1);
            e0 = _mm256_fmadd_ps(u0, v0, e0); e1 = _mm256_fmadd_ps(u1, v1, e1);
            _mm256_store_ps(dst + 48, _mm256_sub_ps(_mm256_loadu_ps(x + lx3 + 0), _mm256_load_ps(dst + 48)));
            _mm256_store_ps(dst + 56, _mm256_sub_ps(_mm256_loadu_ps(x + lx3 + 8), _mm256_load_ps(dst + 56)));
            u0 = _mm256_sub_ps(_mm256_loadu_ps(x + lx4 + 0), _mm256_load_ps(dst + 64));
            u1 = _mm256_sub_ps(_mm256_loadu_ps(x + lx4 + 8), _mm256_load_ps(dst + 72));
            v0 = _mm256_sub_ps(_mm256_loadu_ps(x + lx5 + 0), _mm256_load_ps(dst + 80));
            v1 = _mm256_sub_ps(_mm256_loadu_ps(x + lx5 + 8), _mm256_load_ps(dst + 88));
            _mm256_store_ps(dst + 64, u0); _mm256_store_ps(dst + 72, u1);
            _mm256_store_ps(dst + 80, v0); _mm256_store_ps(dst + 88, v1);
            e0 = _mm256_fmadd_ps(u0, v0, e0); e1 = _mm256_fmadd_ps(u1, v1, e1);
            x += lx6; dst += 96;
        }
        _mm256_store_ps(dst +  0, _mm256_sub_ps(_mm256_loadu_ps(x + 0), _mm256_load_ps(dst +  0)));
        _mm256_store_ps(dst +  8, _mm256_sub_ps(_mm256_loadu_ps(x + 8), _mm256_load_ps(dst +  8)));
        _mm256_store_ps(dst + 16, _mm256_sub_ps(_mm256_loadu_ps(x + lx1 + 0), _mm256_load_ps(dst + 16)));
        _mm256_store_ps(dst + 24, _mm256_sub_ps(_mm256_loadu_ps(x + lx1 + 8), _mm256_load_ps(dst + 24)));
        _mm256_store_ps(neg_eta + jb * 16 + 0, _mm256_sub_ps(z, e0));
        _mm256_store_ps(neg_eta + jb * 16 + 8, _mm256_sub_ps(z, e1));
    }
}

static __attribute__((noinline)) void sub_packed_minus_row_128_eta(
    float * restrict Bp, const float * restrict Y, int ldy, float * restrict neg_eta)
{
    __m256 z = _mm256_setzero_ps();
    const ptrdiff_t ly1 = ldy, ly2 = 2*ly1, ly3 = 3*ly1, ly4 = 4*ly1, ly5 = 5*ly1, ly6 = 6*ly1;
    for (int jb = 0; jb < 8; ++jb) {
        const float *y = Y + jb * 16;
        float *dst = Bp + jb * BP_STRIDE;
        __m256 e0 = z, e1 = z;
        for (int g = 0; g < 21; ++g) {
            _mm256_store_ps(dst +  0, _mm256_sub_ps(_mm256_load_ps(dst +  0), _mm256_loadu_ps(y + 0)));
            _mm256_store_ps(dst +  8, _mm256_sub_ps(_mm256_load_ps(dst +  8), _mm256_loadu_ps(y + 8)));
            __m256 u0 = _mm256_sub_ps(_mm256_load_ps(dst + 16), _mm256_loadu_ps(y + ly1 + 0));
            __m256 u1 = _mm256_sub_ps(_mm256_load_ps(dst + 24), _mm256_loadu_ps(y + ly1 + 8));
            __m256 v0 = _mm256_sub_ps(_mm256_load_ps(dst + 32), _mm256_loadu_ps(y + ly2 + 0));
            __m256 v1 = _mm256_sub_ps(_mm256_load_ps(dst + 40), _mm256_loadu_ps(y + ly2 + 8));
            _mm256_store_ps(dst + 16, u0); _mm256_store_ps(dst + 24, u1);
            _mm256_store_ps(dst + 32, v0); _mm256_store_ps(dst + 40, v1);
            e0 = _mm256_fmadd_ps(u0, v0, e0); e1 = _mm256_fmadd_ps(u1, v1, e1);
            _mm256_store_ps(dst + 48, _mm256_sub_ps(_mm256_load_ps(dst + 48), _mm256_loadu_ps(y + ly3 + 0)));
            _mm256_store_ps(dst + 56, _mm256_sub_ps(_mm256_load_ps(dst + 56), _mm256_loadu_ps(y + ly3 + 8)));
            u0 = _mm256_sub_ps(_mm256_load_ps(dst + 64), _mm256_loadu_ps(y + ly4 + 0));
            u1 = _mm256_sub_ps(_mm256_load_ps(dst + 72), _mm256_loadu_ps(y + ly4 + 8));
            v0 = _mm256_sub_ps(_mm256_load_ps(dst + 80), _mm256_loadu_ps(y + ly5 + 0));
            v1 = _mm256_sub_ps(_mm256_load_ps(dst + 88), _mm256_loadu_ps(y + ly5 + 8));
            _mm256_store_ps(dst + 64, u0); _mm256_store_ps(dst + 72, u1);
            _mm256_store_ps(dst + 80, v0); _mm256_store_ps(dst + 88, v1);
            e0 = _mm256_fmadd_ps(u0, v0, e0); e1 = _mm256_fmadd_ps(u1, v1, e1);
            y += ly6; dst += 96;
        }
        _mm256_store_ps(dst +  0, _mm256_sub_ps(_mm256_load_ps(dst +  0), _mm256_loadu_ps(y + 0)));
        _mm256_store_ps(dst +  8, _mm256_sub_ps(_mm256_load_ps(dst +  8), _mm256_loadu_ps(y + 8)));
        _mm256_store_ps(dst + 16, _mm256_sub_ps(_mm256_load_ps(dst + 16), _mm256_loadu_ps(y + ly1 + 0)));
        _mm256_store_ps(dst + 24, _mm256_sub_ps(_mm256_load_ps(dst + 24), _mm256_loadu_ps(y + ly1 + 8)));
        _mm256_store_ps(neg_eta + jb * 16 + 0, _mm256_sub_ps(z, e0));
        _mm256_store_ps(neg_eta + jb * 16 + 8, _mm256_sub_ps(z, e1));
    }
}

static __attribute__((noinline)) void mat_add_256(const float *X, int ldx, const float *Y, int ldy, float *Z, int ldz) {
    for (int i = 0; i < 256; ++i) {
        const float *x = X + (size_t)i * ldx, *y = Y + (size_t)i * ldy;
        float *z = Z + (size_t)i * ldz;
        for (int j = 0; j < 256; j += 16) {
            _mm256_storeu_ps(z + j,     _mm256_add_ps(_mm256_loadu_ps(x + j),     _mm256_loadu_ps(y + j)));
            _mm256_storeu_ps(z + j + 8, _mm256_add_ps(_mm256_loadu_ps(x + j + 8), _mm256_loadu_ps(y + j + 8)));
        }
    }
}

static __attribute__((noinline)) void mat_sub_256(const float *X, int ldx, const float *Y, int ldy, float *Z, int ldz) {
    for (int i = 0; i < 256; ++i) {
        const float *x = X + (size_t)i * ldx, *y = Y + (size_t)i * ldy;
        float *z = Z + (size_t)i * ldz;
        for (int j = 0; j < 256; j += 16) {
            _mm256_storeu_ps(z + j,     _mm256_sub_ps(_mm256_loadu_ps(x + j),     _mm256_loadu_ps(y + j)));
            _mm256_storeu_ps(z + j + 8, _mm256_sub_ps(_mm256_loadu_ps(x + j + 8), _mm256_loadu_ps(y + j + 8)));
        }
    }
}

static __attribute__((noinline)) void strassen_256(
    const float * restrict A, int lda, const float * restrict B, int ldb, float * restrict C, int ldc)
{
    const float *A11 = A, *A12 = A + 128, *A21 = A + (size_t)128 * lda, *A22 = A21 + 128;
    const float *B11 = B, *B12 = B + 128, *B21 = B + (size_t)128 * ldb, *B22 = B21 + 128;
    float *C11 = C, *C12 = C + 128, *C21 = C + (size_t)128 * ldc, *C22 = C21 + 128;

    mat_sub_128_xi(A11, lda, A21, lda, ws.Xb1, ws.xi);
    sub_packB_128_eta(B22, ldb, B12, ldb, ws.Yb1, ws.neg_eta);
    run_bp_128_store(ws.Xb1, ws.Yb1, C21, ldc, ws.xi, ws.neg_eta);

    mat_add_128_xi(A21, lda, A22, lda, ws.Xb1, ws.xi);
    sub_packB_128_eta(B12, ldb, B11, ldb, ws.Yb1, ws.neg_eta);
    run_bp_128_store(ws.Xb1, ws.Yb1, C22, ldc, ws.xi, ws.neg_eta);

    mat_sub_128_xi(ws.Xb1, 128, A11, lda, ws.Xb1, ws.xi);
    sub_row_minus_packed_128_eta(B22, ldb, ws.Yb1, ws.neg_eta);
    run_bp_128_store(ws.Xb1, ws.Yb1, C12, ldc, ws.xi, ws.neg_eta);

    mat_sub_128_xi(A12, lda, ws.Xb1, 128, ws.Xb1, ws.xi);
    pack_B_128_eta(B22, ldb, ws.Bp128, ws.neg_eta);
    run_bp_128_store(ws.Xb1, ws.Bp128, C11, ldc, ws.xi, ws.neg_eta);

    copy_A_128_xi(A11, lda, ws.Acopy, ws.xi);
    pack_B_128_eta(B11, ldb, ws.Bp128, ws.neg_eta);
    recover_tiles_128(ws.Acopy, ws.Bp128, C,ldc,ws.Xb1,ws.xi,ws.neg_eta);

    copy_A_128_xi(A22, lda, ws.Acopy, ws.xi);
    sub_packed_minus_row_128_eta(ws.Yb1, B21, ldb, ws.neg_eta);
    run_bp_128_sub(ws.Acopy, ws.Yb1, C21, ldc, ws.xi, ws.neg_eta);

    copy_A_128_xi(A12, lda, ws.Acopy, ws.xi);
    pack_B_128_eta(B21, ldb, ws.Bp128, ws.neg_eta);
    run_bp_128_addx(ws.Acopy, ws.Bp128, C11, ldc, ws.xi, ws.neg_eta, ws.Xb1);
}


#endif
void challenge_gemm(const float *restrict a,const float *restrict b,float *restrict c,int m,int n,int k){
#if defined(__AVX2__) && defined(__FMA__)
    if (m==256 && n==256 && k==256){ strassen_256(a,256,b,256,c,256); return; }
#endif
    gemm_fallback(a,b,c,m,n,k);
}
