/* Adapted from kosters, AutoPrize entry 472: https://autoprize.org/api/submission?id=472
   Forms parent transforms directly in the leaf kernel’s native data order; unmodified outer quadrants are read directly. */
/* Adapted from rpinho, AutoPrize entry 451: https://autoprize.org/api/submission?id=451
   Keeps leaf operands and their Winograd corrections in kernel-native order through both levels of the recursion. */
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
    "vbroadcastss " #oa "(%[as]),      %%ymm12\n\t" \
    "vbroadcastss " #oa "+512(%[as]),  %%ymm13\n\t" \
    "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss " #oa "+1024(%[as]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss " #oa "+1536(%[as]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t" \
    "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"

#define TRK128_ROW(ro, oa, c0, c1) \
    "vbroadcastss " #ro "+" #oa "(%[at]),   %%ymm12\n\t" \
    "vbroadcastss " #ro "+" #oa "+4(%[at]), %%ymm13\n\t" \
    "vaddps %%ymm10, %%ymm12, %%ymm14\n\t" \
    "vaddps %%ymm8,  %%ymm13, %%ymm15\n\t" \
    "vaddps %%ymm11, %%ymm12, %%ymm12\n\t" \
    "vaddps %%ymm9,  %%ymm13, %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%" c0 "\n\t" \
    "vfmadd231ps %%ymm13, %%ymm12, %%" c1 "\n\t"

#define BOTH128(sa, so, pa, po) \
    "vmovaps " #so "(%[bp]),    %%ymm8\n\t" \
    "vmovaps " #so "+32(%[bp]), %%ymm9\n\t" \
    "vbroadcastss " #sa "(%[as]),      %%ymm12\n\t" \
    "vbroadcastss " #sa "+512(%[as]),  %%ymm13\n\t" \
    "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss " #sa "+1024(%[as]), %%ymm14\n\t" \
    "vmovaps " #po "+64(%[bp]), %%ymm10\n\t" \
    "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss " #sa "+1536(%[as]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t" \
    "vmovaps " #po "+96(%[bp]), %%ymm11\n\t" \
    "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t" \
    "vmovaps " #po "(%[bp]),    %%ymm8\n\t" \
    "vmovaps " #po "+32(%[bp]), %%ymm9\n\t" \
    TRK128_ROW(   0, pa, "ymm0", "ymm1") \
    TRK128_ROW( 512, pa, "ymm2", "ymm3") \
    TRK128_ROW(1024, pa, "ymm4", "ymm5") \
    TRK128_ROW(1536, pa, "ymm6", "ymm7")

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
    "movq $14, %[gcnt]\n\t" \
    ".p2align 5\n\t" \
    "1:\n\t" \
    STD128_K(0, -128) \
    BOTH128(4, -64, 0, 0) \
    "addq $256, %[bp]\n\t" \
    STD128_K(8, -128) \
    BOTH128(12, -64, 8, 0) \
    STD128_K(16, 128) \
    "addq $16,  %[at]\n\t" \
    "addq $20,  %[as]\n\t" \
    "addq $320, %[bp]\n\t" \
    "decq %[gcnt]\n\t" \
    "jnz 1b\n\t" \
    STD128_K(0, -128) \
    STD128_K(4,  -64)

static __attribute__((noinline)) void run_bp_128_store(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,
    const float * restrict xi, const float * restrict neg_eta)
{
    long ldc_b = (long)ldc * 4;
    for (int jb = 0; jb < 8; ++jb) {
        const float *at = A128, *as = A128 + 56;
        const float *bp = Bp + jb * BP_STRIDE + 32;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        ptrdiff_t icnt = 32, gcnt = 0;
        __asm__ __volatile__ (
            ".p2align 5\n\t" "2:\n\t"
            MIX128_CORE
            "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "addq $1824, %[at]\n\t" "addq $1768, %[as]\n\t" "subq $8064, %[bp]\n\t" "addq $16, %[xp]\n\t"
            "decq %[icnt]\n\t" "jnz 2b\n\t"
            : [at] "+&r"(at), [as] "+&r"(as), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
            : [ldc] "r"(ldc_b), [ne] "r"(ne)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
        );
    }
}

static __attribute__((noinline)) void run_bp_128_sub(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,
    const float * restrict xi, const float * restrict neg_eta)
{
    long ldc_b = (long)ldc * 4;
    for (int jb = 0; jb < 8; ++jb) {
        const float *at = A128, *as = A128 + 56;
        const float *bp = Bp + jb * BP_STRIDE + 32;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        ptrdiff_t icnt = 32, gcnt = 0;
        __asm__ __volatile__ (
            ".p2align 5\n\t" "2:\n\t"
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
            "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "addq $1824, %[at]\n\t" "addq $1768, %[as]\n\t" "subq $8064, %[bp]\n\t" "addq $16, %[xp]\n\t"
            "decq %[icnt]\n\t" "jnz 2b\n\t"
            : [at] "+&r"(at), [as] "+&r"(as), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
            : [ldc] "r"(ldc_b), [ne] "r"(ne)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
        );
    }
}

static __attribute__((noinline)) void run_bp_128_addx(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,
    const float * restrict xi, const float * restrict neg_eta, const float * restrict X128)
{
    long ldc_b = (long)ldc * 4;
    for (int jb = 0; jb < 8; ++jb) {
        const float *at = A128, *as = A128 + 56;
        const float *bp = Bp + jb * BP_STRIDE + 32;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        const float *xsrc = X128 + jb * 16;
        ptrdiff_t icnt = 32, gcnt = 0;
        __asm__ __volatile__ (
            ".p2align 5\n\t" "2:\n\t"
            MIX128_CORE
            "vaddps    0(%[x]), %%ymm0, %%ymm0\n\t" "vaddps   32(%[x]), %%ymm1, %%ymm1\n\t"
            "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vaddps  512(%[x]), %%ymm2, %%ymm2\n\t" "vaddps  544(%[x]), %%ymm3, %%ymm3\n\t"
            "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vaddps 1024(%[x]), %%ymm4, %%ymm4\n\t" "vaddps 1056(%[x]), %%ymm5, %%ymm5\n\t"
            "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vaddps 1536(%[x]), %%ymm6, %%ymm6\n\t" "vaddps 1568(%[x]), %%ymm7, %%ymm7\n\t"
            "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "addq $2048, %[x]\n\t"
            "addq $1824, %[at]\n\t" "addq $1768, %[as]\n\t" "subq $8064, %[bp]\n\t" "addq $16, %[xp]\n\t"
            "decq %[icnt]\n\t" "jnz 2b\n\t"
            : [at] "+&r"(at), [as] "+&r"(as), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [x] "+&r"(xsrc), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
            : [ldc] "r"(ldc_b), [ne] "r"(ne)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
        );
    }
}

#undef STD128_K
#undef TRK128_ROW
#undef BOTH128
#undef MIX128_CORE

static __attribute__((noinline)) void copy_A_128_xi(const float *x, int ldx, float *dst, float *xi) {
    for (int i = 0; i < 128; i += 4) {
        __m256 p01 = _mm256_setzero_ps(), p23 = p01;
        #pragma GCC unroll 1
        for (int k = 0; k < 56; k += 8) {
            __m256 v0 = _mm256_loadu_ps(x + (i + 0) * ldx + k); _mm256_store_ps(dst + (i + 0) * 128 + k, v0);
            __m256 v1 = _mm256_loadu_ps(x + (i + 1) * ldx + k); _mm256_store_ps(dst + (i + 1) * 128 + k, v1);
            __m256 v2 = _mm256_loadu_ps(x + (i + 2) * ldx + k); _mm256_store_ps(dst + (i + 2) * 128 + k, v2);
            __m256 v3 = _mm256_loadu_ps(x + (i + 3) * ldx + k); _mm256_store_ps(dst + (i + 3) * 128 + k, v3);
            p01 = _mm256_fmadd_ps(_mm256_shuffle_ps(v0, v1, 0x88), _mm256_shuffle_ps(v0, v1, 0xDD), p01);
            p23 = _mm256_fmadd_ps(_mm256_shuffle_ps(v2, v3, 0x88), _mm256_shuffle_ps(v2, v3, 0xDD), p23);
        }
        for (int r = 0; r < 4; ++r)
            for (int k = 56; k < 128; k += 8)
                _mm256_store_ps(dst + (i + r) * 128 + k, _mm256_loadu_ps(x + (i + r) * ldx + k));
        __m128 s01 = _mm_add_ps(_mm256_castps256_ps128(p01), _mm256_extractf128_ps(p01, 1));
        __m128 s23 = _mm_add_ps(_mm256_castps256_ps128(p23), _mm256_extractf128_ps(p23, 1));
        _mm_store_ps(xi + i, _mm_add_ps(_mm_shuffle_ps(s01, s23, 0x88), _mm_shuffle_ps(s01, s23, 0xDD)));
    }
}

static __attribute__((noinline)) void mat_add_128_xi(const float *x, int ldx, const float *y, int ldy, float *dst, float *xi) {
    for (int i = 0; i < 128; i += 4) {
        __m256 p01 = _mm256_setzero_ps(), p23 = p01;
        #pragma GCC unroll 1
        for (int k = 0; k < 56; k += 8) {
            __m256 v0 = _mm256_add_ps(_mm256_loadu_ps(x + (i + 0) * ldx + k), _mm256_loadu_ps(y + (i + 0) * ldy + k)); _mm256_store_ps(dst + (i + 0) * 128 + k, v0);
            __m256 v1 = _mm256_add_ps(_mm256_loadu_ps(x + (i + 1) * ldx + k), _mm256_loadu_ps(y + (i + 1) * ldy + k)); _mm256_store_ps(dst + (i + 1) * 128 + k, v1);
            __m256 v2 = _mm256_add_ps(_mm256_loadu_ps(x + (i + 2) * ldx + k), _mm256_loadu_ps(y + (i + 2) * ldy + k)); _mm256_store_ps(dst + (i + 2) * 128 + k, v2);
            __m256 v3 = _mm256_add_ps(_mm256_loadu_ps(x + (i + 3) * ldx + k), _mm256_loadu_ps(y + (i + 3) * ldy + k)); _mm256_store_ps(dst + (i + 3) * 128 + k, v3);
            p01 = _mm256_fmadd_ps(_mm256_shuffle_ps(v0, v1, 0x88), _mm256_shuffle_ps(v0, v1, 0xDD), p01);
            p23 = _mm256_fmadd_ps(_mm256_shuffle_ps(v2, v3, 0x88), _mm256_shuffle_ps(v2, v3, 0xDD), p23);
        }
        for (int r = 0; r < 4; ++r)
            for (int k = 56; k < 128; k += 8)
                _mm256_store_ps(dst + (i + r) * 128 + k, _mm256_add_ps(_mm256_loadu_ps(x + (i + r) * ldx + k), _mm256_loadu_ps(y + (i + r) * ldy + k)));
        __m128 s01 = _mm_add_ps(_mm256_castps256_ps128(p01), _mm256_extractf128_ps(p01, 1));
        __m128 s23 = _mm_add_ps(_mm256_castps256_ps128(p23), _mm256_extractf128_ps(p23, 1));
        _mm_store_ps(xi + i, _mm_add_ps(_mm_shuffle_ps(s01, s23, 0x88), _mm_shuffle_ps(s01, s23, 0xDD)));
    }
}

static __attribute__((noinline)) void mat_sub_128_xi(const float *x, int ldx, const float *y, int ldy, float *dst, float *xi) {
    for (int i = 0; i < 128; i += 4) {
        __m256 p01 = _mm256_setzero_ps(), p23 = p01;
        #pragma GCC unroll 1
        for (int k = 0; k < 56; k += 8) {
            __m256 v0 = _mm256_sub_ps(_mm256_loadu_ps(x + (i + 0) * ldx + k), _mm256_loadu_ps(y + (i + 0) * ldy + k)); _mm256_store_ps(dst + (i + 0) * 128 + k, v0);
            __m256 v1 = _mm256_sub_ps(_mm256_loadu_ps(x + (i + 1) * ldx + k), _mm256_loadu_ps(y + (i + 1) * ldy + k)); _mm256_store_ps(dst + (i + 1) * 128 + k, v1);
            __m256 v2 = _mm256_sub_ps(_mm256_loadu_ps(x + (i + 2) * ldx + k), _mm256_loadu_ps(y + (i + 2) * ldy + k)); _mm256_store_ps(dst + (i + 2) * 128 + k, v2);
            __m256 v3 = _mm256_sub_ps(_mm256_loadu_ps(x + (i + 3) * ldx + k), _mm256_loadu_ps(y + (i + 3) * ldy + k)); _mm256_store_ps(dst + (i + 3) * 128 + k, v3);
            p01 = _mm256_fmadd_ps(_mm256_shuffle_ps(v0, v1, 0x88), _mm256_shuffle_ps(v0, v1, 0xDD), p01);
            p23 = _mm256_fmadd_ps(_mm256_shuffle_ps(v2, v3, 0x88), _mm256_shuffle_ps(v2, v3, 0xDD), p23);
        }
        for (int r = 0; r < 4; ++r)
            for (int k = 56; k < 128; k += 8)
                _mm256_store_ps(dst + (i + r) * 128 + k, _mm256_sub_ps(_mm256_loadu_ps(x + (i + r) * ldx + k), _mm256_loadu_ps(y + (i + r) * ldy + k)));
        __m128 s01 = _mm_add_ps(_mm256_castps256_ps128(p01), _mm256_extractf128_ps(p01, 1));
        __m128 s23 = _mm_add_ps(_mm256_castps256_ps128(p23), _mm256_extractf128_ps(p23, 1));
        _mm_store_ps(xi + i, _mm_add_ps(_mm_shuffle_ps(s01, s23, 0x88), _mm_shuffle_ps(s01, s23, 0xDD)));
    }
}

static __attribute__((noinline)) void pack_B_128_eta(const float * restrict B, int ldb, float * restrict Bp, float * restrict neg_eta) {
    for (int jb = 0; jb < 8; ++jb) {
        const float *bt = B + jb * 16;
        const float *bs = B + (size_t)56 * ldb + jb * 16;
        float *dst = Bp + jb * BP_STRIDE;
        __m256 lo = _mm256_setzero_ps(), hi = lo;
        for (int t = 0; t < 14; ++t) {
            _mm256_store_ps(dst +   0, _mm256_loadu_ps(bs + 0));
            _mm256_store_ps(dst +   8, _mm256_loadu_ps(bs + 8));
            _mm256_store_ps(dst +  16, _mm256_loadu_ps(bs + ldb + 0));
            _mm256_store_ps(dst +  24, _mm256_loadu_ps(bs + ldb + 8));
            {
                __m256 u0 = _mm256_loadu_ps(bt + 0), u1 = _mm256_loadu_ps(bt + 8);
                __m256 v0 = _mm256_loadu_ps(bt + ldb + 0), v1 = _mm256_loadu_ps(bt + ldb + 8);
                _mm256_store_ps(dst + 32, u0); _mm256_store_ps(dst + 40, u1);
                _mm256_store_ps(dst + 48, v0); _mm256_store_ps(dst + 56, v1);
                lo = _mm256_fnmadd_ps(u0, v0, lo); hi = _mm256_fnmadd_ps(u1, v1, hi);
            }
            _mm256_store_ps(dst +  64, _mm256_loadu_ps(bs + 2 * ldb + 0));
            _mm256_store_ps(dst +  72, _mm256_loadu_ps(bs + 2 * ldb + 8));
            _mm256_store_ps(dst +  80, _mm256_loadu_ps(bs + 3 * ldb + 0));
            _mm256_store_ps(dst +  88, _mm256_loadu_ps(bs + 3 * ldb + 8));
            {
                __m256 u0 = _mm256_loadu_ps(bt + 2 * ldb + 0), u1 = _mm256_loadu_ps(bt + 2 * ldb + 8);
                __m256 v0 = _mm256_loadu_ps(bt + 3 * ldb + 0), v1 = _mm256_loadu_ps(bt + 3 * ldb + 8);
                _mm256_store_ps(dst +  96, u0); _mm256_store_ps(dst + 104, u1);
                _mm256_store_ps(dst + 112, v0); _mm256_store_ps(dst + 120, v1);
                lo = _mm256_fnmadd_ps(u0, v0, lo); hi = _mm256_fnmadd_ps(u1, v1, hi);
            }
            _mm256_store_ps(dst + 128, _mm256_loadu_ps(bs + 4 * ldb + 0));
            _mm256_store_ps(dst + 136, _mm256_loadu_ps(bs + 4 * ldb + 8));
            bs += 5 * ldb; bt += 4 * ldb; dst += 144;
        }
        _mm256_store_ps(dst +  0, _mm256_loadu_ps(bs + 0));
        _mm256_store_ps(dst +  8, _mm256_loadu_ps(bs + 8));
        _mm256_store_ps(dst + 16, _mm256_loadu_ps(bs + ldb + 0));
        _mm256_store_ps(dst + 24, _mm256_loadu_ps(bs + ldb + 8));
        _mm256_store_ps(neg_eta + jb * 16 + 0, lo);
        _mm256_store_ps(neg_eta + jb * 16 + 8, hi);
    }
}

static __attribute__((noinline)) void sub_packB_128_eta(
    const float * restrict X, int ldx, const float * restrict Y, int ldy,
    float * restrict Bp, float * restrict neg_eta)
{
    for (int jb = 0; jb < 8; ++jb) {
        const float *xt = X + jb * 16, *xs = X + (size_t)56 * ldx + jb * 16;
        const float *yt = Y + jb * 16, *ys = Y + (size_t)56 * ldy + jb * 16;
        float *dst = Bp + jb * BP_STRIDE;
        __m256 lo = _mm256_setzero_ps(), hi = lo;
        for (int t = 0; t < 14; ++t) {
            _mm256_store_ps(dst +   0, _mm256_sub_ps(_mm256_loadu_ps(xs + 0), _mm256_loadu_ps(ys + 0)));
            _mm256_store_ps(dst +   8, _mm256_sub_ps(_mm256_loadu_ps(xs + 8), _mm256_loadu_ps(ys + 8)));
            _mm256_store_ps(dst +  16, _mm256_sub_ps(_mm256_loadu_ps(xs + ldx + 0), _mm256_loadu_ps(ys + ldy + 0)));
            _mm256_store_ps(dst +  24, _mm256_sub_ps(_mm256_loadu_ps(xs + ldx + 8), _mm256_loadu_ps(ys + ldy + 8)));
            {
                __m256 u0 = _mm256_sub_ps(_mm256_loadu_ps(xt + 0), _mm256_loadu_ps(yt + 0));
                __m256 u1 = _mm256_sub_ps(_mm256_loadu_ps(xt + 8), _mm256_loadu_ps(yt + 8));
                __m256 v0 = _mm256_sub_ps(_mm256_loadu_ps(xt + ldx + 0), _mm256_loadu_ps(yt + ldy + 0));
                __m256 v1 = _mm256_sub_ps(_mm256_loadu_ps(xt + ldx + 8), _mm256_loadu_ps(yt + ldy + 8));
                _mm256_store_ps(dst + 32, u0); _mm256_store_ps(dst + 40, u1);
                _mm256_store_ps(dst + 48, v0); _mm256_store_ps(dst + 56, v1);
                lo = _mm256_fnmadd_ps(u0, v0, lo); hi = _mm256_fnmadd_ps(u1, v1, hi);
            }
            _mm256_store_ps(dst +  64, _mm256_sub_ps(_mm256_loadu_ps(xs + 2 * ldx + 0), _mm256_loadu_ps(ys + 2 * ldy + 0)));
            _mm256_store_ps(dst +  72, _mm256_sub_ps(_mm256_loadu_ps(xs + 2 * ldx + 8), _mm256_loadu_ps(ys + 2 * ldy + 8)));
            _mm256_store_ps(dst +  80, _mm256_sub_ps(_mm256_loadu_ps(xs + 3 * ldx + 0), _mm256_loadu_ps(ys + 3 * ldy + 0)));
            _mm256_store_ps(dst +  88, _mm256_sub_ps(_mm256_loadu_ps(xs + 3 * ldx + 8), _mm256_loadu_ps(ys + 3 * ldy + 8)));
            {
                __m256 u0 = _mm256_sub_ps(_mm256_loadu_ps(xt + 2 * ldx + 0), _mm256_loadu_ps(yt + 2 * ldy + 0));
                __m256 u1 = _mm256_sub_ps(_mm256_loadu_ps(xt + 2 * ldx + 8), _mm256_loadu_ps(yt + 2 * ldy + 8));
                __m256 v0 = _mm256_sub_ps(_mm256_loadu_ps(xt + 3 * ldx + 0), _mm256_loadu_ps(yt + 3 * ldy + 0));
                __m256 v1 = _mm256_sub_ps(_mm256_loadu_ps(xt + 3 * ldx + 8), _mm256_loadu_ps(yt + 3 * ldy + 8));
                _mm256_store_ps(dst +  96, u0); _mm256_store_ps(dst + 104, u1);
                _mm256_store_ps(dst + 112, v0); _mm256_store_ps(dst + 120, v1);
                lo = _mm256_fnmadd_ps(u0, v0, lo); hi = _mm256_fnmadd_ps(u1, v1, hi);
            }
            _mm256_store_ps(dst + 128, _mm256_sub_ps(_mm256_loadu_ps(xs + 4 * ldx + 0), _mm256_loadu_ps(ys + 4 * ldy + 0)));
            _mm256_store_ps(dst + 136, _mm256_sub_ps(_mm256_loadu_ps(xs + 4 * ldx + 8), _mm256_loadu_ps(ys + 4 * ldy + 8)));
            xs += 5 * ldx; xt += 4 * ldx; ys += 5 * ldy; yt += 4 * ldy; dst += 144;
        }
        _mm256_store_ps(dst +  0, _mm256_sub_ps(_mm256_loadu_ps(xs + 0), _mm256_loadu_ps(ys + 0)));
        _mm256_store_ps(dst +  8, _mm256_sub_ps(_mm256_loadu_ps(xs + 8), _mm256_loadu_ps(ys + 8)));
        _mm256_store_ps(dst + 16, _mm256_sub_ps(_mm256_loadu_ps(xs + ldx + 0), _mm256_loadu_ps(ys + ldy + 0)));
        _mm256_store_ps(dst + 24, _mm256_sub_ps(_mm256_loadu_ps(xs + ldx + 8), _mm256_loadu_ps(ys + ldy + 8)));
        _mm256_store_ps(neg_eta + jb * 16 + 0, lo);
        _mm256_store_ps(neg_eta + jb * 16 + 8, hi);
    }
}

static __attribute__((noinline)) void sub_row_minus_packed_128_eta(
    const float * restrict X, int ldx, float * restrict Bp, float * restrict neg_eta)
{
    for (int jb = 0; jb < 8; ++jb) {
        const float *xt = X + jb * 16, *xs = X + (size_t)56 * ldx + jb * 16;
        float *dst = Bp + jb * BP_STRIDE;
        __m256 lo = _mm256_setzero_ps(), hi = lo;
        for (int t = 0; t < 14; ++t) {
            _mm256_store_ps(dst +   0, _mm256_sub_ps(_mm256_loadu_ps(xs + 0), _mm256_load_ps(dst + 0)));
            _mm256_store_ps(dst +   8, _mm256_sub_ps(_mm256_loadu_ps(xs + 8), _mm256_load_ps(dst + 8)));
            _mm256_store_ps(dst +  16, _mm256_sub_ps(_mm256_loadu_ps(xs + ldx + 0), _mm256_load_ps(dst + 16)));
            _mm256_store_ps(dst +  24, _mm256_sub_ps(_mm256_loadu_ps(xs + ldx + 8), _mm256_load_ps(dst + 24)));
            {
                __m256 u0 = _mm256_sub_ps(_mm256_loadu_ps(xt + 0), _mm256_load_ps(dst + 32));
                __m256 u1 = _mm256_sub_ps(_mm256_loadu_ps(xt + 8), _mm256_load_ps(dst + 40));
                __m256 v0 = _mm256_sub_ps(_mm256_loadu_ps(xt + ldx + 0), _mm256_load_ps(dst + 48));
                __m256 v1 = _mm256_sub_ps(_mm256_loadu_ps(xt + ldx + 8), _mm256_load_ps(dst + 56));
                _mm256_store_ps(dst + 32, u0); _mm256_store_ps(dst + 40, u1);
                _mm256_store_ps(dst + 48, v0); _mm256_store_ps(dst + 56, v1);
                lo = _mm256_fnmadd_ps(u0, v0, lo); hi = _mm256_fnmadd_ps(u1, v1, hi);
            }
            _mm256_store_ps(dst +  64, _mm256_sub_ps(_mm256_loadu_ps(xs + 2 * ldx + 0), _mm256_load_ps(dst + 64)));
            _mm256_store_ps(dst +  72, _mm256_sub_ps(_mm256_loadu_ps(xs + 2 * ldx + 8), _mm256_load_ps(dst + 72)));
            _mm256_store_ps(dst +  80, _mm256_sub_ps(_mm256_loadu_ps(xs + 3 * ldx + 0), _mm256_load_ps(dst + 80)));
            _mm256_store_ps(dst +  88, _mm256_sub_ps(_mm256_loadu_ps(xs + 3 * ldx + 8), _mm256_load_ps(dst + 88)));
            {
                __m256 u0 = _mm256_sub_ps(_mm256_loadu_ps(xt + 2 * ldx + 0), _mm256_load_ps(dst + 96));
                __m256 u1 = _mm256_sub_ps(_mm256_loadu_ps(xt + 2 * ldx + 8), _mm256_load_ps(dst + 104));
                __m256 v0 = _mm256_sub_ps(_mm256_loadu_ps(xt + 3 * ldx + 0), _mm256_load_ps(dst + 112));
                __m256 v1 = _mm256_sub_ps(_mm256_loadu_ps(xt + 3 * ldx + 8), _mm256_load_ps(dst + 120));
                _mm256_store_ps(dst +  96, u0); _mm256_store_ps(dst + 104, u1);
                _mm256_store_ps(dst + 112, v0); _mm256_store_ps(dst + 120, v1);
                lo = _mm256_fnmadd_ps(u0, v0, lo); hi = _mm256_fnmadd_ps(u1, v1, hi);
            }
            _mm256_store_ps(dst + 128, _mm256_sub_ps(_mm256_loadu_ps(xs + 4 * ldx + 0), _mm256_load_ps(dst + 128)));
            _mm256_store_ps(dst + 136, _mm256_sub_ps(_mm256_loadu_ps(xs + 4 * ldx + 8), _mm256_load_ps(dst + 136)));
            xs += 5 * ldx; xt += 4 * ldx; dst += 144;
        }
        _mm256_store_ps(dst +  0, _mm256_sub_ps(_mm256_loadu_ps(xs + 0), _mm256_load_ps(dst + 0)));
        _mm256_store_ps(dst +  8, _mm256_sub_ps(_mm256_loadu_ps(xs + 8), _mm256_load_ps(dst + 8)));
        _mm256_store_ps(dst + 16, _mm256_sub_ps(_mm256_loadu_ps(xs + ldx + 0), _mm256_load_ps(dst + 16)));
        _mm256_store_ps(dst + 24, _mm256_sub_ps(_mm256_loadu_ps(xs + ldx + 8), _mm256_load_ps(dst + 24)));
        _mm256_store_ps(neg_eta + jb * 16 + 0, lo);
        _mm256_store_ps(neg_eta + jb * 16 + 8, hi);
    }
}

static __attribute__((noinline)) void sub_packed_minus_row_128_eta(
    float * restrict Bp, const float * restrict Y, int ldy, float * restrict neg_eta)
{
    for (int jb = 0; jb < 8; ++jb) {
        const float *yt = Y + jb * 16, *ys = Y + (size_t)56 * ldy + jb * 16;
        float *dst = Bp + jb * BP_STRIDE;
        __m256 lo = _mm256_setzero_ps(), hi = lo;
        for (int t = 0; t < 14; ++t) {
            _mm256_store_ps(dst +   0, _mm256_sub_ps(_mm256_load_ps(dst + 0), _mm256_loadu_ps(ys + 0)));
            _mm256_store_ps(dst +   8, _mm256_sub_ps(_mm256_load_ps(dst + 8), _mm256_loadu_ps(ys + 8)));
            _mm256_store_ps(dst +  16, _mm256_sub_ps(_mm256_load_ps(dst + 16), _mm256_loadu_ps(ys + ldy + 0)));
            _mm256_store_ps(dst +  24, _mm256_sub_ps(_mm256_load_ps(dst + 24), _mm256_loadu_ps(ys + ldy + 8)));
            {
                __m256 u0 = _mm256_sub_ps(_mm256_load_ps(dst + 32), _mm256_loadu_ps(yt + 0));
                __m256 u1 = _mm256_sub_ps(_mm256_load_ps(dst + 40), _mm256_loadu_ps(yt + 8));
                __m256 v0 = _mm256_sub_ps(_mm256_load_ps(dst + 48), _mm256_loadu_ps(yt + ldy + 0));
                __m256 v1 = _mm256_sub_ps(_mm256_load_ps(dst + 56), _mm256_loadu_ps(yt + ldy + 8));
                _mm256_store_ps(dst + 32, u0); _mm256_store_ps(dst + 40, u1);
                _mm256_store_ps(dst + 48, v0); _mm256_store_ps(dst + 56, v1);
                lo = _mm256_fnmadd_ps(u0, v0, lo); hi = _mm256_fnmadd_ps(u1, v1, hi);
            }
            _mm256_store_ps(dst +  64, _mm256_sub_ps(_mm256_load_ps(dst + 64), _mm256_loadu_ps(ys + 2 * ldy + 0)));
            _mm256_store_ps(dst +  72, _mm256_sub_ps(_mm256_load_ps(dst + 72), _mm256_loadu_ps(ys + 2 * ldy + 8)));
            _mm256_store_ps(dst +  80, _mm256_sub_ps(_mm256_load_ps(dst + 80), _mm256_loadu_ps(ys + 3 * ldy + 0)));
            _mm256_store_ps(dst +  88, _mm256_sub_ps(_mm256_load_ps(dst + 88), _mm256_loadu_ps(ys + 3 * ldy + 8)));
            {
                __m256 u0 = _mm256_sub_ps(_mm256_load_ps(dst + 96), _mm256_loadu_ps(yt + 2 * ldy + 0));
                __m256 u1 = _mm256_sub_ps(_mm256_load_ps(dst + 104), _mm256_loadu_ps(yt + 2 * ldy + 8));
                __m256 v0 = _mm256_sub_ps(_mm256_load_ps(dst + 112), _mm256_loadu_ps(yt + 3 * ldy + 0));
                __m256 v1 = _mm256_sub_ps(_mm256_load_ps(dst + 120), _mm256_loadu_ps(yt + 3 * ldy + 8));
                _mm256_store_ps(dst +  96, u0); _mm256_store_ps(dst + 104, u1);
                _mm256_store_ps(dst + 112, v0); _mm256_store_ps(dst + 120, v1);
                lo = _mm256_fnmadd_ps(u0, v0, lo); hi = _mm256_fnmadd_ps(u1, v1, hi);
            }
            _mm256_store_ps(dst + 128, _mm256_sub_ps(_mm256_load_ps(dst + 128), _mm256_loadu_ps(ys + 4 * ldy + 0)));
            _mm256_store_ps(dst + 136, _mm256_sub_ps(_mm256_load_ps(dst + 136), _mm256_loadu_ps(ys + 4 * ldy + 8)));
            ys += 5 * ldy; yt += 4 * ldy; dst += 144;
        }
        _mm256_store_ps(dst +  0, _mm256_sub_ps(_mm256_load_ps(dst + 0), _mm256_loadu_ps(ys + 0)));
        _mm256_store_ps(dst +  8, _mm256_sub_ps(_mm256_load_ps(dst + 8), _mm256_loadu_ps(ys + 8)));
        _mm256_store_ps(dst + 16, _mm256_sub_ps(_mm256_load_ps(dst + 16), _mm256_loadu_ps(ys + ldy + 0)));
        _mm256_store_ps(dst + 24, _mm256_sub_ps(_mm256_load_ps(dst + 24), _mm256_loadu_ps(ys + ldy + 8)));
        _mm256_store_ps(neg_eta + jb * 16 + 0, lo);
        _mm256_store_ps(neg_eta + jb * 16 + 8, hi);
    }
}

typedef struct {float d[8*BP_STRIDE], corr[128];} right_tile;
static _Alignas(64) struct {right_tile tmp[4],p,q;} right_ws;
static __attribute__((noinline)) void make_right(const float *b,int ld,right_tile *o){
    pack_B_128_eta(b,ld,o->d,o->corr);
}
static __attribute__((noinline)) void difference(const right_tile *x,const right_tile *y,right_tile *o){
    for(int j=0;j<8;++j){
        const float *a=x->d+j*BP_STRIDE,*b=y->d+j*BP_STRIDE;
        float *d=o->d+j*BP_STRIDE;__m256 e0=_mm256_setzero_ps(),e1=e0;
        for(int g=0;g<14;++g){
            for(int r=0;r<144;r+=8){
                _mm256_store_ps(d+r,_mm256_load_ps(a+r)-_mm256_load_ps(b+r));
            }
            e0=_mm256_fnmadd_ps(_mm256_load_ps(d+32),_mm256_load_ps(d+48),e0);
            e1=_mm256_fnmadd_ps(_mm256_load_ps(d+40),_mm256_load_ps(d+56),e1);
            e0=_mm256_fnmadd_ps(_mm256_load_ps(d+96),_mm256_load_ps(d+112),e0);
            e1=_mm256_fnmadd_ps(_mm256_load_ps(d+104),_mm256_load_ps(d+120),e1);
            d+=144;a+=144;b+=144;
        }
        for(int r=0;r<32;r+=8) _mm256_store_ps(d+r,_mm256_load_ps(a+r)-_mm256_load_ps(b+r));
        _mm256_store_ps(o->corr+j*16,e0);_mm256_store_ps(o->corr+j*16+8,e1);
    }
}
typedef struct {float d[128*128],corr[128],pad[16];} left_tile;
static _Alignas(64) struct {left_tile tmp[4],p;} left_ws;
static __attribute__((noinline)) void make_left(const float *a,int ld,left_tile *o){copy_A_128_xi(a,ld,o->d,o->corr);}
static __attribute__((noinline)) void add_left(const left_tile *x,const left_tile *y,left_tile *o){mat_add_128_xi(x->d,128,y->d,128,o->d,o->corr);}
static __attribute__((noinline)) void sub_left(const left_tile *x,const left_tile *y,left_tile *o){mat_sub_128_xi(x->d,128,y->d,128,o->d,o->corr);}
static __attribute__((noinline)) void child_00(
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
    run_bp_128_store(ws.Acopy, ws.Bp128, ws.Xb1, 128, ws.xi, ws.neg_eta);

    for (int i = 0; i < 128; ++i) {
        const float *x = ws.Xb1 + (size_t)i * 128;
        float *c11 = C11 + (size_t)i * ldc, *c12 = C12 + (size_t)i * ldc;
        float *c21 = C21 + (size_t)i * ldc, *c22 = C22 + (size_t)i * ldc;
        for (int j = 0; j < 128; j += 16) {
            __m256 u2a = _mm256_add_ps(_mm256_load_ps(x + j),     _mm256_loadu_ps(c12 + j));
            __m256 u2b = _mm256_add_ps(_mm256_load_ps(x + j + 8), _mm256_loadu_ps(c12 + j + 8));
            __m256 u3a = _mm256_add_ps(u2a, _mm256_loadu_ps(c21 + j));
            __m256 u3b = _mm256_add_ps(u2b, _mm256_loadu_ps(c21 + j + 8));
            __m256 p5a = _mm256_loadu_ps(c22 + j);
            __m256 p5b = _mm256_loadu_ps(c22 + j + 8);
            _mm256_storeu_ps(c21 + j,     u3a);
            _mm256_storeu_ps(c21 + j + 8, u3b);
            _mm256_storeu_ps(c22 + j,     _mm256_add_ps(u3a, p5a));
            _mm256_storeu_ps(c22 + j + 8, _mm256_add_ps(u3b, p5b));
            _mm256_storeu_ps(c12 + j,     _mm256_add_ps(_mm256_add_ps(u2a, p5a), _mm256_loadu_ps(c11 + j)));
            _mm256_storeu_ps(c12 + j + 8, _mm256_add_ps(_mm256_add_ps(u2b, p5b), _mm256_loadu_ps(c11 + j + 8)));
        }
    }

    copy_A_128_xi(A22, lda, ws.Acopy, ws.xi);
    sub_packed_minus_row_128_eta(ws.Yb1, B21, ldb, ws.neg_eta);
    run_bp_128_sub(ws.Acopy, ws.Yb1, C21, ldc, ws.xi, ws.neg_eta);

    copy_A_128_xi(A12, lda, ws.Acopy, ws.xi);
    pack_B_128_eta(B21, ldb, ws.Bp128, ws.neg_eta);
    run_bp_128_addx(ws.Acopy, ws.Bp128, C11, ldc, ws.xi, ws.neg_eta, ws.Xb1);
}

static __attribute__((noinline)) void child_01(
    const float * restrict A, int lda, const right_tile *B, float * restrict C, int ldc)
{
    const float *A11 = A, *A12 = A + 128, *A21 = A + (size_t)128 * lda, *A22 = A21 + 128;

    float *C11 = C, *C12 = C + 128, *C21 = C + (size_t)128 * ldc, *C22 = C21 + 128;

    mat_sub_128_xi(A11, lda, A21, lda, ws.Xb1, ws.xi);
    difference(B+3,B+1,&right_ws.p);
    run_bp_128_store(ws.Xb1, right_ws.p.d, C21, ldc, ws.xi, right_ws.p.corr);

    mat_add_128_xi(A21, lda, A22, lda, ws.Xb1, ws.xi);
    difference(B+1,B,&right_ws.p);
    run_bp_128_store(ws.Xb1, right_ws.p.d, C22, ldc, ws.xi, right_ws.p.corr);

    mat_sub_128_xi(ws.Xb1, 128, A11, lda, ws.Xb1, ws.xi);
    difference(B+3,&right_ws.p,&right_ws.p);
    run_bp_128_store(ws.Xb1, right_ws.p.d, C12, ldc, ws.xi, right_ws.p.corr);

    mat_sub_128_xi(A12, lda, ws.Xb1, 128, ws.Xb1, ws.xi);
    run_bp_128_store(ws.Xb1, B[3].d, C11, ldc, ws.xi, B[3].corr);

    copy_A_128_xi(A11, lda, ws.Acopy, ws.xi);
    run_bp_128_store(ws.Acopy, B[0].d, ws.Xb1, 128, ws.xi, B[0].corr);

    for (int i = 0; i < 128; ++i) {
        const float *x = ws.Xb1 + (size_t)i * 128;
        float *c11 = C11 + (size_t)i * ldc, *c12 = C12 + (size_t)i * ldc;
        float *c21 = C21 + (size_t)i * ldc, *c22 = C22 + (size_t)i * ldc;
        for (int j = 0; j < 128; j += 16) {
            __m256 u2a = _mm256_add_ps(_mm256_load_ps(x + j),     _mm256_loadu_ps(c12 + j));
            __m256 u2b = _mm256_add_ps(_mm256_load_ps(x + j + 8), _mm256_loadu_ps(c12 + j + 8));
            __m256 u3a = _mm256_add_ps(u2a, _mm256_loadu_ps(c21 + j));
            __m256 u3b = _mm256_add_ps(u2b, _mm256_loadu_ps(c21 + j + 8));
            __m256 p5a = _mm256_loadu_ps(c22 + j);
            __m256 p5b = _mm256_loadu_ps(c22 + j + 8);
            _mm256_storeu_ps(c21 + j,     u3a);
            _mm256_storeu_ps(c21 + j + 8, u3b);
            _mm256_storeu_ps(c22 + j,     _mm256_add_ps(u3a, p5a));
            _mm256_storeu_ps(c22 + j + 8, _mm256_add_ps(u3b, p5b));
            _mm256_storeu_ps(c12 + j,     _mm256_add_ps(_mm256_add_ps(u2a, p5a), _mm256_loadu_ps(c11 + j)));
            _mm256_storeu_ps(c12 + j + 8, _mm256_add_ps(_mm256_add_ps(u2b, p5b), _mm256_loadu_ps(c11 + j + 8)));
        }
    }

    copy_A_128_xi(A22, lda, ws.Acopy, ws.xi);
    difference(&right_ws.p,B+2,&right_ws.p);
    run_bp_128_sub(ws.Acopy, right_ws.p.d, C21, ldc, ws.xi, right_ws.p.corr);

    copy_A_128_xi(A12, lda, ws.Acopy, ws.xi);
    run_bp_128_addx(ws.Acopy, B[2].d, C11, ldc, ws.xi, B[2].corr, ws.Xb1);
}

static __attribute__((noinline)) void child_10(
    const left_tile *A, const float * restrict B, int ldb, float * restrict C, int ldc)
{

    const float *B11 = B, *B12 = B + 128, *B21 = B + (size_t)128 * ldb, *B22 = B21 + 128;
    float *C11 = C, *C12 = C + 128, *C21 = C + (size_t)128 * ldc, *C22 = C21 + 128;

    sub_left(A,A+2,&left_ws.p);
    sub_packB_128_eta(B22, ldb, B12, ldb, ws.Yb1, ws.neg_eta);
    run_bp_128_store(left_ws.p.d, ws.Yb1, C21, ldc, left_ws.p.corr, ws.neg_eta);

    add_left(A+2,A+3,&left_ws.p);
    sub_packB_128_eta(B12, ldb, B11, ldb, ws.Yb1, ws.neg_eta);
    run_bp_128_store(left_ws.p.d, ws.Yb1, C22, ldc, left_ws.p.corr, ws.neg_eta);

    sub_left(&left_ws.p,A,&left_ws.p);
    sub_row_minus_packed_128_eta(B22, ldb, ws.Yb1, ws.neg_eta);
    run_bp_128_store(left_ws.p.d, ws.Yb1, C12, ldc, left_ws.p.corr, ws.neg_eta);

    sub_left(A+1,&left_ws.p,&left_ws.p);
    pack_B_128_eta(B22, ldb, ws.Bp128, ws.neg_eta);
    run_bp_128_store(left_ws.p.d, ws.Bp128, C11, ldc, left_ws.p.corr, ws.neg_eta);


    pack_B_128_eta(B11, ldb, ws.Bp128, ws.neg_eta);
    run_bp_128_store(A[0].d, ws.Bp128, ws.Xb1, 128, A[0].corr, ws.neg_eta);

    for (int i = 0; i < 128; ++i) {
        const float *x = ws.Xb1 + (size_t)i * 128;
        float *c11 = C11 + (size_t)i * ldc, *c12 = C12 + (size_t)i * ldc;
        float *c21 = C21 + (size_t)i * ldc, *c22 = C22 + (size_t)i * ldc;
        for (int j = 0; j < 128; j += 16) {
            __m256 u2a = _mm256_add_ps(_mm256_load_ps(x + j),     _mm256_loadu_ps(c12 + j));
            __m256 u2b = _mm256_add_ps(_mm256_load_ps(x + j + 8), _mm256_loadu_ps(c12 + j + 8));
            __m256 u3a = _mm256_add_ps(u2a, _mm256_loadu_ps(c21 + j));
            __m256 u3b = _mm256_add_ps(u2b, _mm256_loadu_ps(c21 + j + 8));
            __m256 p5a = _mm256_loadu_ps(c22 + j);
            __m256 p5b = _mm256_loadu_ps(c22 + j + 8);
            _mm256_storeu_ps(c21 + j,     u3a);
            _mm256_storeu_ps(c21 + j + 8, u3b);
            _mm256_storeu_ps(c22 + j,     _mm256_add_ps(u3a, p5a));
            _mm256_storeu_ps(c22 + j + 8, _mm256_add_ps(u3b, p5b));
            _mm256_storeu_ps(c12 + j,     _mm256_add_ps(_mm256_add_ps(u2a, p5a), _mm256_loadu_ps(c11 + j)));
            _mm256_storeu_ps(c12 + j + 8, _mm256_add_ps(_mm256_add_ps(u2b, p5b), _mm256_loadu_ps(c11 + j + 8)));
        }
    }


    sub_packed_minus_row_128_eta(ws.Yb1, B21, ldb, ws.neg_eta);
    run_bp_128_sub(A[3].d, ws.Yb1, C21, ldc, A[3].corr, ws.neg_eta);


    pack_B_128_eta(B21, ldb, ws.Bp128, ws.neg_eta);
    run_bp_128_addx(A[1].d, ws.Bp128, C11, ldc, A[1].corr, ws.neg_eta, ws.Xb1);
}

static __attribute__((noinline)) void child_11(
    const left_tile *A, const right_tile *B, float * restrict C, int ldc)
{


    float *C11 = C, *C12 = C + 128, *C21 = C + (size_t)128 * ldc, *C22 = C21 + 128;

    sub_left(A,A+2,&left_ws.p);
    difference(B+3,B+1,&right_ws.p);
    run_bp_128_store(left_ws.p.d, right_ws.p.d, C21, ldc, left_ws.p.corr, right_ws.p.corr);

    add_left(A+2,A+3,&left_ws.p);
    difference(B+1,B,&right_ws.p);
    run_bp_128_store(left_ws.p.d, right_ws.p.d, C22, ldc, left_ws.p.corr, right_ws.p.corr);

    sub_left(&left_ws.p,A,&left_ws.p);
    difference(B+3,&right_ws.p,&right_ws.p);
    run_bp_128_store(left_ws.p.d, right_ws.p.d, C12, ldc, left_ws.p.corr, right_ws.p.corr);

    sub_left(A+1,&left_ws.p,&left_ws.p);
    run_bp_128_store(left_ws.p.d, B[3].d, C11, ldc, left_ws.p.corr, B[3].corr);


    run_bp_128_store(A[0].d, B[0].d, ws.Xb1, 128, A[0].corr, B[0].corr);

    for (int i = 0; i < 128; ++i) {
        const float *x = ws.Xb1 + (size_t)i * 128;
        float *c11 = C11 + (size_t)i * ldc, *c12 = C12 + (size_t)i * ldc;
        float *c21 = C21 + (size_t)i * ldc, *c22 = C22 + (size_t)i * ldc;
        for (int j = 0; j < 128; j += 16) {
            __m256 u2a = _mm256_add_ps(_mm256_load_ps(x + j),     _mm256_loadu_ps(c12 + j));
            __m256 u2b = _mm256_add_ps(_mm256_load_ps(x + j + 8), _mm256_loadu_ps(c12 + j + 8));
            __m256 u3a = _mm256_add_ps(u2a, _mm256_loadu_ps(c21 + j));
            __m256 u3b = _mm256_add_ps(u2b, _mm256_loadu_ps(c21 + j + 8));
            __m256 p5a = _mm256_loadu_ps(c22 + j);
            __m256 p5b = _mm256_loadu_ps(c22 + j + 8);
            _mm256_storeu_ps(c21 + j,     u3a);
            _mm256_storeu_ps(c21 + j + 8, u3b);
            _mm256_storeu_ps(c22 + j,     _mm256_add_ps(u3a, p5a));
            _mm256_storeu_ps(c22 + j + 8, _mm256_add_ps(u3b, p5b));
            _mm256_storeu_ps(c12 + j,     _mm256_add_ps(_mm256_add_ps(u2a, p5a), _mm256_loadu_ps(c11 + j)));
            _mm256_storeu_ps(c12 + j + 8, _mm256_add_ps(_mm256_add_ps(u2b, p5b), _mm256_loadu_ps(c11 + j + 8)));
        }
    }


    difference(&right_ws.p,B+2,&right_ws.p);
    run_bp_128_sub(A[3].d, right_ws.p.d, C21, ldc, A[3].corr, right_ws.p.corr);


    run_bp_128_addx(A[1].d, B[2].d, C11, ldc, A[1].corr, B[2].corr, ws.Xb1);
}

static void strassen_512(const float * restrict A, const float * restrict B, float * restrict C) {
    const int lda = 512, ldb = 512, ldc = 512;
    const float *A11 = A, *A12 = A + 256, *A21 = A + 256 * 512, *A22 = A21 + 256;
    const float *B11 = B, *B12 = B + 256, *B21 = B + 256 * 512, *B22 = B21 + 256;
    float *C11 = C, *C12 = C + 256, *C21 = C + 256 * 512, *C22 = C21 + 256;

    for (int i = 0; i < 256; ++i) {
        const float *a11 = A11 + i * 512, *a21 = A21 + i * 512;
        const float *b22 = B22 + i * 512, *b12 = B12 + i * 512;
        float *xb = ws.Xb0 + i * 256, *yb = ws.Yb0 + i * 256;
        for (int j = 0; j < 256; j += 16) {
        }
    }

    for(int q=0;q<4;++q) mat_sub_128_xi(A11+(q/2)*128*512+(q%2)*128,512,A21+(q/2)*128*512+(q%2)*128,512,left_ws.tmp[q].d,left_ws.tmp[q].corr);
    for(int q=0;q<4;++q) sub_packB_128_eta(B22+(q/2)*128*512+(q%2)*128,512,B12+(q/2)*128*512+(q%2)*128,512,right_ws.tmp[q].d,right_ws.tmp[q].corr);
    child_11(left_ws.tmp, right_ws.tmp, C21, ldc);

    for (int i = 0; i < 256; ++i) {
        const float *a21 = A21 + i * 512, *a22 = A22 + i * 512;
        const float *b12 = B12 + i * 512, *b11 = B11 + i * 512;
        float *xb = ws.Xb0 + i * 256, *yb = ws.Yb0 + i * 256;
        for (int j = 0; j < 256; j += 16) {
        }
    }

    for(int q=0;q<4;++q) mat_add_128_xi(A21+(q/2)*128*512+(q%2)*128,512,A22+(q/2)*128*512+(q%2)*128,512,left_ws.tmp[q].d,left_ws.tmp[q].corr);
    for(int q=0;q<4;++q) sub_packB_128_eta(B12+(q/2)*128*512+(q%2)*128,512,B11+(q/2)*128*512+(q%2)*128,512,right_ws.tmp[q].d,right_ws.tmp[q].corr);
    child_11(left_ws.tmp, right_ws.tmp, C22, ldc);

    for (int i = 0; i < 256; ++i) {
        const float *a11 = A11 + i * 512, *b22 = B22 + i * 512;
        float *xb = ws.Xb0 + i * 256, *yb = ws.Yb0 + i * 256;
        for (int j = 0; j < 256; j += 16) {
        }
    }

    for(int q=0;q<4;++q) mat_sub_128_xi(left_ws.tmp[q].d,128,A11+(q/2)*128*512+(q%2)*128,512,left_ws.tmp[q].d,left_ws.tmp[q].corr);
    for(int q=0;q<4;++q) sub_row_minus_packed_128_eta(B22+(q/2)*128*512+(q%2)*128,512,right_ws.tmp[q].d,right_ws.tmp[q].corr);
    child_11(left_ws.tmp, right_ws.tmp, C12, ldc);

    for (int i = 0; i < 256; ++i) {
        const float *a12 = A12 + i * 512;
        float *xb = ws.Xb0 + i * 256;
        for (int j = 0; j < 256; j += 16) {
        }
    }

    for(int q=0;q<4;++q) mat_sub_128_xi(A12+(q/2)*128*512+(q%2)*128,512,left_ws.tmp[q].d,128,left_ws.tmp[q].d,left_ws.tmp[q].corr);
    child_10(left_ws.tmp, B22, ldb, C11, ldc);


    child_00(A11, lda, B11, ldb, ws.Xb0, 256);

    for (int i = 0; i < 256; ++i) {
        const float *x = ws.Xb0 + (size_t)i * 256;
        const float *bs = B21 + (size_t)i * 512;
        float *t4 = ws.Yb0 + (size_t)i * 256;
        float *c11 = C11 + (size_t)i * ldc, *c12 = C12 + (size_t)i * ldc;
        float *c21 = C21 + (size_t)i * ldc, *c22 = C22 + (size_t)i * ldc;
        for (int j = 0; j < 256; j += 16) {
            __m256 u2a = _mm256_add_ps(_mm256_load_ps(x + j),     _mm256_loadu_ps(c12 + j));
            __m256 u2b = _mm256_add_ps(_mm256_load_ps(x + j + 8), _mm256_loadu_ps(c12 + j + 8));
            __m256 u3a = _mm256_add_ps(u2a, _mm256_loadu_ps(c21 + j));
            __m256 u3b = _mm256_add_ps(u2b, _mm256_loadu_ps(c21 + j + 8));
            __m256 p5a = _mm256_loadu_ps(c22 + j);
            __m256 p5b = _mm256_loadu_ps(c22 + j + 8);
            _mm256_storeu_ps(c21 + j,     u3a);
            _mm256_storeu_ps(c21 + j + 8, u3b);
            _mm256_storeu_ps(c22 + j,     _mm256_add_ps(u3a, p5a));
            _mm256_storeu_ps(c22 + j + 8, _mm256_add_ps(u3b, p5b));
            _mm256_storeu_ps(c12 + j,     _mm256_add_ps(_mm256_add_ps(u2a, p5a), _mm256_loadu_ps(c11 + j)));
            _mm256_storeu_ps(c12 + j + 8, _mm256_add_ps(_mm256_add_ps(u2b, p5b), _mm256_loadu_ps(c11 + j + 8)));
        }
    }


    for(int q=0;q<4;++q) sub_packed_minus_row_128_eta(right_ws.tmp[q].d,B21+(q/2)*128*512+(q%2)*128,512,right_ws.tmp[q].corr);
    child_01(A22, lda, right_ws.tmp, C11, ldc);

    child_00(A12, lda, B21, ldb, ws.Yb0, 256);

    for (int i = 0; i < 256; ++i) {
        const float *x = ws.Xb0 + (size_t)i * 256, *y = ws.Yb0 + (size_t)i * 256;
        float *c11 = C11 + (size_t)i * ldc, *c21 = C21 + (size_t)i * ldc;
        for (int j = 0; j < 256; j += 16) {
            __m256 p4a = _mm256_loadu_ps(c11 + j);
            __m256 p4b = _mm256_loadu_ps(c11 + j + 8);
            _mm256_storeu_ps(c21 + j,     _mm256_sub_ps(_mm256_loadu_ps(c21 + j),     p4a));
            _mm256_storeu_ps(c21 + j + 8, _mm256_sub_ps(_mm256_loadu_ps(c21 + j + 8), p4b));
            _mm256_storeu_ps(c11 + j,     _mm256_add_ps(_mm256_load_ps(x + j),     _mm256_load_ps(y + j)));
            _mm256_storeu_ps(c11 + j + 8, _mm256_add_ps(_mm256_load_ps(x + j + 8), _mm256_load_ps(y + j + 8)));
        }
    }
}

#endif

__attribute__((aligned(64)))
void challenge_gemm(const float * restrict A, const float * restrict B, float * restrict C,
                    int M, int N, int K) {
#if defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 512) | (N ^ 512) | (K ^ 512)) == 0, 1)) {
        strassen_512(A, B, C);
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}
