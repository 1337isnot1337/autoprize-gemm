/* Davis. Based on tcb_dna #456, https://autoprize.org/api/submission?id=456. Outer recursion based on kosters #472, https://autoprize.org/api/submission?id=472.
   Keep 4 adjacent sixteen-column panels together across all seven leaf products. */
#include <stddef.h>
#include <stdint.h>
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
/*
 * N=256 Batch 4 (1-level Strassen 256 -> 7 x 128) + 1-pointer in-order SSP leaf!
 *  - Exact 24-load = 24-FMA balance per 4 k-steps (ZERO tail, 100% disp8 Bp, 1 A pointer = 4 streams!)
 *  - Zero-stall swapped S0->S1->P_odd advance-loading + asmi (icnt=32)
 *  - 1-FMA/4-rows shuffle xi fused into copy_A/add_A/sub_A
 *  - Per-panel L1D-pinned 8 KB Bp / Yb (ZERO 64 KB Bp128 spill!)
 */
#define BP16_STRIDE (128 * 16 + 16)

static struct {
    float Xb[128 * 128];       float p0[16];
    float Acopy[128 * 128];    float p1[16];
    float Yb[8 * BP16_STRIDE]; float p2[16];
    float Bp[128 * 16];        float p3[16];
    float xi[128];             float p4[16];
    float neg_eta[16];
} ws256s4 __attribute__((aligned(64)));

static __attribute__((noinline)) void copy_A_128_xissp(const float * restrict x, int ldx, float * restrict dst, float * restrict xi) {
    for (int i = 0; i < 128; i += 4) {
        __m256 acc = _mm256_setzero_ps();
        for (int k = 0; k < 128; k += 8) {
            __m256 v0 = _mm256_loadu_ps(x + (i + 0) * ldx + k); _mm256_store_ps(dst + (i + 0) * 128 + k, v0);
            __m256 v1 = _mm256_loadu_ps(x + (i + 1) * ldx + k); _mm256_store_ps(dst + (i + 1) * 128 + k, v1);
            __m256 v2 = _mm256_loadu_ps(x + (i + 2) * ldx + k); _mm256_store_ps(dst + (i + 2) * 128 + k, v2);
            __m256 v3 = _mm256_loadu_ps(x + (i + 3) * ldx + k); _mm256_store_ps(dst + (i + 3) * 128 + k, v3);
            __m256 t01 = _mm256_shuffle_ps(v0, v1, 0xEE), t23 = _mm256_shuffle_ps(v2, v3, 0xEE);
            acc = _mm256_fmadd_ps(_mm256_shuffle_ps(t01, t23, 0x88), _mm256_shuffle_ps(t01, t23, 0xDD), acc);
        }
        _mm_store_ps(xi + i, _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1)));
    }
}

static __attribute__((noinline)) void add_A_128_xissp(const float * x, int ldx, const float * y, int ldy, float * dst, float * restrict xi) {
    for (int i = 0; i < 128; i += 4) {
        __m256 acc = _mm256_setzero_ps();
        for (int k = 0; k < 128; k += 8) {
            __m256 v0 = _mm256_add_ps(_mm256_loadu_ps(x + (i + 0) * ldx + k), _mm256_loadu_ps(y + (i + 0) * ldy + k)); _mm256_store_ps(dst + (i + 0) * 128 + k, v0);
            __m256 v1 = _mm256_add_ps(_mm256_loadu_ps(x + (i + 1) * ldx + k), _mm256_loadu_ps(y + (i + 1) * ldy + k)); _mm256_store_ps(dst + (i + 1) * 128 + k, v1);
            __m256 v2 = _mm256_add_ps(_mm256_loadu_ps(x + (i + 2) * ldx + k), _mm256_loadu_ps(y + (i + 2) * ldy + k)); _mm256_store_ps(dst + (i + 2) * 128 + k, v2);
            __m256 v3 = _mm256_add_ps(_mm256_loadu_ps(x + (i + 3) * ldx + k), _mm256_loadu_ps(y + (i + 3) * ldy + k)); _mm256_store_ps(dst + (i + 3) * 128 + k, v3);
            __m256 t01 = _mm256_shuffle_ps(v0, v1, 0xEE), t23 = _mm256_shuffle_ps(v2, v3, 0xEE);
            acc = _mm256_fmadd_ps(_mm256_shuffle_ps(t01, t23, 0x88), _mm256_shuffle_ps(t01, t23, 0xDD), acc);
        }
        _mm_store_ps(xi + i, _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1)));
    }
}

static __attribute__((noinline)) void sub_A_128_xissp(const float * x, int ldx, const float * y, int ldy, float * dst, float * restrict xi) {
    for (int i = 0; i < 128; i += 4) {
        __m256 acc = _mm256_setzero_ps();
        for (int k = 0; k < 128; k += 8) {
            __m256 v0 = _mm256_sub_ps(_mm256_loadu_ps(x + (i + 0) * ldx + k), _mm256_loadu_ps(y + (i + 0) * ldy + k)); _mm256_store_ps(dst + (i + 0) * 128 + k, v0);
            __m256 v1 = _mm256_sub_ps(_mm256_loadu_ps(x + (i + 1) * ldx + k), _mm256_loadu_ps(y + (i + 1) * ldy + k)); _mm256_store_ps(dst + (i + 1) * 128 + k, v1);
            __m256 v2 = _mm256_sub_ps(_mm256_loadu_ps(x + (i + 2) * ldx + k), _mm256_loadu_ps(y + (i + 2) * ldy + k)); _mm256_store_ps(dst + (i + 2) * 128 + k, v2);
            __m256 v3 = _mm256_sub_ps(_mm256_loadu_ps(x + (i + 3) * ldx + k), _mm256_loadu_ps(y + (i + 3) * ldy + k)); _mm256_store_ps(dst + (i + 3) * 128 + k, v3);
            __m256 t01 = _mm256_shuffle_ps(v0, v1, 0xEE), t23 = _mm256_shuffle_ps(v2, v3, 0xEE);
            acc = _mm256_fmadd_ps(_mm256_shuffle_ps(t01, t23, 0x88), _mm256_shuffle_ps(t01, t23, 0xDD), acc);
        }
        _mm_store_ps(xi + i, _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1)));
    }
}

static __attribute__((noinline)) void pack_panel_ssp(const float * restrict Bcol, int ldb, float * restrict dst, float * restrict ne) {
    const float *b = Bcol;
    __m256 lo = _mm256_setzero_ps(), hi = lo;
    for (int g = 0; g < 32; ++g) {
        _mm256_store_ps(dst +  0, _mm256_loadu_ps(b + 0));           _mm256_store_ps(dst +  8, _mm256_loadu_ps(b + 8));
        _mm256_store_ps(dst + 16, _mm256_loadu_ps(b + ldb + 0));     _mm256_store_ps(dst + 24, _mm256_loadu_ps(b + ldb + 8));
        __m256 u0 = _mm256_loadu_ps(b + 2 * ldb + 0), u1 = _mm256_loadu_ps(b + 2 * ldb + 8);
        __m256 v0 = _mm256_loadu_ps(b + 3 * ldb + 0), v1 = _mm256_loadu_ps(b + 3 * ldb + 8);
        _mm256_store_ps(dst + 32, u0); _mm256_store_ps(dst + 40, u1);
        _mm256_store_ps(dst + 48, v0); _mm256_store_ps(dst + 56, v1);
        lo = _mm256_fnmadd_ps(u0, v0, lo); hi = _mm256_fnmadd_ps(u1, v1, hi);
        b += 4 * ldb; dst += 64;
    }
    _mm256_store_ps(ne + 0, lo); _mm256_store_ps(ne + 8, hi);
}

static __attribute__((noinline)) void sub_pack_panel_ssp(const float * restrict Xcol, int ldx, const float * restrict Ycol, int ldy, float * restrict dst, float * restrict ne) {
    const float *x = Xcol, *y = Ycol;
    __m256 lo = _mm256_setzero_ps(), hi = lo;
    for (int g = 0; g < 32; ++g) {
        _mm256_store_ps(dst +  0, _mm256_sub_ps(_mm256_loadu_ps(x + 0),       _mm256_loadu_ps(y + 0)));
        _mm256_store_ps(dst +  8, _mm256_sub_ps(_mm256_loadu_ps(x + 8),       _mm256_loadu_ps(y + 8)));
        _mm256_store_ps(dst + 16, _mm256_sub_ps(_mm256_loadu_ps(x + ldx + 0), _mm256_loadu_ps(y + ldy + 0)));
        _mm256_store_ps(dst + 24, _mm256_sub_ps(_mm256_loadu_ps(x + ldx + 8), _mm256_loadu_ps(y + ldy + 8)));
        __m256 u0 = _mm256_sub_ps(_mm256_loadu_ps(x + 2 * ldx + 0), _mm256_loadu_ps(y + 2 * ldy + 0));
        __m256 u1 = _mm256_sub_ps(_mm256_loadu_ps(x + 2 * ldx + 8), _mm256_loadu_ps(y + 2 * ldy + 8));
        __m256 v0 = _mm256_sub_ps(_mm256_loadu_ps(x + 3 * ldx + 0), _mm256_loadu_ps(y + 3 * ldy + 0));
        __m256 v1 = _mm256_sub_ps(_mm256_loadu_ps(x + 3 * ldx + 8), _mm256_loadu_ps(y + 3 * ldy + 8));
        _mm256_store_ps(dst + 32, u0); _mm256_store_ps(dst + 40, u1);
        _mm256_store_ps(dst + 48, v0); _mm256_store_ps(dst + 56, v1);
        lo = _mm256_fnmadd_ps(u0, v0, lo); hi = _mm256_fnmadd_ps(u1, v1, hi);
        x += 4 * ldx; y += 4 * ldy; dst += 64;
    }
    _mm256_store_ps(ne + 0, lo); _mm256_store_ps(ne + 8, hi);
}

static __attribute__((noinline)) void sub_row_minus_packed_ssp(const float * restrict Xcol, int ldx, float * restrict dst, float * restrict ne) {
    const float *x = Xcol;
    __m256 lo = _mm256_setzero_ps(), hi = lo;
    for (int g = 0; g < 32; ++g) {
        _mm256_store_ps(dst +  0, _mm256_sub_ps(_mm256_loadu_ps(x + 0),       _mm256_load_ps(dst +  0)));
        _mm256_store_ps(dst +  8, _mm256_sub_ps(_mm256_loadu_ps(x + 8),       _mm256_load_ps(dst +  8)));
        _mm256_store_ps(dst + 16, _mm256_sub_ps(_mm256_loadu_ps(x + ldx + 0), _mm256_load_ps(dst + 16)));
        _mm256_store_ps(dst + 24, _mm256_sub_ps(_mm256_loadu_ps(x + ldx + 8), _mm256_load_ps(dst + 24)));
        __m256 u0 = _mm256_sub_ps(_mm256_loadu_ps(x + 2 * ldx + 0), _mm256_load_ps(dst + 32));
        __m256 u1 = _mm256_sub_ps(_mm256_loadu_ps(x + 2 * ldx + 8), _mm256_load_ps(dst + 40));
        __m256 v0 = _mm256_sub_ps(_mm256_loadu_ps(x + 3 * ldx + 0), _mm256_load_ps(dst + 48));
        __m256 v1 = _mm256_sub_ps(_mm256_loadu_ps(x + 3 * ldx + 8), _mm256_load_ps(dst + 56));
        _mm256_store_ps(dst + 32, u0); _mm256_store_ps(dst + 40, u1);
        _mm256_store_ps(dst + 48, v0); _mm256_store_ps(dst + 56, v1);
        lo = _mm256_fnmadd_ps(u0, v0, lo); hi = _mm256_fnmadd_ps(u1, v1, hi);
        x += 4 * ldx; dst += 64;
    }
    _mm256_store_ps(ne + 0, lo); _mm256_store_ps(ne + 8, hi);
}

static __attribute__((noinline)) void sub_packed_minus_row_ssp(float * restrict dst, const float * restrict Ycol, int ldy, float * restrict ne) {
    const float *y = Ycol;
    __m256 lo = _mm256_setzero_ps(), hi = lo;
    for (int g = 0; g < 32; ++g) {
        _mm256_store_ps(dst +  0, _mm256_sub_ps(_mm256_load_ps(dst +  0), _mm256_loadu_ps(y + 0)));
        _mm256_store_ps(dst +  8, _mm256_sub_ps(_mm256_load_ps(dst +  8), _mm256_loadu_ps(y + 8)));
        _mm256_store_ps(dst + 16, _mm256_sub_ps(_mm256_load_ps(dst + 16), _mm256_loadu_ps(y + ldy + 0)));
        _mm256_store_ps(dst + 24, _mm256_sub_ps(_mm256_load_ps(dst + 24), _mm256_loadu_ps(y + ldy + 8)));
        __m256 u0 = _mm256_sub_ps(_mm256_load_ps(dst + 32), _mm256_loadu_ps(y + 2 * ldy + 0));
        __m256 u1 = _mm256_sub_ps(_mm256_load_ps(dst + 40), _mm256_loadu_ps(y + 2 * ldy + 8));
        __m256 v0 = _mm256_sub_ps(_mm256_load_ps(dst + 48), _mm256_loadu_ps(y + 3 * ldy + 0));
        __m256 v1 = _mm256_sub_ps(_mm256_load_ps(dst + 56), _mm256_loadu_ps(y + 3 * ldy + 8));
        _mm256_store_ps(dst + 32, u0); _mm256_store_ps(dst + 40, u1);
        _mm256_store_ps(dst + 48, v0); _mm256_store_ps(dst + 56, v1);
        lo = _mm256_fnmadd_ps(u0, v0, lo); hi = _mm256_fnmadd_ps(u1, v1, hi);
        y += 4 * ldy; dst += 64;
    }
    _mm256_store_ps(ne + 0, lo); _mm256_store_ps(ne + 8, hi);
}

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
    "vbroadcastss    0+" #oa "(%[a]), %%ymm12\n\t" \
    "vbroadcastss  512+" #oa "(%[a]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss 1024+" #oa "(%[a]), %%ymm14\n\t" \
    "vmovaps  -64(%[bp]), %%ymm10\n\t" \
    "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss 1536+" #oa "(%[a]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t" \
    "vmovaps  -32(%[bp]), %%ymm11\n\t" \
    "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t" \
    "vbroadcastss    4+" #oa "(%[a]), %%ymm12\n\t" \
    "vbroadcastss  516+" #oa "(%[a]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm10, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss 1028+" #oa "(%[a]), %%ymm14\n\t" \
    "vmovaps   64(%[bp]), %%ymm8\n\t" \
    "vfmadd231ps %%ymm11, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss 1540+" #oa "(%[a]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm10, %%ymm13, %%ymm2\n\t" \
    "vmovaps   96(%[bp]), %%ymm9\n\t" \
    "vfmadd231ps %%ymm11, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t" \
    "vmovaps    0(%[bp]), %%ymm10\n\t" \
    "vmovaps   32(%[bp]), %%ymm11\n\t" \
    TRK128_SWAP_ROW(   0, oa + 8, "ymm0", "ymm1") \
    TRK128_SWAP_ROW( 512, oa + 8, "ymm2", "ymm3") \
    TRK128_SWAP_ROW(1024, oa + 8, "ymm4", "ymm5") \
    TRK128_SWAP_ROW(1536, oa + 8, "ymm6", "ymm7") \
    "addq $256, %[bp]\n\t"

#define SSP128_CORE \
    "vmovaps   0(%[ne]), %%ymm8\n\t" "vmovaps  32(%[ne]), %%ymm9\n\t" \
    "vbroadcastss  0(%[xp]), %%ymm12\n\t" "vbroadcastss  4(%[xp]), %%ymm13\n\t" \
    "vsubps %%ymm12, %%ymm8, %%ymm0\n\t" "vbroadcastss  8(%[xp]), %%ymm14\n\t" \
    "vsubps %%ymm12, %%ymm9, %%ymm1\n\t" "vbroadcastss 12(%[xp]), %%ymm15\n\t" \
    "vsubps %%ymm13, %%ymm8, %%ymm2\n\t" "vsubps %%ymm13, %%ymm9, %%ymm3\n\t" \
    "vsubps %%ymm14, %%ymm8, %%ymm4\n\t" "vsubps %%ymm14, %%ymm9, %%ymm5\n\t" \
    "vsubps %%ymm15, %%ymm8, %%ymm6\n\t" "vsubps %%ymm15, %%ymm9, %%ymm7\n\t" \
    "movq $16, %[gcnt]\n\t" ".p2align 5\n\t" "1:\n\t" \
    SSP128_STEP(0) \
    SSP128_STEP(16) \
    "addq $32, %[a]\n\t" "decq %[gcnt]\n\t" "jnz 1b\n\t"

static __attribute__((noinline)) void run_panel_store(const float * restrict A128, const float * restrict Bp, float * restrict Ccol, int ldc, const float * restrict xi, const float * restrict ne) {
    long ldc_b = (long)ldc * 4;
    const float *a = A128, *bp = Bp + 32, *xp = xi;
    float *cp = Ccol;
    ptrdiff_t icnt = 32, gcnt = 0;
    __asm__ __volatile__ (
        ".p2align 5\n\t" "2:\n\t"
        SSP128_CORE
        "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "addq $1536, %[a]\n\t" "subq $8192, %[bp]\n\t" "addq $16, %[xp]\n\t"
        "decq %[icnt]\n\t" "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
        : [ldc] "r"(ldc_b), [ne] "r"(ne)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
    );
}

static __attribute__((noinline)) void run_panel_sub(const float * restrict A128, const float * restrict Bp, float * restrict Ccol, int ldc, const float * restrict xi, const float * restrict ne) {
    long ldc_b = (long)ldc * 4;
    const float *a = A128, *bp = Bp + 32, *xp = xi;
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
        "addq $1536, %[a]\n\t" "subq $8192, %[bp]\n\t" "addq $16, %[xp]\n\t"
        "decq %[icnt]\n\t" "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
        : [ldc] "r"(ldc_b), [ne] "r"(ne)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
    );
}

static __attribute__((noinline)) void run_panel_addx(const float * restrict A128, const float * restrict Bp, float * restrict Ccol, int ldc, const float * restrict xi, const float * restrict ne, const float * restrict Xcol) {
    long ldc_b = (long)ldc * 4;
    const float *a = A128, *bp = Bp + 32, *xp = xi, *xsrc = Xcol;
    float *cp = Ccol;
    ptrdiff_t icnt = 32, gcnt = 0;
    __asm__ __volatile__ (
        ".p2align 5\n\t" "2:\n\t"
        SSP128_CORE
        "vaddps    0(%[x]), %%ymm0, %%ymm0\n\t" "vaddps   32(%[x]), %%ymm1, %%ymm1\n\t"
        "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vaddps  512(%[x]), %%ymm2, %%ymm2\n\t" "vaddps  544(%[x]), %%ymm3, %%ymm3\n\t"
        "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vaddps 1024(%[x]), %%ymm4, %%ymm4\n\t" "vaddps 1056(%[x]), %%ymm5, %%ymm5\n\t"
        "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vaddps 1536(%[x]), %%ymm6, %%ymm6\n\t" "vaddps 1568(%[x]), %%ymm7, %%ymm7\n\t"
        "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "addq $2048, %[x]\n\t" "addq $1536, %[a]\n\t" "subq $8192, %[bp]\n\t" "addq $16, %[xp]\n\t"
        "decq %[icnt]\n\t" "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [x] "+&r"(xsrc), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
        : [ldc] "r"(ldc_b), [ne] "r"(ne)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
    );
}

static struct {float p[7][128*128+16]; float xi[7][128+16];} left __attribute__((aligned(64)));
static __attribute__((noinline)) void prepare_left(const float *a, int lda) {
    for (int i=0; i<128; i+=4) {
        __m256 xi[7] = {0};
        for(int k=0; k<128; k+=8) {
            __m256 v[7][4];
            {
                const float *row=a+(i+0)*lda+k;
                __m256 a11=_mm256_loadu_ps(row), a12=_mm256_loadu_ps(row+128);
                __m256 a21=_mm256_loadu_ps(row+128*lda), a22=_mm256_loadu_ps(row+128*lda+128);
                __m256 s1=_mm256_add_ps(a21,a22), s2=_mm256_sub_ps(s1,a11);
                v[0][0]=_mm256_sub_ps(a11,a21);
                _mm256_store_ps(left.p[0]+(i+0)*128+k,v[0][0]);
                v[1][0]=s1;
                _mm256_store_ps(left.p[1]+(i+0)*128+k,v[1][0]);
                v[2][0]=s2;
                _mm256_store_ps(left.p[2]+(i+0)*128+k,v[2][0]);
                v[3][0]=_mm256_sub_ps(a12,s2);
                _mm256_store_ps(left.p[3]+(i+0)*128+k,v[3][0]);
                v[4][0]=a11;
                _mm256_store_ps(left.p[4]+(i+0)*128+k,v[4][0]);
                v[5][0]=a22;
                _mm256_store_ps(left.p[5]+(i+0)*128+k,v[5][0]);
                v[6][0]=a12;
                _mm256_store_ps(left.p[6]+(i+0)*128+k,v[6][0]);
            }
            {
                const float *row=a+(i+1)*lda+k;
                __m256 a11=_mm256_loadu_ps(row), a12=_mm256_loadu_ps(row+128);
                __m256 a21=_mm256_loadu_ps(row+128*lda), a22=_mm256_loadu_ps(row+128*lda+128);
                __m256 s1=_mm256_add_ps(a21,a22), s2=_mm256_sub_ps(s1,a11);
                v[0][1]=_mm256_sub_ps(a11,a21);
                _mm256_store_ps(left.p[0]+(i+1)*128+k,v[0][1]);
                v[1][1]=s1;
                _mm256_store_ps(left.p[1]+(i+1)*128+k,v[1][1]);
                v[2][1]=s2;
                _mm256_store_ps(left.p[2]+(i+1)*128+k,v[2][1]);
                v[3][1]=_mm256_sub_ps(a12,s2);
                _mm256_store_ps(left.p[3]+(i+1)*128+k,v[3][1]);
                v[4][1]=a11;
                _mm256_store_ps(left.p[4]+(i+1)*128+k,v[4][1]);
                v[5][1]=a22;
                _mm256_store_ps(left.p[5]+(i+1)*128+k,v[5][1]);
                v[6][1]=a12;
                _mm256_store_ps(left.p[6]+(i+1)*128+k,v[6][1]);
            }
            {
                const float *row=a+(i+2)*lda+k;
                __m256 a11=_mm256_loadu_ps(row), a12=_mm256_loadu_ps(row+128);
                __m256 a21=_mm256_loadu_ps(row+128*lda), a22=_mm256_loadu_ps(row+128*lda+128);
                __m256 s1=_mm256_add_ps(a21,a22), s2=_mm256_sub_ps(s1,a11);
                v[0][2]=_mm256_sub_ps(a11,a21);
                _mm256_store_ps(left.p[0]+(i+2)*128+k,v[0][2]);
                v[1][2]=s1;
                _mm256_store_ps(left.p[1]+(i+2)*128+k,v[1][2]);
                v[2][2]=s2;
                _mm256_store_ps(left.p[2]+(i+2)*128+k,v[2][2]);
                v[3][2]=_mm256_sub_ps(a12,s2);
                _mm256_store_ps(left.p[3]+(i+2)*128+k,v[3][2]);
                v[4][2]=a11;
                _mm256_store_ps(left.p[4]+(i+2)*128+k,v[4][2]);
                v[5][2]=a22;
                _mm256_store_ps(left.p[5]+(i+2)*128+k,v[5][2]);
                v[6][2]=a12;
                _mm256_store_ps(left.p[6]+(i+2)*128+k,v[6][2]);
            }
            {
                const float *row=a+(i+3)*lda+k;
                __m256 a11=_mm256_loadu_ps(row), a12=_mm256_loadu_ps(row+128);
                __m256 a21=_mm256_loadu_ps(row+128*lda), a22=_mm256_loadu_ps(row+128*lda+128);
                __m256 s1=_mm256_add_ps(a21,a22), s2=_mm256_sub_ps(s1,a11);
                v[0][3]=_mm256_sub_ps(a11,a21);
                _mm256_store_ps(left.p[0]+(i+3)*128+k,v[0][3]);
                v[1][3]=s1;
                _mm256_store_ps(left.p[1]+(i+3)*128+k,v[1][3]);
                v[2][3]=s2;
                _mm256_store_ps(left.p[2]+(i+3)*128+k,v[2][3]);
                v[3][3]=_mm256_sub_ps(a12,s2);
                _mm256_store_ps(left.p[3]+(i+3)*128+k,v[3][3]);
                v[4][3]=a11;
                _mm256_store_ps(left.p[4]+(i+3)*128+k,v[4][3]);
                v[5][3]=a22;
                _mm256_store_ps(left.p[5]+(i+3)*128+k,v[5][3]);
                v[6][3]=a12;
                _mm256_store_ps(left.p[6]+(i+3)*128+k,v[6][3]);
            }
            for(int p=0; p<7; ++p){
                __m256 lo=_mm256_shuffle_ps(v[p][0],v[p][1],0xee), hi=_mm256_shuffle_ps(v[p][2],v[p][3],0xee);
                xi[p]=_mm256_fmadd_ps(_mm256_shuffle_ps(lo,hi,0x88),_mm256_shuffle_ps(lo,hi,0xdd),xi[p]);
            }
        }
        for(int p=0; p<7; ++p)
            _mm_store_ps(left.xi[p]+i,_mm_add_ps(_mm256_castps256_ps128(xi[p]), _mm256_extractf128_ps(xi[p],1)));
    }
}
static __attribute__((noinline)) void strassen_256(const float *A,int lda,const float *B,int ldb,float *C,int ldc){
        const float *A11 = A, *A12 = A + 128, *A21 = A + 128 * lda, *A22 = A21 + 128;
        const float *B11 = B, *B12 = B + 128, *B21 = B + 128 * ldb, *B22 = B21 + 128;
        float *C11 = C, *C12 = C + 128, *C21 = C + 128 * ldc, *C22 = C21 + 128;

        prepare_left(A,lda);
        enum { GROUP=4 };
        for(int base=0;base<8;base+=GROUP){

        for (int jb = base; jb < base + GROUP; ++jb) {
            sub_pack_panel_ssp(B22 + jb * 16, ldb, B12 + jb * 16, ldb, ws256s4.Bp, ws256s4.neg_eta);
            run_panel_store(left.p[0], ws256s4.Bp, C21 + jb * 16, ldc, left.xi[0], ws256s4.neg_eta);
        }


        for (int jb = base; jb < base + GROUP; ++jb) {
            float *yp = ws256s4.Yb + jb * BP16_STRIDE;
            sub_pack_panel_ssp(B12 + jb * 16, ldb, B11 + jb * 16, ldb, yp, ws256s4.neg_eta);
            run_panel_store(left.p[1], yp, C22 + jb * 16, ldc, left.xi[1], ws256s4.neg_eta);
        }


        for (int jb = base; jb < base + GROUP; ++jb) {
            float *yp = ws256s4.Yb + jb * BP16_STRIDE;
            sub_row_minus_packed_ssp(B22 + jb * 16, ldb, yp, ws256s4.neg_eta);
            run_panel_store(left.p[2], yp, C12 + jb * 16, ldc, left.xi[2], ws256s4.neg_eta);
        }


        for (int jb = base; jb < base + GROUP; ++jb) {
            pack_panel_ssp(B22 + jb * 16, ldb, ws256s4.Bp, ws256s4.neg_eta);
            run_panel_store(left.p[3], ws256s4.Bp, C11 + jb * 16, ldc, left.xi[3], ws256s4.neg_eta);
        }


        for (int jb = base; jb < base + GROUP; ++jb) {
            pack_panel_ssp(B11 + jb * 16, ldb, ws256s4.Bp, ws256s4.neg_eta);
            run_panel_store(left.p[4], ws256s4.Bp, ws256s4.Xb + jb * 16, 128, left.xi[4], ws256s4.neg_eta);
        }

        for (int i = 0; i < 128; ++i) {
            const float *x = ws256s4.Xb + (size_t)i * 128;
            float *c11 = C11 + (size_t)i * ldc, *c12 = C12 + (size_t)i * ldc;
            float *c21 = C21 + (size_t)i * ldc, *c22 = C22 + (size_t)i * ldc;
            for (int j = base*16; j < (base+GROUP)*16; j += 16) {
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


        for (int jb = base; jb < base + GROUP; ++jb) {
            float *yp = ws256s4.Yb + jb * BP16_STRIDE;
            sub_packed_minus_row_ssp(yp, B21 + jb * 16, ldb, ws256s4.neg_eta);
            run_panel_sub(left.p[5], yp, C21 + jb * 16, ldc, left.xi[5], ws256s4.neg_eta);
        }


        for (int jb = base; jb < base + GROUP; ++jb) {
            pack_panel_ssp(B21 + jb * 16, ldb, ws256s4.Bp, ws256s4.neg_eta);
            run_panel_addx(left.p[6], ws256s4.Bp, C11 + jb * 16, ldc, left.xi[6], ws256s4.neg_eta, ws256s4.Xb + jb * 16);
        }
        }
}

static struct { float Xb0[256*256]; float pad[16]; float Yb0[256*256]; } outer_store __attribute__((aligned(64)));
static void strassen_512(const float * restrict A, const float * restrict B, float * restrict C) {
    const int lda = 512, ldb = 512, ldc = 512;
    const float *A11 = A, *A12 = A + 256, *A21 = A + 256 * 512, *A22 = A21 + 256;
    const float *B11 = B, *B12 = B + 256, *B21 = B + 256 * 512, *B22 = B21 + 256;
    float *C11 = C, *C12 = C + 256, *C21 = C + 256 * 512, *C22 = C21 + 256;

    for (int i = 0; i < 256; ++i) {
        const float *a11 = A11 + i * 512, *a21 = A21 + i * 512;
        const float *b22 = B22 + i * 512, *b12 = B12 + i * 512;
        float *xb = outer_store.Xb0 + i * 256, *yb = outer_store.Yb0 + i * 256;
        for (int j = 0; j < 256; j += 16) {
            _mm256_store_ps(xb + j,     _mm256_sub_ps(_mm256_loadu_ps(a11 + j),     _mm256_loadu_ps(a21 + j)));
            _mm256_store_ps(xb + j + 8, _mm256_sub_ps(_mm256_loadu_ps(a11 + j + 8), _mm256_loadu_ps(a21 + j + 8)));
            _mm256_store_ps(yb + j,     _mm256_sub_ps(_mm256_loadu_ps(b22 + j),     _mm256_loadu_ps(b12 + j)));
            _mm256_store_ps(yb + j + 8, _mm256_sub_ps(_mm256_loadu_ps(b22 + j + 8), _mm256_loadu_ps(b12 + j + 8)));
        }
    }
    strassen_256(outer_store.Xb0, 256, outer_store.Yb0, 256, C21, ldc);

    for (int i = 0; i < 256; ++i) {
        const float *a21 = A21 + i * 512, *a22 = A22 + i * 512;
        const float *b12 = B12 + i * 512, *b11 = B11 + i * 512;
        float *xb = outer_store.Xb0 + i * 256, *yb = outer_store.Yb0 + i * 256;
        for (int j = 0; j < 256; j += 16) {
            _mm256_store_ps(xb + j,     _mm256_add_ps(_mm256_loadu_ps(a21 + j),     _mm256_loadu_ps(a22 + j)));
            _mm256_store_ps(xb + j + 8, _mm256_add_ps(_mm256_loadu_ps(a21 + j + 8), _mm256_loadu_ps(a22 + j + 8)));
            _mm256_store_ps(yb + j,     _mm256_sub_ps(_mm256_loadu_ps(b12 + j),     _mm256_loadu_ps(b11 + j)));
            _mm256_store_ps(yb + j + 8, _mm256_sub_ps(_mm256_loadu_ps(b12 + j + 8), _mm256_loadu_ps(b11 + j + 8)));
        }
    }
    strassen_256(outer_store.Xb0, 256, outer_store.Yb0, 256, C22, ldc);

    for (int i = 0; i < 256; ++i) {
        const float *a11 = A11 + i * 512, *b22 = B22 + i * 512;
        float *xb = outer_store.Xb0 + i * 256, *yb = outer_store.Yb0 + i * 256;
        for (int j = 0; j < 256; j += 16) {
            _mm256_store_ps(xb + j,     _mm256_sub_ps(_mm256_load_ps(xb + j),     _mm256_loadu_ps(a11 + j)));
            _mm256_store_ps(xb + j + 8, _mm256_sub_ps(_mm256_load_ps(xb + j + 8), _mm256_loadu_ps(a11 + j + 8)));
            _mm256_store_ps(yb + j,     _mm256_sub_ps(_mm256_loadu_ps(b22 + j),     _mm256_load_ps(yb + j)));
            _mm256_store_ps(yb + j + 8, _mm256_sub_ps(_mm256_loadu_ps(b22 + j + 8), _mm256_load_ps(yb + j + 8)));
        }
    }
    strassen_256(outer_store.Xb0, 256, outer_store.Yb0, 256, C12, ldc);

    for (int i = 0; i < 256; ++i) {
        const float *a12 = A12 + i * 512;
        float *xb = outer_store.Xb0 + i * 256;
        for (int j = 0; j < 256; j += 16) {
            _mm256_store_ps(xb + j,     _mm256_sub_ps(_mm256_loadu_ps(a12 + j),     _mm256_load_ps(xb + j)));
            _mm256_store_ps(xb + j + 8, _mm256_sub_ps(_mm256_loadu_ps(a12 + j + 8), _mm256_load_ps(xb + j + 8)));
        }
    }
    strassen_256(outer_store.Xb0, 256, B22, ldb, C11, ldc);

    strassen_256(A11, lda, B11, ldb, outer_store.Xb0, 256);

    for (int i = 0; i < 256; ++i) {
        const float *x = outer_store.Xb0 + (size_t)i * 256;
        const float *bs = B21 + (size_t)i * 512;
        float *t4 = outer_store.Yb0 + (size_t)i * 256;
        float *c11 = C11 + (size_t)i * ldc, *c12 = C12 + (size_t)i * ldc;
        float *c21 = C21 + (size_t)i * ldc, *c22 = C22 + (size_t)i * ldc;
        for (int j = 0; j < 256; j += 16) {
            _mm256_store_ps(t4 + j,     _mm256_sub_ps(_mm256_load_ps(t4 + j),     _mm256_loadu_ps(bs + j)));
            _mm256_store_ps(t4 + j + 8, _mm256_sub_ps(_mm256_load_ps(t4 + j + 8), _mm256_loadu_ps(bs + j + 8)));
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

    strassen_256(A22, lda, outer_store.Yb0, 256, C11, ldc);
    strassen_256(A12, lda, B21, ldb, outer_store.Yb0, 256);

    for (int i = 0; i < 256; ++i) {
        const float *x = outer_store.Xb0 + (size_t)i * 256, *y = outer_store.Yb0 + (size_t)i * 256;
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
