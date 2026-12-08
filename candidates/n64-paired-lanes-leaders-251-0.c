/* Extends kosters #251 at https://autoprize.org/api/submission?id=251.
   Interchange the two Winograd factors in alternating column lanes during B packing.
   A single 64-bit load broadcasts both adjacent A entries for each paired row. */
#include <stddef.h>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>

static float Bp64[64 * 16] __attribute__((aligned(64)));
static float xi64[64] __attribute__((aligned(64)));
static float neg_eta64[16] __attribute__((aligned(64)));

static inline __attribute__((always_inline)) void compute_xi_4rows_k42(
    const float * restrict A, float * restrict out) {
    __m256 a0 = _mm256_loadu_ps(A +   0), a1 = _mm256_loadu_ps(A +  64);
    __m256 a2 = _mm256_loadu_ps(A + 128), a3 = _mm256_loadu_ps(A + 192);
    __m256 p01 = _mm256_mul_ps(_mm256_shuffle_ps(a0, a1, 0x88), _mm256_shuffle_ps(a0, a1, 0xDD));
    __m256 p23 = _mm256_mul_ps(_mm256_shuffle_ps(a2, a3, 0x88), _mm256_shuffle_ps(a2, a3, 0xDD));
    for (int k = 8; k < 40; k += 8) {
        a0 = _mm256_loadu_ps(A +   0 + k); a1 = _mm256_loadu_ps(A +  64 + k);
        a2 = _mm256_loadu_ps(A + 128 + k); a3 = _mm256_loadu_ps(A + 192 + k);
        p01 = _mm256_fmadd_ps(_mm256_shuffle_ps(a0, a1, 0x88), _mm256_shuffle_ps(a0, a1, 0xDD), p01);
        p23 = _mm256_fmadd_ps(_mm256_shuffle_ps(a2, a3, 0x88), _mm256_shuffle_ps(a2, a3, 0xDD), p23);
    }
    __m128 s01 = _mm_add_ps(_mm256_castps256_ps128(p01), _mm256_extractf128_ps(p01, 1));
    __m128 s23 = _mm_add_ps(_mm256_castps256_ps128(p23), _mm256_extractf128_ps(p23, 1));
    __m128 sum40 = _mm_add_ps(_mm_shuffle_ps(s01, s23, 0x88), _mm_shuffle_ps(s01, s23, 0xDD));

    __m128 t0 = _mm_castpd_ps(_mm_loadl_pd(_mm_setzero_pd(), (const double *)(A +  40)));
    t0 = _mm_castpd_ps(_mm_loadh_pd(_mm_castps_pd(t0), (const double *)(A + 104)));
    __m128 t1 = _mm_castpd_ps(_mm_loadl_pd(_mm_setzero_pd(), (const double *)(A + 168)));
    t1 = _mm_castpd_ps(_mm_loadh_pd(_mm_castps_pd(t1), (const double *)(A + 232)));
    __m128 res = _mm_fmadd_ps(_mm_shuffle_ps(t0, t1, 0x88), _mm_shuffle_ps(t0, t1, 0xDD), sum40);
    _mm_store_ps(out, res);
}

static __attribute__((noinline)) void pack_b_and_eta_64(const float * restrict Bcol) {
    const float *bt = Bcol, *bs = Bcol + 42 * 64;
    float *dst = Bp64;
    __m256 e0 = _mm256_setzero_ps(), e1 = _mm256_setzero_ps();
    for (int g = 0; g < 10; ++g) {
        _mm256_store_ps(dst +  0, _mm256_loadu_ps(bs +   0));
        _mm256_store_ps(dst +  8, _mm256_loadu_ps(bs +   8));
        __m256 u0 = _mm256_loadu_ps(bt +   0), u1 = _mm256_loadu_ps(bt +   8);
        __m256 v0 = _mm256_loadu_ps(bt +  64), v1 = _mm256_loadu_ps(bt +  72);
        _mm256_store_ps(dst + 16, _mm256_blend_ps(u0,v0,0xaa)); _mm256_store_ps(dst + 24, _mm256_blend_ps(u1,v1,0xaa));
        _mm256_store_ps(dst + 32, _mm256_blend_ps(v0,u0,0xaa)); _mm256_store_ps(dst + 40, _mm256_blend_ps(v1,u1,0xaa));
        e0 = _mm256_fmadd_ps(u0, v0, e0); e1 = _mm256_fmadd_ps(u1, v1, e1);

        _mm256_store_ps(dst + 48, _mm256_loadu_ps(bs +  64));
        _mm256_store_ps(dst + 56, _mm256_loadu_ps(bs +  72));
        u0 = _mm256_loadu_ps(bt + 128); u1 = _mm256_loadu_ps(bt + 136);
        v0 = _mm256_loadu_ps(bt + 192); v1 = _mm256_loadu_ps(bt + 200);
        _mm256_store_ps(dst + 64, _mm256_blend_ps(u0,v0,0xaa)); _mm256_store_ps(dst + 72, _mm256_blend_ps(u1,v1,0xaa));
        _mm256_store_ps(dst + 80, _mm256_blend_ps(v0,u0,0xaa)); _mm256_store_ps(dst + 88, _mm256_blend_ps(v1,u1,0xaa));
        e0 = _mm256_fmadd_ps(u0, v0, e0); e1 = _mm256_fmadd_ps(u1, v1, e1);
        bt += 256; bs += 128; dst += 96;
    }
    _mm256_store_ps(dst +  0, _mm256_loadu_ps(bs +  0));
    _mm256_store_ps(dst +  8, _mm256_loadu_ps(bs +  8));
    __m256 u0 = _mm256_loadu_ps(bt +  0), u1 = _mm256_loadu_ps(bt +  8);
    __m256 v0 = _mm256_loadu_ps(bt + 64), v1 = _mm256_loadu_ps(bt + 72);
    _mm256_store_ps(dst + 16, _mm256_blend_ps(u0,v0,0xaa)); _mm256_store_ps(dst + 24, _mm256_blend_ps(u1,v1,0xaa));
    _mm256_store_ps(dst + 32, _mm256_blend_ps(v0,u0,0xaa)); _mm256_store_ps(dst + 40, _mm256_blend_ps(v1,u1,0xaa));
    e0 = _mm256_fmadd_ps(u0, v0, e0); e1 = _mm256_fmadd_ps(u1, v1, e1);
    _mm256_store_ps(dst + 48, _mm256_loadu_ps(bs + 64));
    _mm256_store_ps(dst + 56, _mm256_loadu_ps(bs + 72));
    __m256 z = _mm256_setzero_ps();
    _mm256_store_ps(neg_eta64 + 0, _mm256_sub_ps(z, e0));
    _mm256_store_ps(neg_eta64 + 8, _mm256_sub_ps(z, e1));
}

#define STD64_K(oa, ob) \
    "vmovaps " #ob "(%[bp]),    %%ymm8\n\t" \
    "vmovaps " #ob "+32(%[bp]), %%ymm9\n\t" \
    "vbroadcastss " #oa "(%[as]),     %%ymm12\n\t" \
    "vbroadcastss " #oa "+256(%[as]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss " #oa "+512(%[as]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss " #oa "+768(%[as]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t" \
    "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"

#define TRK64_ROW(ro, oa, c0, c1) \
    "vbroadcastsd " #ro "+" #oa "(%[at]), %%ymm12\n\t" \
    "vpermilps $0xb1, %%ymm12, %%ymm13\n\t" \
    "vaddps %%ymm10, %%ymm12, %%ymm14\n\t" \
    "vaddps %%ymm8,  %%ymm13, %%ymm15\n\t" \
    "vaddps %%ymm11, %%ymm12, %%ymm12\n\t" \
    "vaddps %%ymm9,  %%ymm13, %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%" c0 "\n\t" \
    "vfmadd231ps %%ymm13, %%ymm12, %%" c1 "\n\t"

#define TRK64_PAIR(oa, ob) \
    "vmovaps " #ob "(%[bp]),    %%ymm8\n\t" \
    "vmovaps " #ob "+32(%[bp]), %%ymm9\n\t" \
    "vmovaps " #ob "+64(%[bp]), %%ymm10\n\t" \
    "vmovaps " #ob "+96(%[bp]), %%ymm11\n\t" \
    TRK64_ROW(  0, oa, "ymm0", "ymm1") \
    TRK64_ROW(256, oa, "ymm2", "ymm3") \
    TRK64_ROW(512, oa, "ymm4", "ymm5") \
    TRK64_ROW(768, oa, "ymm6", "ymm7")
#endif

static __attribute__((noinline, cold)) void gemm_fallback(
    const float * restrict A, const float * restrict B, float * restrict C, int M, int N, int K) {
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

__attribute__((aligned(64)))
void challenge_gemm(const float * restrict A, const float * restrict B, float * restrict C, int M, int N, int K) {
#if defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 64) | (N ^ 64) | (K ^ 64)) == 0, 1)) {
        for (int i = 0; i < 64; i += 4) compute_xi_4rows_k42(A + i * 64, xi64 + i);

        #pragma GCC unroll 1
        for (int jc = 0; jc < 64; jc += 16) {
            pack_b_and_eta_64(B + jc);
            const float *at = A, *as = A + 42, *bp = Bp64, *xp = xi64;
            float *cp = C + jc;
            ptrdiff_t icnt = 16, gcnt = 0;
            __asm__ __volatile__ (
                ".p2align 5\n\t" "2:\n\t"
                "vmovaps   0(%[ne]), %%ymm8\n\t"  "vmovaps  32(%[ne]), %%ymm9\n\t"
                "vbroadcastss  0(%[xp]), %%ymm12\n\t" "vbroadcastss  4(%[xp]), %%ymm13\n\t"
                "vsubps %%ymm12, %%ymm8, %%ymm0\n\t" "vsubps %%ymm12, %%ymm9, %%ymm1\n\t"
                "vbroadcastss  8(%[xp]), %%ymm14\n\t"
                "vsubps %%ymm13, %%ymm8, %%ymm2\n\t" "vsubps %%ymm13, %%ymm9, %%ymm3\n\t"
                "vbroadcastss 12(%[xp]), %%ymm15\n\t"
                "vsubps %%ymm14, %%ymm8, %%ymm4\n\t" "vsubps %%ymm14, %%ymm9, %%ymm5\n\t"
                "vsubps %%ymm15, %%ymm8, %%ymm6\n\t" "vsubps %%ymm15, %%ymm9, %%ymm7\n\t"
                "movq $5, %[gcnt]\n\t"
                ".p2align 5\n\t" "1:\n\t"
                STD64_K( 0,   0) TRK64_PAIR( 0,  64) STD64_K( 4, 192) TRK64_PAIR( 8, 256)
                STD64_K( 8, 384) TRK64_PAIR(16, 448) STD64_K(12, 576) TRK64_PAIR(24, 640)
                "addq $32,  %[at]\n\t" "addq $16,  %[as]\n\t" "addq $768, %[bp]\n\t"
                "decq %[gcnt]\n\t" "jnz 1b\n\t"
                STD64_K(0, 0) TRK64_PAIR(0, 64) STD64_K(4, 192)
                "vmovups %%ymm0,   0(%[cp])\n\t" "vmovups %%ymm1,  32(%[cp])\n\t"
                "vmovups %%ymm2, 256(%[cp])\n\t" "vmovups %%ymm3, 288(%[cp])\n\t"
                "vmovups %%ymm4, 512(%[cp])\n\t" "vmovups %%ymm5, 544(%[cp])\n\t"
                "vmovups %%ymm6, 768(%[cp])\n\t" "vmovups %%ymm7, 800(%[cp])\n\t"
                "addq $864, %[at]\n\t" "addq $944, %[as]\n\t" "subq $3840, %[bp]\n\t"
                "addq $16,  %[xp]\n\t" "addq $1024, %[cp]\n\t"
                "decq %[icnt]\n\t" "jnz 2b\n\t"
                : [at] "+r"(at), [as] "+r"(as), [bp] "+r"(bp), [xp] "+r"(xp), [cp] "+r"(cp), [icnt] "+r"(icnt), [gcnt] "+r"(gcnt)
                : [ne] "r"(neg_eta64)
                : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
                  "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
            );
        }
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}
