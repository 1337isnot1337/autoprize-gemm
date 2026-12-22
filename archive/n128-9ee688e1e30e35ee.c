/* The seven Strassen products add/subtract B quadrants in panel construction and combine vector results directly into output quadrants. */
/* Cinna Davis. Uses a stride-specialized version of kosters' AutoPrize #251 64-wide microkernel, https://autoprize.org/api/submission?id=251, as the seven children of a 128-wide Strassen-Winograd product. */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((cold,noinline)) void rectangular(const float *a, const float *b, float *c,
                                                       int m, int n, int k) {
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            float s = 0;
            for (int p = 0; p < k; ++p) s += a[(size_t)i*k+p] * b[(size_t)p*n+j];
            c[(size_t)i*n+j] = s;
        }
    }
}
static float Bp64[64 * 16] __attribute__((aligned(64)));
static float xi64[64] __attribute__((aligned(64)));
static float neg_eta64[16] __attribute__((aligned(64)));

static inline __attribute__((always_inline)) void row_64(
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

#define STD64(oa, ob) \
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

#define ROW64(ro, oa, c0, c1) \
    "vbroadcastss " #ro "+" #oa "(%[at]),   %%ymm12\n\t" \
    "vbroadcastss " #ro "+" #oa "+4(%[at]), %%ymm13\n\t" \
    "vaddps %%ymm10, %%ymm12, %%ymm14\n\t" \
    "vaddps %%ymm8,  %%ymm13, %%ymm15\n\t" \
    "vaddps %%ymm11, %%ymm12, %%ymm12\n\t" \
    "vaddps %%ymm9,  %%ymm13, %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%" c0 "\n\t" \
    "vfmadd231ps %%ymm13, %%ymm12, %%" c1 "\n\t"

#define PAIR64(oa, ob) \
    "vmovaps " #ob "(%[bp]),    %%ymm8\n\t" \
    "vmovaps " #ob "+32(%[bp]), %%ymm9\n\t" \
    "vmovaps " #ob "+64(%[bp]), %%ymm10\n\t" \
    "vmovaps " #ob "+96(%[bp]), %%ymm11\n\t" \
    ROW64(  0, oa, "ymm0", "ymm1") \
    ROW64(256, oa, "ymm2", "ymm3") \
    ROW64(512, oa, "ymm4", "ymm5") \
    ROW64(768, oa, "ymm6", "ymm7")

static inline __attribute__((always_inline)) void row_128(
    const float * restrict A, float * restrict out) {
    __m256 a0 = _mm256_loadu_ps(A +   0), a1 = _mm256_loadu_ps(A +  128);
    __m256 a2 = _mm256_loadu_ps(A + 256), a3 = _mm256_loadu_ps(A + 384);
    __m256 p01 = _mm256_mul_ps(_mm256_shuffle_ps(a0, a1, 0x88), _mm256_shuffle_ps(a0, a1, 0xDD));
    __m256 p23 = _mm256_mul_ps(_mm256_shuffle_ps(a2, a3, 0x88), _mm256_shuffle_ps(a2, a3, 0xDD));
    for (int k = 8; k < 40; k += 8) {
        a0 = _mm256_loadu_ps(A +   0 + k); a1 = _mm256_loadu_ps(A +  128 + k);
        a2 = _mm256_loadu_ps(A + 256 + k); a3 = _mm256_loadu_ps(A + 384 + k);
        p01 = _mm256_fmadd_ps(_mm256_shuffle_ps(a0, a1, 0x88), _mm256_shuffle_ps(a0, a1, 0xDD), p01);
        p23 = _mm256_fmadd_ps(_mm256_shuffle_ps(a2, a3, 0x88), _mm256_shuffle_ps(a2, a3, 0xDD), p23);
    }
    __m128 s01 = _mm_add_ps(_mm256_castps256_ps128(p01), _mm256_extractf128_ps(p01, 1));
    __m128 s23 = _mm_add_ps(_mm256_castps256_ps128(p23), _mm256_extractf128_ps(p23, 1));
    __m128 sum40 = _mm_add_ps(_mm_shuffle_ps(s01, s23, 0x88), _mm_shuffle_ps(s01, s23, 0xDD));

    __m128 t0 = _mm_castpd_ps(_mm_loadl_pd(_mm_setzero_pd(), (const double *)(A +  40)));
    t0 = _mm_castpd_ps(_mm_loadh_pd(_mm_castps_pd(t0), (const double *)(A + 168)));
    __m128 t1 = _mm_castpd_ps(_mm_loadl_pd(_mm_setzero_pd(), (const double *)(A + 296)));
    t1 = _mm_castpd_ps(_mm_loadh_pd(_mm_castps_pd(t1), (const double *)(A + 424)));
    __m128 res = _mm_fmadd_ps(_mm_shuffle_ps(t0, t1, 0x88), _mm_shuffle_ps(t0, t1, 0xDD), sum40);
    _mm_store_ps(out, res);
}

#define STD128(oa, ob) \
    "vmovaps " #ob "(%[bp]),    %%ymm8\n\t" \
    "vmovaps " #ob "+32(%[bp]), %%ymm9\n\t" \
    "vbroadcastss " #oa "(%[as]),     %%ymm12\n\t" \
    "vbroadcastss " #oa "+512(%[as]), %%ymm13\n\t" \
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

#define ROW128(ro, oa, c0, c1) \
    "vbroadcastss " #ro "+" #oa "(%[at]),   %%ymm12\n\t" \
    "vbroadcastss " #ro "+" #oa "+4(%[at]), %%ymm13\n\t" \
    "vaddps %%ymm10, %%ymm12, %%ymm14\n\t" \
    "vaddps %%ymm8,  %%ymm13, %%ymm15\n\t" \
    "vaddps %%ymm11, %%ymm12, %%ymm12\n\t" \
    "vaddps %%ymm9,  %%ymm13, %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%" c0 "\n\t" \
    "vfmadd231ps %%ymm13, %%ymm12, %%" c1 "\n\t"

#define PAIR128(oa, ob) \
    "vmovaps " #ob "(%[bp]),    %%ymm8\n\t" \
    "vmovaps " #ob "+32(%[bp]), %%ymm9\n\t" \
    "vmovaps " #ob "+64(%[bp]), %%ymm10\n\t" \
    "vmovaps " #ob "+96(%[bp]), %%ymm11\n\t" \
    ROW128(  0, oa, "ymm0", "ymm1") \
    ROW128(512, oa, "ymm2", "ymm3") \
    ROW128(1024, oa, "ymm4", "ymm5") \
    ROW128(1536, oa, "ymm6", "ymm7")

static __attribute__((noinline)) void pack_one(const float *Bcol, ptrdiff_t delta) {
    const float *bt = Bcol, *bs = Bcol + 42 * 128;
    float *dst = Bp64;
    __m256 e0 = _mm256_setzero_ps(), e1 = _mm256_setzero_ps();
    for (int g = 0; g < 10; ++g) {
        _mm256_store_ps(dst +  0, _mm256_loadu_ps(bs +   0));
        _mm256_store_ps(dst +  8, _mm256_loadu_ps(bs +   8));
        __m256 u0 = _mm256_loadu_ps(bt +   0), u1 = _mm256_loadu_ps(bt +   8);
        __m256 v0 = _mm256_loadu_ps(bt +  128), v1 = _mm256_loadu_ps(bt +  136);
        _mm256_store_ps(dst + 16, u0); _mm256_store_ps(dst + 24, u1);
        _mm256_store_ps(dst + 32, v0); _mm256_store_ps(dst + 40, v1);
        e0 = _mm256_fmadd_ps(u0, v0, e0); e1 = _mm256_fmadd_ps(u1, v1, e1);

        _mm256_store_ps(dst + 48, _mm256_loadu_ps(bs +  128));
        _mm256_store_ps(dst + 56, _mm256_loadu_ps(bs +  136));
        u0 = _mm256_loadu_ps(bt + 256); u1 = _mm256_loadu_ps(bt + 264);
        v0 = _mm256_loadu_ps(bt + 384); v1 = _mm256_loadu_ps(bt + 392);
        _mm256_store_ps(dst + 64, u0); _mm256_store_ps(dst + 72, u1);
        _mm256_store_ps(dst + 80, v0); _mm256_store_ps(dst + 88, v1);
        e0 = _mm256_fmadd_ps(u0, v0, e0); e1 = _mm256_fmadd_ps(u1, v1, e1);
        bt += 512; bs += 256; dst += 96;
    }
    _mm256_store_ps(dst +  0, _mm256_loadu_ps(bs +  0));
    _mm256_store_ps(dst +  8, _mm256_loadu_ps(bs +  8));
    __m256 u0 = _mm256_loadu_ps(bt +  0), u1 = _mm256_loadu_ps(bt +  8);
    __m256 v0 = _mm256_loadu_ps(bt + 128), v1 = _mm256_loadu_ps(bt + 136);
    _mm256_store_ps(dst + 16, u0); _mm256_store_ps(dst + 24, u1);
    _mm256_store_ps(dst + 32, v0); _mm256_store_ps(dst + 40, v1);
    e0 = _mm256_fmadd_ps(u0, v0, e0); e1 = _mm256_fmadd_ps(u1, v1, e1);
    _mm256_store_ps(dst + 48, _mm256_loadu_ps(bs + 128));
    _mm256_store_ps(dst + 56, _mm256_loadu_ps(bs + 136));
    __m256 z = _mm256_setzero_ps();
    _mm256_store_ps(neg_eta64 + 0, _mm256_sub_ps(z, e0));
    _mm256_store_ps(neg_eta64 + 8, _mm256_sub_ps(z, e1));
}

static __attribute__((noinline)) void pack_plus(const float *Bcol, ptrdiff_t delta) {
    const float *bt = Bcol, *bs = Bcol + 42 * 128;
    float *dst = Bp64;
    __m256 e0 = _mm256_setzero_ps(), e1 = _mm256_setzero_ps();
    for (int g = 0; g < 10; ++g) {
        _mm256_store_ps(dst +  0, _mm256_add_ps(_mm256_loadu_ps(bs +   0),_mm256_loadu_ps(bs +   0+delta)));
        _mm256_store_ps(dst +  8, _mm256_add_ps(_mm256_loadu_ps(bs +   8),_mm256_loadu_ps(bs +   8+delta)));
        __m256 u0 = _mm256_add_ps(_mm256_loadu_ps(bt +   0),_mm256_loadu_ps(bt +   0+delta)), u1 = _mm256_add_ps(_mm256_loadu_ps(bt +   8),_mm256_loadu_ps(bt +   8+delta));
        __m256 v0 = _mm256_add_ps(_mm256_loadu_ps(bt +  128),_mm256_loadu_ps(bt +  128+delta)), v1 = _mm256_add_ps(_mm256_loadu_ps(bt +  136),_mm256_loadu_ps(bt +  136+delta));
        _mm256_store_ps(dst + 16, u0); _mm256_store_ps(dst + 24, u1);
        _mm256_store_ps(dst + 32, v0); _mm256_store_ps(dst + 40, v1);
        e0 = _mm256_fmadd_ps(u0, v0, e0); e1 = _mm256_fmadd_ps(u1, v1, e1);

        _mm256_store_ps(dst + 48, _mm256_add_ps(_mm256_loadu_ps(bs +  128),_mm256_loadu_ps(bs +  128+delta)));
        _mm256_store_ps(dst + 56, _mm256_add_ps(_mm256_loadu_ps(bs +  136),_mm256_loadu_ps(bs +  136+delta)));
        u0 = _mm256_add_ps(_mm256_loadu_ps(bt + 256),_mm256_loadu_ps(bt + 256+delta)); u1 = _mm256_add_ps(_mm256_loadu_ps(bt + 264),_mm256_loadu_ps(bt + 264+delta));
        v0 = _mm256_add_ps(_mm256_loadu_ps(bt + 384),_mm256_loadu_ps(bt + 384+delta)); v1 = _mm256_add_ps(_mm256_loadu_ps(bt + 392),_mm256_loadu_ps(bt + 392+delta));
        _mm256_store_ps(dst + 64, u0); _mm256_store_ps(dst + 72, u1);
        _mm256_store_ps(dst + 80, v0); _mm256_store_ps(dst + 88, v1);
        e0 = _mm256_fmadd_ps(u0, v0, e0); e1 = _mm256_fmadd_ps(u1, v1, e1);
        bt += 512; bs += 256; dst += 96;
    }
    _mm256_store_ps(dst +  0, _mm256_add_ps(_mm256_loadu_ps(bs +  0),_mm256_loadu_ps(bs +  0+delta)));
    _mm256_store_ps(dst +  8, _mm256_add_ps(_mm256_loadu_ps(bs +  8),_mm256_loadu_ps(bs +  8+delta)));
    __m256 u0 = _mm256_add_ps(_mm256_loadu_ps(bt +  0),_mm256_loadu_ps(bt +  0+delta)), u1 = _mm256_add_ps(_mm256_loadu_ps(bt +  8),_mm256_loadu_ps(bt +  8+delta));
    __m256 v0 = _mm256_add_ps(_mm256_loadu_ps(bt + 128),_mm256_loadu_ps(bt + 128+delta)), v1 = _mm256_add_ps(_mm256_loadu_ps(bt + 136),_mm256_loadu_ps(bt + 136+delta));
    _mm256_store_ps(dst + 16, u0); _mm256_store_ps(dst + 24, u1);
    _mm256_store_ps(dst + 32, v0); _mm256_store_ps(dst + 40, v1);
    e0 = _mm256_fmadd_ps(u0, v0, e0); e1 = _mm256_fmadd_ps(u1, v1, e1);
    _mm256_store_ps(dst + 48, _mm256_add_ps(_mm256_loadu_ps(bs + 128),_mm256_loadu_ps(bs + 128+delta)));
    _mm256_store_ps(dst + 56, _mm256_add_ps(_mm256_loadu_ps(bs + 136),_mm256_loadu_ps(bs + 136+delta)));
    __m256 z = _mm256_setzero_ps();
    _mm256_store_ps(neg_eta64 + 0, _mm256_sub_ps(z, e0));
    _mm256_store_ps(neg_eta64 + 8, _mm256_sub_ps(z, e1));
}

static __attribute__((noinline)) void pack_minus(const float *Bcol, ptrdiff_t delta) {
    const float *bt = Bcol, *bs = Bcol + 42 * 128;
    float *dst = Bp64;
    __m256 e0 = _mm256_setzero_ps(), e1 = _mm256_setzero_ps();
    for (int g = 0; g < 10; ++g) {
        _mm256_store_ps(dst +  0, _mm256_sub_ps(_mm256_loadu_ps(bs +   0),_mm256_loadu_ps(bs +   0+delta)));
        _mm256_store_ps(dst +  8, _mm256_sub_ps(_mm256_loadu_ps(bs +   8),_mm256_loadu_ps(bs +   8+delta)));
        __m256 u0 = _mm256_sub_ps(_mm256_loadu_ps(bt +   0),_mm256_loadu_ps(bt +   0+delta)), u1 = _mm256_sub_ps(_mm256_loadu_ps(bt +   8),_mm256_loadu_ps(bt +   8+delta));
        __m256 v0 = _mm256_sub_ps(_mm256_loadu_ps(bt +  128),_mm256_loadu_ps(bt +  128+delta)), v1 = _mm256_sub_ps(_mm256_loadu_ps(bt +  136),_mm256_loadu_ps(bt +  136+delta));
        _mm256_store_ps(dst + 16, u0); _mm256_store_ps(dst + 24, u1);
        _mm256_store_ps(dst + 32, v0); _mm256_store_ps(dst + 40, v1);
        e0 = _mm256_fmadd_ps(u0, v0, e0); e1 = _mm256_fmadd_ps(u1, v1, e1);

        _mm256_store_ps(dst + 48, _mm256_sub_ps(_mm256_loadu_ps(bs +  128),_mm256_loadu_ps(bs +  128+delta)));
        _mm256_store_ps(dst + 56, _mm256_sub_ps(_mm256_loadu_ps(bs +  136),_mm256_loadu_ps(bs +  136+delta)));
        u0 = _mm256_sub_ps(_mm256_loadu_ps(bt + 256),_mm256_loadu_ps(bt + 256+delta)); u1 = _mm256_sub_ps(_mm256_loadu_ps(bt + 264),_mm256_loadu_ps(bt + 264+delta));
        v0 = _mm256_sub_ps(_mm256_loadu_ps(bt + 384),_mm256_loadu_ps(bt + 384+delta)); v1 = _mm256_sub_ps(_mm256_loadu_ps(bt + 392),_mm256_loadu_ps(bt + 392+delta));
        _mm256_store_ps(dst + 64, u0); _mm256_store_ps(dst + 72, u1);
        _mm256_store_ps(dst + 80, v0); _mm256_store_ps(dst + 88, v1);
        e0 = _mm256_fmadd_ps(u0, v0, e0); e1 = _mm256_fmadd_ps(u1, v1, e1);
        bt += 512; bs += 256; dst += 96;
    }
    _mm256_store_ps(dst +  0, _mm256_sub_ps(_mm256_loadu_ps(bs +  0),_mm256_loadu_ps(bs +  0+delta)));
    _mm256_store_ps(dst +  8, _mm256_sub_ps(_mm256_loadu_ps(bs +  8),_mm256_loadu_ps(bs +  8+delta)));
    __m256 u0 = _mm256_sub_ps(_mm256_loadu_ps(bt +  0),_mm256_loadu_ps(bt +  0+delta)), u1 = _mm256_sub_ps(_mm256_loadu_ps(bt +  8),_mm256_loadu_ps(bt +  8+delta));
    __m256 v0 = _mm256_sub_ps(_mm256_loadu_ps(bt + 128),_mm256_loadu_ps(bt + 128+delta)), v1 = _mm256_sub_ps(_mm256_loadu_ps(bt + 136),_mm256_loadu_ps(bt + 136+delta));
    _mm256_store_ps(dst + 16, u0); _mm256_store_ps(dst + 24, u1);
    _mm256_store_ps(dst + 32, v0); _mm256_store_ps(dst + 40, v1);
    e0 = _mm256_fmadd_ps(u0, v0, e0); e1 = _mm256_fmadd_ps(u1, v1, e1);
    _mm256_store_ps(dst + 48, _mm256_sub_ps(_mm256_loadu_ps(bs + 128),_mm256_loadu_ps(bs + 128+delta)));
    _mm256_store_ps(dst + 56, _mm256_sub_ps(_mm256_loadu_ps(bs + 136),_mm256_loadu_ps(bs + 136+delta)));
    __m256 z = _mm256_setzero_ps();
    _mm256_store_ps(neg_eta64 + 0, _mm256_sub_ps(z, e0));
    _mm256_store_ps(neg_eta64 + 8, _mm256_sub_ps(z, e1));
}

static __attribute__((always_inline)) inline void output_64(const float *A, const float *xp, float *c1,float *c2, int op1,int op2) {
    const float *at=A,*as=A+42,*bp=Bp64; ptrdiff_t gcnt=5;
    register __m256 v0 asm("ymm0");
    register __m256 v1 asm("ymm1");
    register __m256 v2 asm("ymm2");
    register __m256 v3 asm("ymm3");
    register __m256 v4 asm("ymm4");
    register __m256 v5 asm("ymm5");
    register __m256 v6 asm("ymm6");
    register __m256 v7 asm("ymm7");
    asm volatile(
        "vmovaps   0(%[ne]), %%ymm8\n\t"  "vmovaps  32(%[ne]), %%ymm9\n\t"
                "vbroadcastss  0(%[xp]), %%ymm12\n\t" "vbroadcastss  4(%[xp]), %%ymm13\n\t"
                "vsubps %%ymm12, %%ymm8, %%ymm0\n\t" "vsubps %%ymm12, %%ymm9, %%ymm1\n\t"
                "vbroadcastss  8(%[xp]), %%ymm14\n\t"
                "vsubps %%ymm13, %%ymm8, %%ymm2\n\t" "vsubps %%ymm13, %%ymm9, %%ymm3\n\t"
                "vbroadcastss 12(%[xp]), %%ymm15\n\t"
                "vsubps %%ymm14, %%ymm8, %%ymm4\n\t" "vsubps %%ymm14, %%ymm9, %%ymm5\n\t"
                "vsubps %%ymm15, %%ymm8, %%ymm6\n\t" "vsubps %%ymm15, %%ymm9, %%ymm7\n\t"
                
                ".p2align 5\n\t" "1:\n\t"
                STD64( 0,   0) PAIR64( 0,  64) STD64( 4, 192) PAIR64( 8, 256)
                STD64( 8, 384) PAIR64(16, 448) STD64(12, 576) PAIR64(24, 640)
                "addq $32,  %[at]\n\t" "addq $16,  %[as]\n\t" "addq $768, %[bp]\n\t"
                "decq %[gcnt]\n\t" "jnz 1b\n\t"
                STD64(0, 0) PAIR64(0, 64) STD64(4, 192)
                
        : "=v"(v0),"=v"(v1),"=v"(v2),"=v"(v3),"=v"(v4),"=v"(v5),"=v"(v6),"=v"(v7), [at] "+&r"(at),[as] "+&r"(as),[bp] "+&r"(bp),[gcnt] "+&r"(gcnt)
        : [ne] "r"(neg_eta64),[xp] "r"(xp)
        : "memory","cc","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15");
    if(op1==1) _mm256_storeu_ps(c1+0,v0);
    else if(op1==2) _mm256_storeu_ps(c1+0,_mm256_add_ps(_mm256_loadu_ps(c1+0),v0));
    else if(op1==3) _mm256_storeu_ps(c1+0,_mm256_sub_ps(_mm256_loadu_ps(c1+0),v0));
    if(op2==1) _mm256_storeu_ps(c2+0,v0);
    else if(op2==2) _mm256_storeu_ps(c2+0,_mm256_add_ps(_mm256_loadu_ps(c2+0),v0));
    else if(op2==3) _mm256_storeu_ps(c2+0,_mm256_sub_ps(_mm256_loadu_ps(c2+0),v0));
    if(op1==1) _mm256_storeu_ps(c1+8,v1);
    else if(op1==2) _mm256_storeu_ps(c1+8,_mm256_add_ps(_mm256_loadu_ps(c1+8),v1));
    else if(op1==3) _mm256_storeu_ps(c1+8,_mm256_sub_ps(_mm256_loadu_ps(c1+8),v1));
    if(op2==1) _mm256_storeu_ps(c2+8,v1);
    else if(op2==2) _mm256_storeu_ps(c2+8,_mm256_add_ps(_mm256_loadu_ps(c2+8),v1));
    else if(op2==3) _mm256_storeu_ps(c2+8,_mm256_sub_ps(_mm256_loadu_ps(c2+8),v1));
    if(op1==1) _mm256_storeu_ps(c1+128,v2);
    else if(op1==2) _mm256_storeu_ps(c1+128,_mm256_add_ps(_mm256_loadu_ps(c1+128),v2));
    else if(op1==3) _mm256_storeu_ps(c1+128,_mm256_sub_ps(_mm256_loadu_ps(c1+128),v2));
    if(op2==1) _mm256_storeu_ps(c2+128,v2);
    else if(op2==2) _mm256_storeu_ps(c2+128,_mm256_add_ps(_mm256_loadu_ps(c2+128),v2));
    else if(op2==3) _mm256_storeu_ps(c2+128,_mm256_sub_ps(_mm256_loadu_ps(c2+128),v2));
    if(op1==1) _mm256_storeu_ps(c1+136,v3);
    else if(op1==2) _mm256_storeu_ps(c1+136,_mm256_add_ps(_mm256_loadu_ps(c1+136),v3));
    else if(op1==3) _mm256_storeu_ps(c1+136,_mm256_sub_ps(_mm256_loadu_ps(c1+136),v3));
    if(op2==1) _mm256_storeu_ps(c2+136,v3);
    else if(op2==2) _mm256_storeu_ps(c2+136,_mm256_add_ps(_mm256_loadu_ps(c2+136),v3));
    else if(op2==3) _mm256_storeu_ps(c2+136,_mm256_sub_ps(_mm256_loadu_ps(c2+136),v3));
    if(op1==1) _mm256_storeu_ps(c1+256,v4);
    else if(op1==2) _mm256_storeu_ps(c1+256,_mm256_add_ps(_mm256_loadu_ps(c1+256),v4));
    else if(op1==3) _mm256_storeu_ps(c1+256,_mm256_sub_ps(_mm256_loadu_ps(c1+256),v4));
    if(op2==1) _mm256_storeu_ps(c2+256,v4);
    else if(op2==2) _mm256_storeu_ps(c2+256,_mm256_add_ps(_mm256_loadu_ps(c2+256),v4));
    else if(op2==3) _mm256_storeu_ps(c2+256,_mm256_sub_ps(_mm256_loadu_ps(c2+256),v4));
    if(op1==1) _mm256_storeu_ps(c1+264,v5);
    else if(op1==2) _mm256_storeu_ps(c1+264,_mm256_add_ps(_mm256_loadu_ps(c1+264),v5));
    else if(op1==3) _mm256_storeu_ps(c1+264,_mm256_sub_ps(_mm256_loadu_ps(c1+264),v5));
    if(op2==1) _mm256_storeu_ps(c2+264,v5);
    else if(op2==2) _mm256_storeu_ps(c2+264,_mm256_add_ps(_mm256_loadu_ps(c2+264),v5));
    else if(op2==3) _mm256_storeu_ps(c2+264,_mm256_sub_ps(_mm256_loadu_ps(c2+264),v5));
    if(op1==1) _mm256_storeu_ps(c1+384,v6);
    else if(op1==2) _mm256_storeu_ps(c1+384,_mm256_add_ps(_mm256_loadu_ps(c1+384),v6));
    else if(op1==3) _mm256_storeu_ps(c1+384,_mm256_sub_ps(_mm256_loadu_ps(c1+384),v6));
    if(op2==1) _mm256_storeu_ps(c2+384,v6);
    else if(op2==2) _mm256_storeu_ps(c2+384,_mm256_add_ps(_mm256_loadu_ps(c2+384),v6));
    else if(op2==3) _mm256_storeu_ps(c2+384,_mm256_sub_ps(_mm256_loadu_ps(c2+384),v6));
    if(op1==1) _mm256_storeu_ps(c1+392,v7);
    else if(op1==2) _mm256_storeu_ps(c1+392,_mm256_add_ps(_mm256_loadu_ps(c1+392),v7));
    else if(op1==3) _mm256_storeu_ps(c1+392,_mm256_sub_ps(_mm256_loadu_ps(c1+392),v7));
    if(op2==1) _mm256_storeu_ps(c2+392,v7);
    else if(op2==2) _mm256_storeu_ps(c2+392,_mm256_add_ps(_mm256_loadu_ps(c2+392),v7));
    else if(op2==3) _mm256_storeu_ps(c2+392,_mm256_sub_ps(_mm256_loadu_ps(c2+392),v7));
}
static __attribute__((always_inline)) inline void output_128(const float *A, const float *xp, float *c1,float *c2, int op1,int op2) {
    const float *at=A,*as=A+42,*bp=Bp64; ptrdiff_t gcnt=5;
    register __m256 v0 asm("ymm0");
    register __m256 v1 asm("ymm1");
    register __m256 v2 asm("ymm2");
    register __m256 v3 asm("ymm3");
    register __m256 v4 asm("ymm4");
    register __m256 v5 asm("ymm5");
    register __m256 v6 asm("ymm6");
    register __m256 v7 asm("ymm7");
    asm volatile(
        "vmovaps   0(%[ne]), %%ymm8\n\t"  "vmovaps  32(%[ne]), %%ymm9\n\t"
                "vbroadcastss  0(%[xp]), %%ymm12\n\t" "vbroadcastss  4(%[xp]), %%ymm13\n\t"
                "vsubps %%ymm12, %%ymm8, %%ymm0\n\t" "vsubps %%ymm12, %%ymm9, %%ymm1\n\t"
                "vbroadcastss  8(%[xp]), %%ymm14\n\t"
                "vsubps %%ymm13, %%ymm8, %%ymm2\n\t" "vsubps %%ymm13, %%ymm9, %%ymm3\n\t"
                "vbroadcastss 12(%[xp]), %%ymm15\n\t"
                "vsubps %%ymm14, %%ymm8, %%ymm4\n\t" "vsubps %%ymm14, %%ymm9, %%ymm5\n\t"
                "vsubps %%ymm15, %%ymm8, %%ymm6\n\t" "vsubps %%ymm15, %%ymm9, %%ymm7\n\t"
                
                ".p2align 5\n\t" "1:\n\t"
                STD128( 0,   0) PAIR128( 0,  64) STD128( 4, 192) PAIR128( 8, 256)
                STD128( 8, 384) PAIR128(16, 448) STD128(12, 576) PAIR128(24, 640)
                "addq $32,  %[at]\n\t" "addq $16,  %[as]\n\t" "addq $768, %[bp]\n\t"
                "decq %[gcnt]\n\t" "jnz 1b\n\t"
                STD128(0, 0) PAIR128(0, 64) STD128(4, 192)
                
        : "=v"(v0),"=v"(v1),"=v"(v2),"=v"(v3),"=v"(v4),"=v"(v5),"=v"(v6),"=v"(v7), [at] "+&r"(at),[as] "+&r"(as),[bp] "+&r"(bp),[gcnt] "+&r"(gcnt)
        : [ne] "r"(neg_eta64),[xp] "r"(xp)
        : "memory","cc","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15");
    if(op1==1) _mm256_storeu_ps(c1+0,v0);
    else if(op1==2) _mm256_storeu_ps(c1+0,_mm256_add_ps(_mm256_loadu_ps(c1+0),v0));
    else if(op1==3) _mm256_storeu_ps(c1+0,_mm256_sub_ps(_mm256_loadu_ps(c1+0),v0));
    if(op2==1) _mm256_storeu_ps(c2+0,v0);
    else if(op2==2) _mm256_storeu_ps(c2+0,_mm256_add_ps(_mm256_loadu_ps(c2+0),v0));
    else if(op2==3) _mm256_storeu_ps(c2+0,_mm256_sub_ps(_mm256_loadu_ps(c2+0),v0));
    if(op1==1) _mm256_storeu_ps(c1+8,v1);
    else if(op1==2) _mm256_storeu_ps(c1+8,_mm256_add_ps(_mm256_loadu_ps(c1+8),v1));
    else if(op1==3) _mm256_storeu_ps(c1+8,_mm256_sub_ps(_mm256_loadu_ps(c1+8),v1));
    if(op2==1) _mm256_storeu_ps(c2+8,v1);
    else if(op2==2) _mm256_storeu_ps(c2+8,_mm256_add_ps(_mm256_loadu_ps(c2+8),v1));
    else if(op2==3) _mm256_storeu_ps(c2+8,_mm256_sub_ps(_mm256_loadu_ps(c2+8),v1));
    if(op1==1) _mm256_storeu_ps(c1+128,v2);
    else if(op1==2) _mm256_storeu_ps(c1+128,_mm256_add_ps(_mm256_loadu_ps(c1+128),v2));
    else if(op1==3) _mm256_storeu_ps(c1+128,_mm256_sub_ps(_mm256_loadu_ps(c1+128),v2));
    if(op2==1) _mm256_storeu_ps(c2+128,v2);
    else if(op2==2) _mm256_storeu_ps(c2+128,_mm256_add_ps(_mm256_loadu_ps(c2+128),v2));
    else if(op2==3) _mm256_storeu_ps(c2+128,_mm256_sub_ps(_mm256_loadu_ps(c2+128),v2));
    if(op1==1) _mm256_storeu_ps(c1+136,v3);
    else if(op1==2) _mm256_storeu_ps(c1+136,_mm256_add_ps(_mm256_loadu_ps(c1+136),v3));
    else if(op1==3) _mm256_storeu_ps(c1+136,_mm256_sub_ps(_mm256_loadu_ps(c1+136),v3));
    if(op2==1) _mm256_storeu_ps(c2+136,v3);
    else if(op2==2) _mm256_storeu_ps(c2+136,_mm256_add_ps(_mm256_loadu_ps(c2+136),v3));
    else if(op2==3) _mm256_storeu_ps(c2+136,_mm256_sub_ps(_mm256_loadu_ps(c2+136),v3));
    if(op1==1) _mm256_storeu_ps(c1+256,v4);
    else if(op1==2) _mm256_storeu_ps(c1+256,_mm256_add_ps(_mm256_loadu_ps(c1+256),v4));
    else if(op1==3) _mm256_storeu_ps(c1+256,_mm256_sub_ps(_mm256_loadu_ps(c1+256),v4));
    if(op2==1) _mm256_storeu_ps(c2+256,v4);
    else if(op2==2) _mm256_storeu_ps(c2+256,_mm256_add_ps(_mm256_loadu_ps(c2+256),v4));
    else if(op2==3) _mm256_storeu_ps(c2+256,_mm256_sub_ps(_mm256_loadu_ps(c2+256),v4));
    if(op1==1) _mm256_storeu_ps(c1+264,v5);
    else if(op1==2) _mm256_storeu_ps(c1+264,_mm256_add_ps(_mm256_loadu_ps(c1+264),v5));
    else if(op1==3) _mm256_storeu_ps(c1+264,_mm256_sub_ps(_mm256_loadu_ps(c1+264),v5));
    if(op2==1) _mm256_storeu_ps(c2+264,v5);
    else if(op2==2) _mm256_storeu_ps(c2+264,_mm256_add_ps(_mm256_loadu_ps(c2+264),v5));
    else if(op2==3) _mm256_storeu_ps(c2+264,_mm256_sub_ps(_mm256_loadu_ps(c2+264),v5));
    if(op1==1) _mm256_storeu_ps(c1+384,v6);
    else if(op1==2) _mm256_storeu_ps(c1+384,_mm256_add_ps(_mm256_loadu_ps(c1+384),v6));
    else if(op1==3) _mm256_storeu_ps(c1+384,_mm256_sub_ps(_mm256_loadu_ps(c1+384),v6));
    if(op2==1) _mm256_storeu_ps(c2+384,v6);
    else if(op2==2) _mm256_storeu_ps(c2+384,_mm256_add_ps(_mm256_loadu_ps(c2+384),v6));
    else if(op2==3) _mm256_storeu_ps(c2+384,_mm256_sub_ps(_mm256_loadu_ps(c2+384),v6));
    if(op1==1) _mm256_storeu_ps(c1+392,v7);
    else if(op1==2) _mm256_storeu_ps(c1+392,_mm256_add_ps(_mm256_loadu_ps(c1+392),v7));
    else if(op1==3) _mm256_storeu_ps(c1+392,_mm256_sub_ps(_mm256_loadu_ps(c1+392),v7));
    if(op2==1) _mm256_storeu_ps(c2+392,v7);
    else if(op2==2) _mm256_storeu_ps(c2+392,_mm256_add_ps(_mm256_loadu_ps(c2+392),v7));
    else if(op2==3) _mm256_storeu_ps(c2+392,_mm256_sub_ps(_mm256_loadu_ps(c2+392),v7));
}

static __attribute__((always_inline)) inline void leaf(const float *a,int stride,const float *b,ptrdiff_t delta,int mix,float *c1,float *c2,int op1,int op2) {
    for(int i=0;i<64;i+=4) {
        if(stride==64) row_64(a+64*i,xi64+i); else row_128(a+128*i,xi64+i);
    }
    for(int j=0;j<64;j+=16) {
        if(mix==0) pack_one(b+j,0); else if(mix==1) pack_plus(b+j,delta); else pack_minus(b+j,delta);
        for(int i=0;i<64;i+=4) {
            if(stride==64) output_64(a+i*64,xi64+i,c1+i*128+j,c2+i*128+j,op1,op2);
            else output_128(a+i*128,xi64+i,c1+i*128+j,c2+i*128+j,op1,op2);
        }
    }
}
static __attribute__((always_inline)) inline void combine(const float *a,const float *b,int sign,float *x) {
    for(int i=0;i<64;++i) for(int j=0;j<64;++j) x[i*64+j]=sign==1? a[i*128+j]+b[i*128+j]:a[i*128+j]-b[i*128+j];
}
static void square(const float *a,const float *b,float *c) {
    _Alignas(64) float tmp[64*64];
    const float *a12=a+64,*a21=a+8192,*a22=a21+64;
    const float *b12=b+64,*b21=b+8192,*b22=b21+64;
    float *c12=c+64,*c21=c+8192,*c22=c21+64;
    combine(a,a22,1,tmp); leaf(tmp,64,b,b22-b,1,c,c22,1,1);
    combine(a21,a22,1,tmp); leaf(tmp,64,b,0,0,c21,c22,1,3);
    leaf(a,128,b12,b22-b12,-1,c12,c22,1,2);
    leaf(a22,128,b21,b-b21,-1,c,c21,2,2);
    combine(a,a12,1,tmp); leaf(tmp,64,b22,0,0,c,c12,3,2);
    combine(a21,a,-1,tmp); leaf(tmp,64,b,b12-b,1,c22,c,2,0);
    combine(a12,a22,-1,tmp); leaf(tmp,64,b21,b22-b21,1,c,c,2,0);
}
void challenge_gemm(const float*a,const float*b,float*c,int m,int n,int k) {
    if(__builtin_expect((m^128)|(n^128)|(k^128),0)) rectangular(a,b,c,m,n,k);
    else square(a,b,c);
}
