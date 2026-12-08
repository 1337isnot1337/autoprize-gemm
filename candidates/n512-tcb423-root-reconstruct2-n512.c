/* Places the final root products directly into the appropriate output quadrants while applying the retained P1 bias during the inner recombination. */
/* Adapted from tcb_dna, AutoPrize entry 423: https://autoprize.org/api/submission?id=423
   Uses the full two-step B lookahead, with specialized native-stride quadrant kernels and/or fused output reconstruction from the live register tiles. */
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
 * N=512 Batch 3: 2-level Strassen (512 -> 7x256 -> 49x128) + 4x16 SSPSSPS (28 TRK + 72 STD)
 *  + full S->S->P advance-loading + asmi (icnt=32) + disp8 (bp+32)
 *  + zero-SIB Acopy + fused k=56 xi
 *  + per-panel L1D-pinned 8 KB Bp / Yb1 (ZERO 64 KB Bp128 spill across all 49 leaves!)
 *  + fused in-place root transforms (Yb0 -= B21 fused into 256x256 combine!)
 */
#define BP16_STRIDE (128 * 16 + 16)

static struct {
    float Xb0[256 * 256];       float p00[16];
    float Yb0[256 * 256];       float p01[16];
    float Xb1[128 * 128];       float p0[16];
    float Acopy[128 * 128];     float p1[16];
    float Yb1[8 * BP16_STRIDE]; float p2[16];
    float Bp[128 * 16];         float p3[16];
    float xi[128];              float p4[16];
    float neg_eta[16];
} ws512b3 __attribute__((aligned(64)));

static __attribute__((noinline)) void copy_A_128_xi56(const float * restrict x, int ldx, float * restrict dst, float * restrict xi) {
    for (int i = 0; i < 128; i += 4) {
        __m256 p01 = _mm256_setzero_ps(), p23 = p01;
        for (int k = 0; k < 56; k += 8) {
            __m256 v0 = _mm256_loadu_ps(x + (i + 0) * ldx + k); _mm256_store_ps(dst + (i + 0) * 128 + k, v0);
            __m256 v1 = _mm256_loadu_ps(x + (i + 1) * ldx + k); _mm256_store_ps(dst + (i + 1) * 128 + k, v1);
            __m256 v2 = _mm256_loadu_ps(x + (i + 2) * ldx + k); _mm256_store_ps(dst + (i + 2) * 128 + k, v2);
            __m256 v3 = _mm256_loadu_ps(x + (i + 3) * ldx + k); _mm256_store_ps(dst + (i + 3) * 128 + k, v3);
            p01 = _mm256_fmadd_ps(_mm256_shuffle_ps(v0, v1, 0x88), _mm256_shuffle_ps(v0, v1, 0xDD), p01);
            p23 = _mm256_fmadd_ps(_mm256_shuffle_ps(v2, v3, 0x88), _mm256_shuffle_ps(v2, v3, 0xDD), p23);
        }
        for (int r = 0; r < 4; ++r) {
            const float *s = x + (i + r) * ldx; float *d = dst + (i + r) * 128;
            for (int k = 56; k < 128; k += 8) _mm256_store_ps(d + k, _mm256_loadu_ps(s + k));
        }
        __m128 s01 = _mm_add_ps(_mm256_castps256_ps128(p01), _mm256_extractf128_ps(p01, 1));
        __m128 s23 = _mm_add_ps(_mm256_castps256_ps128(p23), _mm256_extractf128_ps(p23, 1));
        _mm_store_ps(xi + i, _mm_add_ps(_mm_shuffle_ps(s01, s23, 0x88), _mm_shuffle_ps(s01, s23, 0xDD)));
    }
}

static __attribute__((noinline)) void add_A_128_xi56(const float * x, int ldx, const float * y, int ldy, float * dst, float * restrict xi) {
    for (int i = 0; i < 128; i += 4) {
        __m256 p01 = _mm256_setzero_ps(), p23 = p01;
        for (int k = 0; k < 56; k += 8) {
            __m256 v0 = _mm256_add_ps(_mm256_loadu_ps(x + (i + 0) * ldx + k), _mm256_loadu_ps(y + (i + 0) * ldy + k)); _mm256_store_ps(dst + (i + 0) * 128 + k, v0);
            __m256 v1 = _mm256_add_ps(_mm256_loadu_ps(x + (i + 1) * ldx + k), _mm256_loadu_ps(y + (i + 1) * ldy + k)); _mm256_store_ps(dst + (i + 1) * 128 + k, v1);
            __m256 v2 = _mm256_add_ps(_mm256_loadu_ps(x + (i + 2) * ldx + k), _mm256_loadu_ps(y + (i + 2) * ldy + k)); _mm256_store_ps(dst + (i + 2) * 128 + k, v2);
            __m256 v3 = _mm256_add_ps(_mm256_loadu_ps(x + (i + 3) * ldx + k), _mm256_loadu_ps(y + (i + 3) * ldy + k)); _mm256_store_ps(dst + (i + 3) * 128 + k, v3);
            p01 = _mm256_fmadd_ps(_mm256_shuffle_ps(v0, v1, 0x88), _mm256_shuffle_ps(v0, v1, 0xDD), p01);
            p23 = _mm256_fmadd_ps(_mm256_shuffle_ps(v2, v3, 0x88), _mm256_shuffle_ps(v2, v3, 0xDD), p23);
        }
        for (int r = 0; r < 4; ++r) {
            const float *sx = x + (i + r) * ldx, *sy = y + (i + r) * ldy; float *d = dst + (i + r) * 128;
            for (int k = 56; k < 128; k += 8) _mm256_store_ps(d + k, _mm256_add_ps(_mm256_loadu_ps(sx + k), _mm256_loadu_ps(sy + k)));
        }
        __m128 s01 = _mm_add_ps(_mm256_castps256_ps128(p01), _mm256_extractf128_ps(p01, 1));
        __m128 s23 = _mm_add_ps(_mm256_castps256_ps128(p23), _mm256_extractf128_ps(p23, 1));
        _mm_store_ps(xi + i, _mm_add_ps(_mm_shuffle_ps(s01, s23, 0x88), _mm_shuffle_ps(s01, s23, 0xDD)));
    }
}

static __attribute__((noinline)) void sub_A_128_xi56(const float * x, int ldx, const float * y, int ldy, float * dst, float * restrict xi) {
    for (int i = 0; i < 128; i += 4) {
        __m256 p01 = _mm256_setzero_ps(), p23 = p01;
        for (int k = 0; k < 56; k += 8) {
            __m256 v0 = _mm256_sub_ps(_mm256_loadu_ps(x + (i + 0) * ldx + k), _mm256_loadu_ps(y + (i + 0) * ldy + k)); _mm256_store_ps(dst + (i + 0) * 128 + k, v0);
            __m256 v1 = _mm256_sub_ps(_mm256_loadu_ps(x + (i + 1) * ldx + k), _mm256_loadu_ps(y + (i + 1) * ldy + k)); _mm256_store_ps(dst + (i + 1) * 128 + k, v1);
            __m256 v2 = _mm256_sub_ps(_mm256_loadu_ps(x + (i + 2) * ldx + k), _mm256_loadu_ps(y + (i + 2) * ldy + k)); _mm256_store_ps(dst + (i + 2) * 128 + k, v2);
            __m256 v3 = _mm256_sub_ps(_mm256_loadu_ps(x + (i + 3) * ldx + k), _mm256_loadu_ps(y + (i + 3) * ldy + k)); _mm256_store_ps(dst + (i + 3) * 128 + k, v3);
            p01 = _mm256_fmadd_ps(_mm256_shuffle_ps(v0, v1, 0x88), _mm256_shuffle_ps(v0, v1, 0xDD), p01);
            p23 = _mm256_fmadd_ps(_mm256_shuffle_ps(v2, v3, 0x88), _mm256_shuffle_ps(v2, v3, 0xDD), p23);
        }
        for (int r = 0; r < 4; ++r) {
            const float *sx = x + (i + r) * ldx, *sy = y + (i + r) * ldy; float *d = dst + (i + r) * 128;
            for (int k = 56; k < 128; k += 8) _mm256_store_ps(d + k, _mm256_sub_ps(_mm256_loadu_ps(sx + k), _mm256_loadu_ps(sy + k)));
        }
        __m128 s01 = _mm_add_ps(_mm256_castps256_ps128(p01), _mm256_extractf128_ps(p01, 1));
        __m128 s23 = _mm_add_ps(_mm256_castps256_ps128(p23), _mm256_extractf128_ps(p23, 1));
        _mm_store_ps(xi + i, _mm_add_ps(_mm_shuffle_ps(s01, s23, 0x88), _mm_shuffle_ps(s01, s23, 0xDD)));
    }
}

static __attribute__((noinline)) void pack_panel_sspssps(const float * restrict Bcol, int ldb, float * restrict dst, float * restrict ne) {
    const float *bt = Bcol, *bs = Bcol + (size_t)56 * ldb;
    __m256 lo = _mm256_setzero_ps(), hi = lo;
    for (int t = 0; t < 14; ++t) {
        _mm256_store_ps(dst +   0, _mm256_loadu_ps(bs + 0));           _mm256_store_ps(dst +   8, _mm256_loadu_ps(bs + 8));
        _mm256_store_ps(dst +  16, _mm256_loadu_ps(bs + ldb + 0));     _mm256_store_ps(dst +  24, _mm256_loadu_ps(bs + ldb + 8));
        {
            __m256 u0 = _mm256_loadu_ps(bt + 0), u1 = _mm256_loadu_ps(bt + 8);
            __m256 v0 = _mm256_loadu_ps(bt + ldb + 0), v1 = _mm256_loadu_ps(bt + ldb + 8);
            _mm256_store_ps(dst + 32, u0); _mm256_store_ps(dst + 40, u1);
            _mm256_store_ps(dst + 48, v0); _mm256_store_ps(dst + 56, v1);
            lo = _mm256_fnmadd_ps(u0, v0, lo); hi = _mm256_fnmadd_ps(u1, v1, hi);
        }
        _mm256_store_ps(dst +  64, _mm256_loadu_ps(bs + 2 * ldb + 0)); _mm256_store_ps(dst +  72, _mm256_loadu_ps(bs + 2 * ldb + 8));
        _mm256_store_ps(dst +  80, _mm256_loadu_ps(bs + 3 * ldb + 0)); _mm256_store_ps(dst +  88, _mm256_loadu_ps(bs + 3 * ldb + 8));
        {
            __m256 u0 = _mm256_loadu_ps(bt + 2 * ldb + 0), u1 = _mm256_loadu_ps(bt + 2 * ldb + 8);
            __m256 v0 = _mm256_loadu_ps(bt + 3 * ldb + 0), v1 = _mm256_loadu_ps(bt + 3 * ldb + 8);
            _mm256_store_ps(dst + 96, u0); _mm256_store_ps(dst + 104, u1);
            _mm256_store_ps(dst + 112, v0); _mm256_store_ps(dst + 120, v1);
            lo = _mm256_fnmadd_ps(u0, v0, lo); hi = _mm256_fnmadd_ps(u1, v1, hi);
        }
        _mm256_store_ps(dst + 128, _mm256_loadu_ps(bs + 4 * ldb + 0)); _mm256_store_ps(dst + 136, _mm256_loadu_ps(bs + 4 * ldb + 8));
        bs += 5 * ldb; bt += 4 * ldb; dst += 144;
    }
    _mm256_store_ps(dst +  0, _mm256_loadu_ps(bs + 0));       _mm256_store_ps(dst +  8, _mm256_loadu_ps(bs + 8));
    _mm256_store_ps(dst + 16, _mm256_loadu_ps(bs + ldb + 0)); _mm256_store_ps(dst + 24, _mm256_loadu_ps(bs + ldb + 8));
    _mm256_store_ps(ne + 0, lo); _mm256_store_ps(ne + 8, hi);
}

static __attribute__((noinline)) void sub_pack_panel_sspssps(const float * restrict Xcol, int ldx, const float * restrict Ycol, int ldy, float * restrict dst, float * restrict ne) {
    const float *xt = Xcol, *xs = Xcol + (size_t)56 * ldx;
    const float *yt = Ycol, *ys = Ycol + (size_t)56 * ldy;
    __m256 lo = _mm256_setzero_ps(), hi = lo;
    for (int t = 0; t < 14; ++t) {
        _mm256_store_ps(dst +   0, _mm256_sub_ps(_mm256_loadu_ps(xs + 0),           _mm256_loadu_ps(ys + 0)));
        _mm256_store_ps(dst +   8, _mm256_sub_ps(_mm256_loadu_ps(xs + 8),           _mm256_loadu_ps(ys + 8)));
        _mm256_store_ps(dst +  16, _mm256_sub_ps(_mm256_loadu_ps(xs + ldx + 0),     _mm256_loadu_ps(ys + ldy + 0)));
        _mm256_store_ps(dst +  24, _mm256_sub_ps(_mm256_loadu_ps(xs + ldx + 8),     _mm256_loadu_ps(ys + ldy + 8)));
        {
            __m256 u0 = _mm256_sub_ps(_mm256_loadu_ps(xt + 0),       _mm256_loadu_ps(yt + 0));
            __m256 u1 = _mm256_sub_ps(_mm256_loadu_ps(xt + 8),       _mm256_loadu_ps(yt + 8));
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
            _mm256_store_ps(dst + 96, u0); _mm256_store_ps(dst + 104, u1);
            _mm256_store_ps(dst + 112, v0); _mm256_store_ps(dst + 120, v1);
            lo = _mm256_fnmadd_ps(u0, v0, lo); hi = _mm256_fnmadd_ps(u1, v1, hi);
        }
        _mm256_store_ps(dst + 128, _mm256_sub_ps(_mm256_loadu_ps(xs + 4 * ldx + 0), _mm256_loadu_ps(ys + 4 * ldy + 0)));
        _mm256_store_ps(dst + 136, _mm256_sub_ps(_mm256_loadu_ps(xs + 4 * ldx + 8), _mm256_loadu_ps(ys + 4 * ldy + 8)));
        xs += 5 * ldx; xt += 4 * ldx; ys += 5 * ldy; yt += 4 * ldy; dst += 144;
    }
    _mm256_store_ps(dst +  0, _mm256_sub_ps(_mm256_loadu_ps(xs + 0),       _mm256_loadu_ps(ys + 0)));
    _mm256_store_ps(dst +  8, _mm256_sub_ps(_mm256_loadu_ps(xs + 8),       _mm256_loadu_ps(ys + 8)));
    _mm256_store_ps(dst + 16, _mm256_sub_ps(_mm256_loadu_ps(xs + ldx + 0), _mm256_loadu_ps(ys + ldy + 0)));
    _mm256_store_ps(dst + 24, _mm256_sub_ps(_mm256_loadu_ps(xs + ldx + 8), _mm256_loadu_ps(ys + ldy + 8)));
    _mm256_store_ps(ne + 0, lo); _mm256_store_ps(ne + 8, hi);
}

static __attribute__((noinline)) void sub_row_minus_packed_sspssps(const float * restrict Xcol, int ldx, float * restrict dst, float * restrict ne) {
    const float *xt = Xcol, *xs = Xcol + (size_t)56 * ldx;
    __m256 lo = _mm256_setzero_ps(), hi = lo;
    for (int t = 0; t < 14; ++t) {
        _mm256_store_ps(dst +   0, _mm256_sub_ps(_mm256_loadu_ps(xs + 0),           _mm256_load_ps(dst +   0)));
        _mm256_store_ps(dst +   8, _mm256_sub_ps(_mm256_loadu_ps(xs + 8),           _mm256_load_ps(dst +   8)));
        _mm256_store_ps(dst +  16, _mm256_sub_ps(_mm256_loadu_ps(xs + ldx + 0),     _mm256_load_ps(dst +  16)));
        _mm256_store_ps(dst +  24, _mm256_sub_ps(_mm256_loadu_ps(xs + ldx + 8),     _mm256_load_ps(dst +  24)));
        {
            __m256 u0 = _mm256_sub_ps(_mm256_loadu_ps(xt + 0),       _mm256_load_ps(dst + 32));
            __m256 u1 = _mm256_sub_ps(_mm256_loadu_ps(xt + 8),       _mm256_load_ps(dst + 40));
            __m256 v0 = _mm256_sub_ps(_mm256_loadu_ps(xt + ldx + 0), _mm256_load_ps(dst + 48));
            __m256 v1 = _mm256_sub_ps(_mm256_loadu_ps(xt + ldx + 8), _mm256_load_ps(dst + 56));
            _mm256_store_ps(dst + 32, u0); _mm256_store_ps(dst + 40, u1);
            _mm256_store_ps(dst + 48, v0); _mm256_store_ps(dst + 56, v1);
            lo = _mm256_fnmadd_ps(u0, v0, lo); hi = _mm256_fnmadd_ps(u1, v1, hi);
        }
        _mm256_store_ps(dst +  64, _mm256_sub_ps(_mm256_loadu_ps(xs + 2 * ldx + 0), _mm256_load_ps(dst +  64)));
        _mm256_store_ps(dst +  72, _mm256_sub_ps(_mm256_loadu_ps(xs + 2 * ldx + 8), _mm256_load_ps(dst +  72)));
        _mm256_store_ps(dst +  80, _mm256_sub_ps(_mm256_loadu_ps(xs + 3 * ldx + 0), _mm256_load_ps(dst +  80)));
        _mm256_store_ps(dst +  88, _mm256_sub_ps(_mm256_loadu_ps(xs + 3 * ldx + 8), _mm256_load_ps(dst +  88)));
        {
            __m256 u0 = _mm256_sub_ps(_mm256_loadu_ps(xt + 2 * ldx + 0), _mm256_load_ps(dst + 96));
            __m256 u1 = _mm256_sub_ps(_mm256_loadu_ps(xt + 2 * ldx + 8), _mm256_load_ps(dst + 104));
            __m256 v0 = _mm256_sub_ps(_mm256_loadu_ps(xt + 3 * ldx + 0), _mm256_load_ps(dst + 112));
            __m256 v1 = _mm256_sub_ps(_mm256_loadu_ps(xt + 3 * ldx + 8), _mm256_load_ps(dst + 120));
            _mm256_store_ps(dst + 96, u0); _mm256_store_ps(dst + 104, u1);
            _mm256_store_ps(dst + 112, v0); _mm256_store_ps(dst + 120, v1);
            lo = _mm256_fnmadd_ps(u0, v0, lo); hi = _mm256_fnmadd_ps(u1, v1, hi);
        }
        _mm256_store_ps(dst + 128, _mm256_sub_ps(_mm256_loadu_ps(xs + 4 * ldx + 0), _mm256_load_ps(dst + 128)));
        _mm256_store_ps(dst + 136, _mm256_sub_ps(_mm256_loadu_ps(xs + 4 * ldx + 8), _mm256_load_ps(dst + 136)));
        xs += 5 * ldx; xt += 4 * ldx; dst += 144;
    }
    _mm256_store_ps(dst +  0, _mm256_sub_ps(_mm256_loadu_ps(xs + 0),       _mm256_load_ps(dst +  0)));
    _mm256_store_ps(dst +  8, _mm256_sub_ps(_mm256_loadu_ps(xs + 8),       _mm256_load_ps(dst +  8)));
    _mm256_store_ps(dst + 16, _mm256_sub_ps(_mm256_loadu_ps(xs + ldx + 0), _mm256_load_ps(dst + 16)));
    _mm256_store_ps(dst + 24, _mm256_sub_ps(_mm256_loadu_ps(xs + ldx + 8), _mm256_load_ps(dst + 24)));
    _mm256_store_ps(ne + 0, lo); _mm256_store_ps(ne + 8, hi);
}

static __attribute__((noinline)) void sub_packed_minus_row_sspssps(float * restrict dst, const float * restrict Ycol, int ldy, float * restrict ne) {
    const float *yt = Ycol, *ys = Ycol + (size_t)56 * ldy;
    __m256 lo = _mm256_setzero_ps(), hi = lo;
    for (int t = 0; t < 14; ++t) {
        _mm256_store_ps(dst +   0, _mm256_sub_ps(_mm256_load_ps(dst +   0), _mm256_loadu_ps(ys + 0)));
        _mm256_store_ps(dst +   8, _mm256_sub_ps(_mm256_load_ps(dst +   8), _mm256_loadu_ps(ys + 8)));
        _mm256_store_ps(dst +  16, _mm256_sub_ps(_mm256_load_ps(dst +  16), _mm256_loadu_ps(ys + ldy + 0)));
        _mm256_store_ps(dst +  24, _mm256_sub_ps(_mm256_load_ps(dst +  24), _mm256_loadu_ps(ys + ldy + 8)));
        {
            __m256 u0 = _mm256_sub_ps(_mm256_load_ps(dst + 32), _mm256_loadu_ps(yt + 0));
            __m256 u1 = _mm256_sub_ps(_mm256_load_ps(dst + 40), _mm256_loadu_ps(yt + 8));
            __m256 v0 = _mm256_sub_ps(_mm256_load_ps(dst + 48), _mm256_loadu_ps(yt + ldy + 0));
            __m256 v1 = _mm256_sub_ps(_mm256_load_ps(dst + 56), _mm256_loadu_ps(yt + ldy + 8));
            _mm256_store_ps(dst + 32, u0); _mm256_store_ps(dst + 40, u1);
            _mm256_store_ps(dst + 48, v0); _mm256_store_ps(dst + 56, v1);
            lo = _mm256_fnmadd_ps(u0, v0, lo); hi = _mm256_fnmadd_ps(u1, v1, hi);
        }
        _mm256_store_ps(dst +  64, _mm256_sub_ps(_mm256_load_ps(dst +  64), _mm256_loadu_ps(ys + 2 * ldy + 0)));
        _mm256_store_ps(dst +  72, _mm256_sub_ps(_mm256_load_ps(dst +  72), _mm256_loadu_ps(ys + 2 * ldy + 8)));
        _mm256_store_ps(dst +  80, _mm256_sub_ps(_mm256_load_ps(dst +  80), _mm256_loadu_ps(ys + 3 * ldy + 0)));
        _mm256_store_ps(dst +  88, _mm256_sub_ps(_mm256_load_ps(dst +  88), _mm256_loadu_ps(ys + 3 * ldy + 8)));
        {
            __m256 u0 = _mm256_sub_ps(_mm256_load_ps(dst + 96),  _mm256_loadu_ps(yt + 2 * ldy + 0));
            __m256 u1 = _mm256_sub_ps(_mm256_load_ps(dst + 104), _mm256_loadu_ps(yt + 2 * ldy + 8));
            __m256 v0 = _mm256_sub_ps(_mm256_load_ps(dst + 112), _mm256_loadu_ps(yt + 3 * ldy + 0));
            __m256 v1 = _mm256_sub_ps(_mm256_load_ps(dst + 120), _mm256_loadu_ps(yt + 3 * ldy + 8));
            _mm256_store_ps(dst + 96, u0); _mm256_store_ps(dst + 104, u1);
            _mm256_store_ps(dst + 112, v0); _mm256_store_ps(dst + 120, v1);
            lo = _mm256_fnmadd_ps(u0, v0, lo); hi = _mm256_fnmadd_ps(u1, v1, hi);
        }
        _mm256_store_ps(dst + 128, _mm256_sub_ps(_mm256_load_ps(dst + 128), _mm256_loadu_ps(ys + 4 * ldy + 0)));
        _mm256_store_ps(dst + 136, _mm256_sub_ps(_mm256_load_ps(dst + 136), _mm256_loadu_ps(ys + 4 * ldy + 8)));
        ys += 5 * ldy; yt += 4 * ldy; dst += 144;
    }
    _mm256_store_ps(dst +  0, _mm256_sub_ps(_mm256_load_ps(dst +  0), _mm256_loadu_ps(ys + 0)));
    _mm256_store_ps(dst +  8, _mm256_sub_ps(_mm256_load_ps(dst +  8), _mm256_loadu_ps(ys + 8)));
    _mm256_store_ps(dst + 16, _mm256_sub_ps(_mm256_load_ps(dst + 16), _mm256_loadu_ps(ys + ldy + 0)));
    _mm256_store_ps(dst + 24, _mm256_sub_ps(_mm256_load_ps(dst + 24), _mm256_loadu_ps(ys + ldy + 8)));
    _mm256_store_ps(ne + 0, lo); _mm256_store_ps(ne + 8, hi);
}


#define BP_STRIDE BP16_STRIDE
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

#define SSP_128(sa0, so0, sa1, so1, pa, po) \
    "vmovaps " #so0 "(%[bp]),    %%ymm8\n\t" \
    "vmovaps " #so0 "+32(%[bp]), %%ymm9\n\t" \
    "vbroadcastss " #sa0 "(%[as]),      %%ymm12\n\t" \
    "vbroadcastss " #sa0 "+512(%[as]),  %%ymm13\n\t" \
    "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss " #sa0 "+1024(%[as]), %%ymm14\n\t" \
    "vmovaps " #so1 "(%[bp]),    %%ymm10\n\t" \
    "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss " #sa0 "+1536(%[as]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t" \
    "vmovaps " #so1 "+32(%[bp]), %%ymm11\n\t" \
    "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t" \
    "vbroadcastss " #sa1 "(%[as]),      %%ymm12\n\t" \
    "vbroadcastss " #sa1 "+512(%[as]),  %%ymm13\n\t" \
    "vfmadd231ps %%ymm10, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss " #sa1 "+1024(%[as]), %%ymm14\n\t" \
    "vmovaps " #po "(%[bp]),    %%ymm8\n\t" \
    "vfmadd231ps %%ymm11, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss " #sa1 "+1536(%[as]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm10, %%ymm13, %%ymm2\n\t" \
    "vmovaps " #po "+32(%[bp]), %%ymm9\n\t" \
    "vfmadd231ps %%ymm11, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t" \
    "vmovaps " #po "+64(%[bp]), %%ymm10\n\t" \
    "vmovaps " #po "+96(%[bp]), %%ymm11\n\t" \
    TRK128_ROW(   0, pa, "ymm0", "ymm1") \
    TRK128_ROW( 512, pa, "ymm2", "ymm3") \
    TRK128_ROW(1024, pa, "ymm4", "ymm5") \
    TRK128_ROW(1536, pa, "ymm6", "ymm7")

#define MIX128_CORE \
    "vmovaps   0(%[ne]), %%ymm8\n\t" "vmovaps  32(%[ne]), %%ymm9\n\t" \
    "vbroadcastss  0(%[xp]), %%ymm12\n\t" "vbroadcastss  4(%[xp]), %%ymm13\n\t" \
    "vsubps %%ymm12, %%ymm8, %%ymm0\n\t" "vbroadcastss  8(%[xp]), %%ymm14\n\t" \
    "vsubps %%ymm12, %%ymm9, %%ymm1\n\t" "vbroadcastss 12(%[xp]), %%ymm15\n\t" \
    "vsubps %%ymm13, %%ymm8, %%ymm2\n\t" "vsubps %%ymm13, %%ymm9, %%ymm3\n\t" \
    "vsubps %%ymm14, %%ymm8, %%ymm4\n\t" "vsubps %%ymm14, %%ymm9, %%ymm5\n\t" \
    "vsubps %%ymm15, %%ymm8, %%ymm6\n\t" "vsubps %%ymm15, %%ymm9, %%ymm7\n\t" \
    "movq $14, %[gcnt]\n\t" ".p2align 5\n\t" "1:\n\t" \
    SSP_128(0, -128, 4, -64, 0, 0) \
    SSP_128(8, 128, 12, 192, 8, 256) \
    STD128_K(16, 384) \
    "addq $16,  %[at]\n\t" "addq $20,  %[as]\n\t" "addq $576, %[bp]\n\t" \
    "decq %[gcnt]\n\t" "jnz 1b\n\t" \
    STD128_K(0, -128) STD128_K(4, -64)

static __attribute__((noinline)) void run_bp_128_store(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,
    const float * restrict xi, const float * restrict neg_eta)
{
    long ldc_b = (long)ldc * 4;
    { const int jb=0;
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
    { const int jb=0;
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
    { const int jb=0;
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

#define STD128_K_v256(oa, ob) \
    "vmovaps " #ob "(%[bp]),    %%ymm8\n\t" \
    "vmovaps " #ob "+32(%[bp]), %%ymm9\n\t" \
    "vbroadcastss " #oa "(%[as]),      %%ymm12\n\t" \
    "vbroadcastss " #oa "+1024(%[as]),  %%ymm13\n\t" \
    "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss " #oa "+2048(%[as]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss " #oa "+3072(%[as]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t" \
    "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"

#define TRK128_ROW_v256(ro, oa, c0, c1) \
    "vbroadcastss " #ro "+" #oa "(%[at]),   %%ymm12\n\t" \
    "vbroadcastss " #ro "+" #oa "+4(%[at]), %%ymm13\n\t" \
    "vaddps %%ymm10, %%ymm12, %%ymm14\n\t" \
    "vaddps %%ymm8,  %%ymm13, %%ymm15\n\t" \
    "vaddps %%ymm11, %%ymm12, %%ymm12\n\t" \
    "vaddps %%ymm9,  %%ymm13, %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%" c0 "\n\t" \
    "vfmadd231ps %%ymm13, %%ymm12, %%" c1 "\n\t"

#define SSP_128_v256(sa0, so0, sa1, so1, pa, po) \
    "vmovaps " #so0 "(%[bp]),    %%ymm8\n\t" \
    "vmovaps " #so0 "+32(%[bp]), %%ymm9\n\t" \
    "vbroadcastss " #sa0 "(%[as]),      %%ymm12\n\t" \
    "vbroadcastss " #sa0 "+1024(%[as]),  %%ymm13\n\t" \
    "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss " #sa0 "+2048(%[as]), %%ymm14\n\t" \
    "vmovaps " #so1 "(%[bp]),    %%ymm10\n\t" \
    "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss " #sa0 "+3072(%[as]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t" \
    "vmovaps " #so1 "+32(%[bp]), %%ymm11\n\t" \
    "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t" \
    "vbroadcastss " #sa1 "(%[as]),      %%ymm12\n\t" \
    "vbroadcastss " #sa1 "+1024(%[as]),  %%ymm13\n\t" \
    "vfmadd231ps %%ymm10, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss " #sa1 "+2048(%[as]), %%ymm14\n\t" \
    "vmovaps " #po "(%[bp]),    %%ymm8\n\t" \
    "vfmadd231ps %%ymm11, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss " #sa1 "+3072(%[as]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm10, %%ymm13, %%ymm2\n\t" \
    "vmovaps " #po "+32(%[bp]), %%ymm9\n\t" \
    "vfmadd231ps %%ymm11, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t" \
    "vmovaps " #po "+64(%[bp]), %%ymm10\n\t" \
    "vmovaps " #po "+96(%[bp]), %%ymm11\n\t" \
    TRK128_ROW_v256(   0, pa, "ymm0", "ymm1") \
    TRK128_ROW_v256( 1024, pa, "ymm2", "ymm3") \
    TRK128_ROW_v256(2048, pa, "ymm4", "ymm5") \
    TRK128_ROW_v256(3072, pa, "ymm6", "ymm7")

#define MIX128_CORE_v256 \
    "vmovaps   0(%[ne]), %%ymm8\n\t" "vmovaps  32(%[ne]), %%ymm9\n\t" \
    "vbroadcastss  0(%[xp]), %%ymm12\n\t" "vbroadcastss  4(%[xp]), %%ymm13\n\t" \
    "vsubps %%ymm12, %%ymm8, %%ymm0\n\t" "vbroadcastss  8(%[xp]), %%ymm14\n\t" \
    "vsubps %%ymm12, %%ymm9, %%ymm1\n\t" "vbroadcastss 12(%[xp]), %%ymm15\n\t" \
    "vsubps %%ymm13, %%ymm8, %%ymm2\n\t" "vsubps %%ymm13, %%ymm9, %%ymm3\n\t" \
    "vsubps %%ymm14, %%ymm8, %%ymm4\n\t" "vsubps %%ymm14, %%ymm9, %%ymm5\n\t" \
    "vsubps %%ymm15, %%ymm8, %%ymm6\n\t" "vsubps %%ymm15, %%ymm9, %%ymm7\n\t" \
    "movq $14, %[gcnt]\n\t" ".p2align 5\n\t" "1:\n\t" \
    SSP_128_v256(0, -128, 4, -64, 0, 0) \
    SSP_128_v256(8, 128, 12, 192, 8, 256) \
    STD128_K_v256(16, 384) \
    "addq $16,  %[at]\n\t" "addq $20,  %[as]\n\t" "addq $576, %[bp]\n\t" \
    "decq %[gcnt]\n\t" "jnz 1b\n\t" \
    STD128_K_v256(0, -128) STD128_K_v256(4, -64)

static __attribute__((noinline)) void run_bp_128_store_v256(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,
    const float * restrict xi, const float * restrict neg_eta)
{
    long ldc_b = (long)ldc * 4;
    { const int jb=0;
        const float *at = A128, *as = A128 + 56;
        const float *bp = Bp + jb * BP_STRIDE + 32;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        ptrdiff_t icnt = 32, gcnt = 0;
        __asm__ __volatile__ (
            ".p2align 5\n\t" "2:\n\t"
            MIX128_CORE_v256
            "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "addq $3872, %[at]\n\t" "addq $3816, %[as]\n\t" "subq $8064, %[bp]\n\t" "addq $16, %[xp]\n\t"
            "decq %[icnt]\n\t" "jnz 2b\n\t"
            : [at] "+&r"(at), [as] "+&r"(as), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
            : [ldc] "r"(ldc_b), [ne] "r"(ne)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
        );
    }
}
static __attribute__((noinline)) void run_bp_128_sub_v256(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,
    const float * restrict xi, const float * restrict neg_eta)
{
    long ldc_b = (long)ldc * 4;
    { const int jb=0;
        const float *at = A128, *as = A128 + 56;
        const float *bp = Bp + jb * BP_STRIDE + 32;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        ptrdiff_t icnt = 32, gcnt = 0;
        __asm__ __volatile__ (
            ".p2align 5\n\t" "2:\n\t"
            MIX128_CORE_v256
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
            "addq $3872, %[at]\n\t" "addq $3816, %[as]\n\t" "subq $8064, %[bp]\n\t" "addq $16, %[xp]\n\t"
            "decq %[icnt]\n\t" "jnz 2b\n\t"
            : [at] "+&r"(at), [as] "+&r"(as), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
            : [ldc] "r"(ldc_b), [ne] "r"(ne)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
        );
    }
}
static __attribute__((noinline)) void run_bp_128_addx_v256(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,
    const float * restrict xi, const float * restrict neg_eta, const float * restrict X128)
{
    long ldc_b = (long)ldc * 4;
    { const int jb=0;
        const float *at = A128, *as = A128 + 56;
        const float *bp = Bp + jb * BP_STRIDE + 32;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        const float *xsrc = X128 + jb * 16;
        ptrdiff_t icnt = 32, gcnt = 0;
        __asm__ __volatile__ (
            ".p2align 5\n\t" "2:\n\t"
            MIX128_CORE_v256
            "vaddps    0(%[x]), %%ymm0, %%ymm0\n\t" "vaddps   32(%[x]), %%ymm1, %%ymm1\n\t"
            "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vaddps  512(%[x]), %%ymm2, %%ymm2\n\t" "vaddps  544(%[x]), %%ymm3, %%ymm3\n\t"
            "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vaddps 1024(%[x]), %%ymm4, %%ymm4\n\t" "vaddps 1056(%[x]), %%ymm5, %%ymm5\n\t"
            "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vaddps 1536(%[x]), %%ymm6, %%ymm6\n\t" "vaddps 1568(%[x]), %%ymm7, %%ymm7\n\t"
            "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "addq $2048, %[x]\n\t"
            "addq $3872, %[at]\n\t" "addq $3816, %[as]\n\t" "subq $8064, %[bp]\n\t" "addq $16, %[xp]\n\t"
            "decq %[icnt]\n\t" "jnz 2b\n\t"
            : [at] "+&r"(at), [as] "+&r"(as), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [x] "+&r"(xsrc), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
            : [ldc] "r"(ldc_b), [ne] "r"(ne)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
        );
    }
}
#define STD128_K_v512(oa, ob) \
    "vmovaps " #ob "(%[bp]),    %%ymm8\n\t" \
    "vmovaps " #ob "+32(%[bp]), %%ymm9\n\t" \
    "vbroadcastss " #oa "(%[as]),      %%ymm12\n\t" \
    "vbroadcastss " #oa "+2048(%[as]),  %%ymm13\n\t" \
    "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss " #oa "+4096(%[as]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss " #oa "+6144(%[as]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t" \
    "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"

#define TRK128_ROW_v512(ro, oa, c0, c1) \
    "vbroadcastss " #ro "+" #oa "(%[at]),   %%ymm12\n\t" \
    "vbroadcastss " #ro "+" #oa "+4(%[at]), %%ymm13\n\t" \
    "vaddps %%ymm10, %%ymm12, %%ymm14\n\t" \
    "vaddps %%ymm8,  %%ymm13, %%ymm15\n\t" \
    "vaddps %%ymm11, %%ymm12, %%ymm12\n\t" \
    "vaddps %%ymm9,  %%ymm13, %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%" c0 "\n\t" \
    "vfmadd231ps %%ymm13, %%ymm12, %%" c1 "\n\t"

#define SSP_128_v512(sa0, so0, sa1, so1, pa, po) \
    "vmovaps " #so0 "(%[bp]),    %%ymm8\n\t" \
    "vmovaps " #so0 "+32(%[bp]), %%ymm9\n\t" \
    "vbroadcastss " #sa0 "(%[as]),      %%ymm12\n\t" \
    "vbroadcastss " #sa0 "+2048(%[as]),  %%ymm13\n\t" \
    "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss " #sa0 "+4096(%[as]), %%ymm14\n\t" \
    "vmovaps " #so1 "(%[bp]),    %%ymm10\n\t" \
    "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss " #sa0 "+6144(%[as]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t" \
    "vmovaps " #so1 "+32(%[bp]), %%ymm11\n\t" \
    "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t" \
    "vbroadcastss " #sa1 "(%[as]),      %%ymm12\n\t" \
    "vbroadcastss " #sa1 "+2048(%[as]),  %%ymm13\n\t" \
    "vfmadd231ps %%ymm10, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss " #sa1 "+4096(%[as]), %%ymm14\n\t" \
    "vmovaps " #po "(%[bp]),    %%ymm8\n\t" \
    "vfmadd231ps %%ymm11, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss " #sa1 "+6144(%[as]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm10, %%ymm13, %%ymm2\n\t" \
    "vmovaps " #po "+32(%[bp]), %%ymm9\n\t" \
    "vfmadd231ps %%ymm11, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t" \
    "vmovaps " #po "+64(%[bp]), %%ymm10\n\t" \
    "vmovaps " #po "+96(%[bp]), %%ymm11\n\t" \
    TRK128_ROW_v512(   0, pa, "ymm0", "ymm1") \
    TRK128_ROW_v512( 2048, pa, "ymm2", "ymm3") \
    TRK128_ROW_v512(4096, pa, "ymm4", "ymm5") \
    TRK128_ROW_v512(6144, pa, "ymm6", "ymm7")

#define MIX128_CORE_v512 \
    "vmovaps   0(%[ne]), %%ymm8\n\t" "vmovaps  32(%[ne]), %%ymm9\n\t" \
    "vbroadcastss  0(%[xp]), %%ymm12\n\t" "vbroadcastss  4(%[xp]), %%ymm13\n\t" \
    "vsubps %%ymm12, %%ymm8, %%ymm0\n\t" "vbroadcastss  8(%[xp]), %%ymm14\n\t" \
    "vsubps %%ymm12, %%ymm9, %%ymm1\n\t" "vbroadcastss 12(%[xp]), %%ymm15\n\t" \
    "vsubps %%ymm13, %%ymm8, %%ymm2\n\t" "vsubps %%ymm13, %%ymm9, %%ymm3\n\t" \
    "vsubps %%ymm14, %%ymm8, %%ymm4\n\t" "vsubps %%ymm14, %%ymm9, %%ymm5\n\t" \
    "vsubps %%ymm15, %%ymm8, %%ymm6\n\t" "vsubps %%ymm15, %%ymm9, %%ymm7\n\t" \
    "movq $14, %[gcnt]\n\t" ".p2align 5\n\t" "1:\n\t" \
    SSP_128_v512(0, -128, 4, -64, 0, 0) \
    SSP_128_v512(8, 128, 12, 192, 8, 256) \
    STD128_K_v512(16, 384) \
    "addq $16,  %[at]\n\t" "addq $20,  %[as]\n\t" "addq $576, %[bp]\n\t" \
    "decq %[gcnt]\n\t" "jnz 1b\n\t" \
    STD128_K_v512(0, -128) STD128_K_v512(4, -64)

static __attribute__((noinline)) void run_bp_128_store_v512(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,
    const float * restrict xi, const float * restrict neg_eta)
{
    long ldc_b = (long)ldc * 4;
    { const int jb=0;
        const float *at = A128, *as = A128 + 56;
        const float *bp = Bp + jb * BP_STRIDE + 32;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        ptrdiff_t icnt = 32, gcnt = 0;
        __asm__ __volatile__ (
            ".p2align 5\n\t" "2:\n\t"
            MIX128_CORE_v512
            "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "addq $7968, %[at]\n\t" "addq $7912, %[as]\n\t" "subq $8064, %[bp]\n\t" "addq $16, %[xp]\n\t"
            "decq %[icnt]\n\t" "jnz 2b\n\t"
            : [at] "+&r"(at), [as] "+&r"(as), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
            : [ldc] "r"(ldc_b), [ne] "r"(ne)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
        );
    }
}
static __attribute__((noinline)) void run_bp_128_sub_v512(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,
    const float * restrict xi, const float * restrict neg_eta)
{
    long ldc_b = (long)ldc * 4;
    { const int jb=0;
        const float *at = A128, *as = A128 + 56;
        const float *bp = Bp + jb * BP_STRIDE + 32;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        ptrdiff_t icnt = 32, gcnt = 0;
        __asm__ __volatile__ (
            ".p2align 5\n\t" "2:\n\t"
            MIX128_CORE_v512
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
            "addq $7968, %[at]\n\t" "addq $7912, %[as]\n\t" "subq $8064, %[bp]\n\t" "addq $16, %[xp]\n\t"
            "decq %[icnt]\n\t" "jnz 2b\n\t"
            : [at] "+&r"(at), [as] "+&r"(as), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
            : [ldc] "r"(ldc_b), [ne] "r"(ne)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
        );
    }
}
static __attribute__((noinline)) void run_bp_128_addx_v512(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,
    const float * restrict xi, const float * restrict neg_eta, const float * restrict X128)
{
    long ldc_b = (long)ldc * 4;
    { const int jb=0;
        const float *at = A128, *as = A128 + 56;
        const float *bp = Bp + jb * BP_STRIDE + 32;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        const float *xsrc = X128 + jb * 16;
        ptrdiff_t icnt = 32, gcnt = 0;
        __asm__ __volatile__ (
            ".p2align 5\n\t" "2:\n\t"
            MIX128_CORE_v512
            "vaddps    0(%[x]), %%ymm0, %%ymm0\n\t" "vaddps   32(%[x]), %%ymm1, %%ymm1\n\t"
            "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vaddps  512(%[x]), %%ymm2, %%ymm2\n\t" "vaddps  544(%[x]), %%ymm3, %%ymm3\n\t"
            "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vaddps 1024(%[x]), %%ymm4, %%ymm4\n\t" "vaddps 1056(%[x]), %%ymm5, %%ymm5\n\t"
            "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vaddps 1536(%[x]), %%ymm6, %%ymm6\n\t" "vaddps 1568(%[x]), %%ymm7, %%ymm7\n\t"
            "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "addq $2048, %[x]\n\t"
            "addq $7968, %[at]\n\t" "addq $7912, %[as]\n\t" "subq $8064, %[bp]\n\t" "addq $16, %[xp]\n\t"
            "decq %[icnt]\n\t" "jnz 2b\n\t"
            : [at] "+&r"(at), [as] "+&r"(as), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [x] "+&r"(xsrc), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
            : [ldc] "r"(ldc_b), [ne] "r"(ne)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
        );
    }
}
static __attribute__((noinline)) void view_sum(const float *a,int lda,float *xi) {
    for(int i=0;i<128;i+=4) {
        const float *b=a+i*lda; __m256 s01=_mm256_setzero_ps(),s23=s01;
        for(int k=0;k<56;k+=8) {
            __m256 a0=_mm256_loadu_ps(b+k),a1=_mm256_loadu_ps(b+lda+k),a2=_mm256_loadu_ps(b+2*lda+k),a3=_mm256_loadu_ps(b+3*lda+k);
            s01=_mm256_fmadd_ps(_mm256_shuffle_ps(a0,a1,0x88),_mm256_shuffle_ps(a0,a1,0xdd),s01);
            s23=_mm256_fmadd_ps(_mm256_shuffle_ps(a2,a3,0x88),_mm256_shuffle_ps(a2,a3,0xdd),s23);
        }
        __m128 a01=_mm_add_ps(_mm256_castps256_ps128(s01),_mm256_extractf128_ps(s01,1)),a23=_mm_add_ps(_mm256_castps256_ps128(s23),_mm256_extractf128_ps(s23,1));
        _mm_store_ps(xi+i,_mm_add_ps(_mm_shuffle_ps(a01,a23,0x88),_mm_shuffle_ps(a01,a23,0xdd)));
        for(int r=0;r<4;++r) for(int k=56;k<56;k+=2) xi[i+r]+=b[r*lda+k]*b[r*lda+k+1];
    }
}
static __attribute__((noinline)) void strassen_256(
    const float * restrict A, int lda, const float * restrict B, int ldb, float * restrict C, int ldc) {
    const float *A11 = A, *A12 = A + 128, *A21 = A + (size_t)128 * lda, *A22 = A21 + 128;
    const float *B11 = B, *B12 = B + 128, *B21 = B + (size_t)128 * ldb, *B22 = B21 + 128;
    float *C11 = C, *C12 = C + 128, *C21 = C + (size_t)128 * ldc, *C22 = C21 + 128;

    sub_A_128_xi56(A11, lda, A21, lda, ws512b3.Xb1, ws512b3.xi);
    for (int jb = 0; jb < 8; ++jb) {
        sub_pack_panel_sspssps(B22 + jb * 16, ldb, B12 + jb * 16, ldb, ws512b3.Bp, ws512b3.neg_eta);
        run_bp_128_store(ws512b3.Xb1, ws512b3.Bp, C21 + jb * 16, ldc, ws512b3.xi, ws512b3.neg_eta);
    }

    add_A_128_xi56(A21, lda, A22, lda, ws512b3.Xb1, ws512b3.xi);
    for (int jb = 0; jb < 8; ++jb) {
        float *yp = ws512b3.Yb1 + jb * BP16_STRIDE;
        sub_pack_panel_sspssps(B12 + jb * 16, ldb, B11 + jb * 16, ldb, yp, ws512b3.neg_eta);
        run_bp_128_store(ws512b3.Xb1, yp, C22 + jb * 16, ldc, ws512b3.xi, ws512b3.neg_eta);
    }

    sub_A_128_xi56(ws512b3.Xb1, 128, A11, lda, ws512b3.Xb1, ws512b3.xi);
    for (int jb = 0; jb < 8; ++jb) {
        float *yp = ws512b3.Yb1 + jb * BP16_STRIDE;
        sub_row_minus_packed_sspssps(B22 + jb * 16, ldb, yp, ws512b3.neg_eta);
        run_bp_128_store(ws512b3.Xb1, yp, C12 + jb * 16, ldc, ws512b3.xi, ws512b3.neg_eta);
    }

    sub_A_128_xi56(A12, lda, ws512b3.Xb1, 128, ws512b3.Xb1, ws512b3.xi);
    for (int jb = 0; jb < 8; ++jb) {
        pack_panel_sspssps(B22 + jb * 16, ldb, ws512b3.Bp, ws512b3.neg_eta);
        run_bp_128_store(ws512b3.Xb1, ws512b3.Bp, C11 + jb * 16, ldc, ws512b3.xi, ws512b3.neg_eta);
    }

    view_sum(A11,lda,ws512b3.xi);
    for (int jb = 0; jb < 8; ++jb) {
        pack_panel_sspssps(B11 + jb * 16, ldb, ws512b3.Bp, ws512b3.neg_eta);
        if(lda==256) run_bp_128_store_v256(A11, ws512b3.Bp, ws512b3.Xb1 + jb * 16, 128, ws512b3.xi, ws512b3.neg_eta); else run_bp_128_store_v512(A11, ws512b3.Bp, ws512b3.Xb1 + jb * 16, 128, ws512b3.xi, ws512b3.neg_eta);
    }

    for (int i = 0; i < 128; ++i) {
        const float *x = ws512b3.Xb1 + (size_t)i * 128;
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

    view_sum(A22,lda,ws512b3.xi);
    for (int jb = 0; jb < 8; ++jb) {
        float *yp = ws512b3.Yb1 + jb * BP16_STRIDE;
        sub_packed_minus_row_sspssps(yp, B21 + jb * 16, ldb, ws512b3.neg_eta);
        if(lda==256) run_bp_128_sub_v256(A22, yp, C21 + jb * 16, ldc, ws512b3.xi, ws512b3.neg_eta); else run_bp_128_sub_v512(A22, yp, C21 + jb * 16, ldc, ws512b3.xi, ws512b3.neg_eta);
    }

    view_sum(A12,lda,ws512b3.xi);
    for (int jb = 0; jb < 8; ++jb) {
        pack_panel_sspssps(B21 + jb * 16, ldb, ws512b3.Bp, ws512b3.neg_eta);
        if(lda==256) run_bp_128_addx_v256(A12, ws512b3.Bp, C11 + jb * 16, ldc, ws512b3.xi, ws512b3.neg_eta, ws512b3.Xb1 + jb * 16); else run_bp_128_addx_v512(A12, ws512b3.Bp, C11 + jb * 16, ldc, ws512b3.xi, ws512b3.neg_eta, ws512b3.Xb1 + jb * 16);
    }
}static __attribute__((noinline)) void product_bias256(
    const float * restrict A, int lda, const float * restrict B, int ldb, float * restrict C, int ldc,const float *bias) {
    const float *A11 = A, *A12 = A + 128, *A21 = A + (size_t)128 * lda, *A22 = A21 + 128;
    const float *B11 = B, *B12 = B + 128, *B21 = B + (size_t)128 * ldb, *B22 = B21 + 128;
    float *C11 = C, *C12 = C + 128, *C21 = C + (size_t)128 * ldc, *C22 = C21 + 128;

    sub_A_128_xi56(A11, lda, A21, lda, ws512b3.Xb1, ws512b3.xi);
    for (int jb = 0; jb < 8; ++jb) {
        sub_pack_panel_sspssps(B22 + jb * 16, ldb, B12 + jb * 16, ldb, ws512b3.Bp, ws512b3.neg_eta);
        run_bp_128_store(ws512b3.Xb1, ws512b3.Bp, C21 + jb * 16, ldc, ws512b3.xi, ws512b3.neg_eta);
    }

    add_A_128_xi56(A21, lda, A22, lda, ws512b3.Xb1, ws512b3.xi);
    for (int jb = 0; jb < 8; ++jb) {
        float *yp = ws512b3.Yb1 + jb * BP16_STRIDE;
        sub_pack_panel_sspssps(B12 + jb * 16, ldb, B11 + jb * 16, ldb, yp, ws512b3.neg_eta);
        run_bp_128_store(ws512b3.Xb1, yp, C22 + jb * 16, ldc, ws512b3.xi, ws512b3.neg_eta);
    }

    sub_A_128_xi56(ws512b3.Xb1, 128, A11, lda, ws512b3.Xb1, ws512b3.xi);
    for (int jb = 0; jb < 8; ++jb) {
        float *yp = ws512b3.Yb1 + jb * BP16_STRIDE;
        sub_row_minus_packed_sspssps(B22 + jb * 16, ldb, yp, ws512b3.neg_eta);
        run_bp_128_store(ws512b3.Xb1, yp, C12 + jb * 16, ldc, ws512b3.xi, ws512b3.neg_eta);
    }

    sub_A_128_xi56(A12, lda, ws512b3.Xb1, 128, ws512b3.Xb1, ws512b3.xi);
    for (int jb = 0; jb < 8; ++jb) {
        pack_panel_sspssps(B22 + jb * 16, ldb, ws512b3.Bp, ws512b3.neg_eta);
        run_bp_128_store(ws512b3.Xb1, ws512b3.Bp, C11 + jb * 16, ldc, ws512b3.xi, ws512b3.neg_eta);
    }

    view_sum(A11,lda,ws512b3.xi);
    for (int jb = 0; jb < 8; ++jb) {
        pack_panel_sspssps(B11 + jb * 16, ldb, ws512b3.Bp, ws512b3.neg_eta);
        if(lda==256) run_bp_128_store_v256(A11, ws512b3.Bp, ws512b3.Xb1 + jb * 16, 128, ws512b3.xi, ws512b3.neg_eta); else run_bp_128_store_v512(A11, ws512b3.Bp, ws512b3.Xb1 + jb * 16, 128, ws512b3.xi, ws512b3.neg_eta);
    }

    for (int i = 0; i < 128; ++i) {
        const float *x = ws512b3.Xb1 + (size_t)i * 128;
        float *c11 = C11 + (size_t)i * ldc, *c12 = C12 + (size_t)i * ldc;
        float *c21 = C21 + (size_t)i * ldc, *c22 = C22 + (size_t)i * ldc;
        for (int j = 0; j < 128; j += 16) {
            __m256 u2a = _mm256_add_ps(_mm256_load_ps(x + j),     _mm256_loadu_ps(c12 + j));
            __m256 u2b = _mm256_add_ps(_mm256_load_ps(x + j + 8), _mm256_loadu_ps(c12 + j + 8));
            __m256 u3a = _mm256_add_ps(u2a, _mm256_loadu_ps(c21 + j));
            __m256 u3b = _mm256_add_ps(u2b, _mm256_loadu_ps(c21 + j + 8));
            __m256 p5a = _mm256_loadu_ps(c22 + j);
            __m256 p5b = _mm256_loadu_ps(c22 + j + 8);
            _mm256_storeu_ps(c21+j+0,_mm256_add_ps(_mm256_loadu_ps(bias+i*256+j+128*256+0),u3a));
            _mm256_storeu_ps(c22+j+0,_mm256_add_ps(_mm256_loadu_ps(bias+i*256+j+128*256+128+0),_mm256_add_ps(u3a,p5a)));
            _mm256_storeu_ps(c12+j+0,_mm256_add_ps(_mm256_loadu_ps(bias+i*256+j+128+0),_mm256_add_ps(_mm256_add_ps(u2a,p5a),_mm256_loadu_ps(c11+j+0))));
            _mm256_store_ps(ws512b3.Xb1+i*128+j+0,_mm256_add_ps(_mm256_load_ps(x+j+0),_mm256_load_ps(bias+i*256+j+0)));
            _mm256_storeu_ps(c21+j+8,_mm256_add_ps(_mm256_loadu_ps(bias+i*256+j+128*256+8),u3b));
            _mm256_storeu_ps(c22+j+8,_mm256_add_ps(_mm256_loadu_ps(bias+i*256+j+128*256+128+8),_mm256_add_ps(u3b,p5b)));
            _mm256_storeu_ps(c12+j+8,_mm256_add_ps(_mm256_loadu_ps(bias+i*256+j+128+8),_mm256_add_ps(_mm256_add_ps(u2b,p5b),_mm256_loadu_ps(c11+j+8))));
            _mm256_store_ps(ws512b3.Xb1+i*128+j+8,_mm256_add_ps(_mm256_load_ps(x+j+8),_mm256_load_ps(bias+i*256+j+8)));
        }
    }

    view_sum(A22,lda,ws512b3.xi);
    for (int jb = 0; jb < 8; ++jb) {
        float *yp = ws512b3.Yb1 + jb * BP16_STRIDE;
        sub_packed_minus_row_sspssps(yp, B21 + jb * 16, ldb, ws512b3.neg_eta);
        if(lda==256) run_bp_128_sub_v256(A22, yp, C21 + jb * 16, ldc, ws512b3.xi, ws512b3.neg_eta); else run_bp_128_sub_v512(A22, yp, C21 + jb * 16, ldc, ws512b3.xi, ws512b3.neg_eta);
    }

    view_sum(A12,lda,ws512b3.xi);
    for (int jb = 0; jb < 8; ++jb) {
        pack_panel_sspssps(B21 + jb * 16, ldb, ws512b3.Bp, ws512b3.neg_eta);
        if(lda==256) run_bp_128_addx_v256(A12, ws512b3.Bp, C11 + jb * 16, ldc, ws512b3.xi, ws512b3.neg_eta, ws512b3.Xb1 + jb * 16); else run_bp_128_addx_v512(A12, ws512b3.Bp, C11 + jb * 16, ldc, ws512b3.xi, ws512b3.neg_eta, ws512b3.Xb1 + jb * 16);
    }
}static __attribute__((noinline)) void plus_v512(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,
    const float * restrict xi, const float * restrict neg_eta)
{
    long ldc_b = (long)ldc * 4;
    { const int jb=0;
        const float *at = A128, *as = A128 + 56;
        const float *bp = Bp + jb * BP_STRIDE + 32;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        ptrdiff_t icnt = 32, gcnt = 0;
        __asm__ __volatile__ (
            ".p2align 5\n\t" "2:\n\t"
            MIX128_CORE_v512
            "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t"
            "vaddps %%ymm0, %%ymm8, %%ymm0\n\t" "vaddps %%ymm1, %%ymm9, %%ymm1\n\t"
            "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t"
            "vaddps %%ymm2, %%ymm8, %%ymm2\n\t" "vaddps %%ymm3, %%ymm9, %%ymm3\n\t"
            "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t"
            "vaddps %%ymm4, %%ymm8, %%ymm4\n\t" "vaddps %%ymm5, %%ymm9, %%ymm5\n\t"
            "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t"
            "vaddps %%ymm6, %%ymm8, %%ymm6\n\t" "vaddps %%ymm7, %%ymm9, %%ymm7\n\t"
            "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "addq $7968, %[at]\n\t" "addq $7912, %[as]\n\t" "subq $8064, %[bp]\n\t" "addq $16, %[xp]\n\t"
            "decq %[icnt]\n\t" "jnz 2b\n\t"
            : [at] "+&r"(at), [as] "+&r"(as), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
            : [ldc] "r"(ldc_b), [ne] "r"(ne)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
        );
    }
}
static __attribute__((noinline)) void subsum_v512(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,
    const float * restrict xi, const float * restrict neg_eta, const float * restrict X128)
{
    long ldc_b = (long)ldc * 4;
    { const int jb=0;
        const float *at = A128, *as = A128 + 56;
        const float *bp = Bp + jb * BP_STRIDE + 32;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        const float *xsrc = X128 + jb * 16;
        ptrdiff_t icnt = 32, gcnt = 0;
        __asm__ __volatile__ (
            ".p2align 5\n\t" "2:\n\t"
            MIX128_CORE_v512
            "vaddps    0(%[x]), %%ymm0, %%ymm0\n\t" "vaddps   32(%[x]), %%ymm1, %%ymm1\n\t"
            "vmovups 0(%[cp]), %%ymm8\n\t" "vsubps %%ymm0, %%ymm8, %%ymm0\n\t" "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups 32(%[cp]), %%ymm9\n\t" "vsubps %%ymm1, %%ymm9, %%ymm1\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vaddps  512(%[x]), %%ymm2, %%ymm2\n\t" "vaddps  544(%[x]), %%ymm3, %%ymm3\n\t"
            "vmovups 0(%[cp]), %%ymm8\n\t" "vsubps %%ymm2, %%ymm8, %%ymm2\n\t" "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups 32(%[cp]), %%ymm9\n\t" "vsubps %%ymm3, %%ymm9, %%ymm3\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vaddps 1024(%[x]), %%ymm4, %%ymm4\n\t" "vaddps 1056(%[x]), %%ymm5, %%ymm5\n\t"
            "vmovups 0(%[cp]), %%ymm8\n\t" "vsubps %%ymm4, %%ymm8, %%ymm4\n\t" "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups 32(%[cp]), %%ymm9\n\t" "vsubps %%ymm5, %%ymm9, %%ymm5\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vaddps 1536(%[x]), %%ymm6, %%ymm6\n\t" "vaddps 1568(%[x]), %%ymm7, %%ymm7\n\t"
            "vmovups 0(%[cp]), %%ymm8\n\t" "vsubps %%ymm6, %%ymm8, %%ymm6\n\t" "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups 32(%[cp]), %%ymm9\n\t" "vsubps %%ymm7, %%ymm9, %%ymm7\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "addq $2048, %[x]\n\t"
            "addq $7968, %[at]\n\t" "addq $7912, %[as]\n\t" "subq $8064, %[bp]\n\t" "addq $16, %[xp]\n\t"
            "decq %[icnt]\n\t" "jnz 2b\n\t"
            : [at] "+&r"(at), [as] "+&r"(as), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [x] "+&r"(xsrc), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
            : [ldc] "r"(ldc_b), [ne] "r"(ne)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
        );
    }
}
static __attribute__((noinline)) void product_sub256(
    const float * restrict A, int lda, const float * restrict B, int ldb, float * restrict C, int ldc,float *restrict target) {
    const float *A11 = A, *A12 = A + 128, *A21 = A + (size_t)128 * lda, *A22 = A21 + 128;
    const float *B11 = B, *B12 = B + 128, *B21 = B + (size_t)128 * ldb, *B22 = B21 + 128;
    float *C11 = C, *C12 = C + 128, *C21 = C + (size_t)128 * ldc, *C22 = C21 + 128;

    sub_A_128_xi56(A11, lda, A21, lda, ws512b3.Xb1, ws512b3.xi);
    for (int jb = 0; jb < 8; ++jb) {
        sub_pack_panel_sspssps(B22 + jb * 16, ldb, B12 + jb * 16, ldb, ws512b3.Bp, ws512b3.neg_eta);
        run_bp_128_store(ws512b3.Xb1, ws512b3.Bp, C21 + jb * 16, ldc, ws512b3.xi, ws512b3.neg_eta);
    }

    add_A_128_xi56(A21, lda, A22, lda, ws512b3.Xb1, ws512b3.xi);
    for (int jb = 0; jb < 8; ++jb) {
        float *yp = ws512b3.Yb1 + jb * BP16_STRIDE;
        sub_pack_panel_sspssps(B12 + jb * 16, ldb, B11 + jb * 16, ldb, yp, ws512b3.neg_eta);
        run_bp_128_store(ws512b3.Xb1, yp, C22 + jb * 16, ldc, ws512b3.xi, ws512b3.neg_eta);
    }

    sub_A_128_xi56(ws512b3.Xb1, 128, A11, lda, ws512b3.Xb1, ws512b3.xi);
    for (int jb = 0; jb < 8; ++jb) {
        float *yp = ws512b3.Yb1 + jb * BP16_STRIDE;
        sub_row_minus_packed_sspssps(B22 + jb * 16, ldb, yp, ws512b3.neg_eta);
        run_bp_128_store(ws512b3.Xb1, yp, C12 + jb * 16, ldc, ws512b3.xi, ws512b3.neg_eta);
    }

    sub_A_128_xi56(A12, lda, ws512b3.Xb1, 128, ws512b3.Xb1, ws512b3.xi);
    for (int jb = 0; jb < 8; ++jb) {
        pack_panel_sspssps(B22 + jb * 16, ldb, ws512b3.Bp, ws512b3.neg_eta);
        run_bp_128_store(ws512b3.Xb1, ws512b3.Bp, C11 + jb * 16, ldc, ws512b3.xi, ws512b3.neg_eta);
    }

    view_sum(A11,lda,ws512b3.xi);
    for (int jb = 0; jb < 8; ++jb) {
        pack_panel_sspssps(B11 + jb * 16, ldb, ws512b3.Bp, ws512b3.neg_eta);
        run_bp_128_store_v512(A11, ws512b3.Bp, ws512b3.Xb1 + jb * 16, 128, ws512b3.xi, ws512b3.neg_eta);
    }

    for (int i = 0; i < 128; ++i) {
        const float *x = ws512b3.Xb1 + (size_t)i * 128;
        float *c11 = C11 + (size_t)i * ldc, *c12 = C12 + (size_t)i * ldc;
        float *c21 = C21 + (size_t)i * ldc, *c22 = C22 + (size_t)i * ldc;
        for (int j = 0; j < 128; j += 16) {
            __m256 u2a = _mm256_add_ps(_mm256_load_ps(x + j),     _mm256_loadu_ps(c12 + j));
            __m256 u2b = _mm256_add_ps(_mm256_load_ps(x + j + 8), _mm256_loadu_ps(c12 + j + 8));
            __m256 u3a = _mm256_add_ps(u2a, _mm256_loadu_ps(c21 + j));
            __m256 u3b = _mm256_add_ps(u2b, _mm256_loadu_ps(c21 + j + 8));
            __m256 p5a = _mm256_loadu_ps(c22 + j);
            __m256 p5b = _mm256_loadu_ps(c22 + j + 8);
            _mm256_storeu_ps(target+i*ldc+j+128*ldc+0,_mm256_sub_ps(_mm256_loadu_ps(target+i*ldc+j+128*ldc+0),u3a));
            _mm256_storeu_ps(target+i*ldc+j+128*ldc+128+0,_mm256_sub_ps(_mm256_loadu_ps(target+i*ldc+j+128*ldc+128+0),_mm256_add_ps(u3a,p5a)));
            _mm256_storeu_ps(target+i*ldc+j+128+0,_mm256_sub_ps(_mm256_loadu_ps(target+i*ldc+j+128+0),_mm256_add_ps(_mm256_add_ps(u2a,p5a),_mm256_loadu_ps(c11+j+0))));
            _mm256_storeu_ps(target+i*ldc+j+128*ldc+8,_mm256_sub_ps(_mm256_loadu_ps(target+i*ldc+j+128*ldc+8),u3b));
            _mm256_storeu_ps(target+i*ldc+j+128*ldc+128+8,_mm256_sub_ps(_mm256_loadu_ps(target+i*ldc+j+128*ldc+128+8),_mm256_add_ps(u3b,p5b)));
            _mm256_storeu_ps(target+i*ldc+j+128+8,_mm256_sub_ps(_mm256_loadu_ps(target+i*ldc+j+128+8),_mm256_add_ps(_mm256_add_ps(u2b,p5b),_mm256_loadu_ps(c11+j+8))));
        }
    }

    view_sum(A22,lda,ws512b3.xi);
    for (int jb = 0; jb < 8; ++jb) {
        float *yp = ws512b3.Yb1 + jb * BP16_STRIDE;
        sub_packed_minus_row_sspssps(yp, B21 + jb * 16, ldb, ws512b3.neg_eta);
        plus_v512(A22, yp, target + 128*ldc + jb * 16, ldc, ws512b3.xi, ws512b3.neg_eta);
    }

    view_sum(A12,lda,ws512b3.xi);
    for (int jb = 0; jb < 8; ++jb) {
        pack_panel_sspssps(B21 + jb * 16, ldb, ws512b3.Bp, ws512b3.neg_eta);
        subsum_v512(A12, ws512b3.Bp, target + jb * 16, ldc, ws512b3.xi, ws512b3.neg_eta, ws512b3.Xb1 + jb * 16);
    }
}
#endif

__attribute__((aligned(64)))
void challenge_gemm(const float * restrict A, const float * restrict B, float * restrict C,
                    int M, int N, int K) {
#if defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 512) | (N ^ 512) | (K ^ 512)) == 0, 1)) {
        const int lda = 512, ldb = 512, ldc = 512;
        const float *A11 = A, *A12 = A + 256, *A21 = A + 256 * 512, *A22 = A21 + 256;
        const float *B11 = B, *B12 = B + 256, *B21 = B + 256 * 512, *B22 = B21 + 256;
        float *C11 = C, *C12 = C + 256, *C21 = C + 256 * 512, *C22 = C21 + 256;

        for (int i = 0; i < 256; ++i) {
            const float *a11 = A11 + (size_t)i * 512, *a21 = A21 + (size_t)i * 512;
            const float *b22 = B22 + (size_t)i * 512, *b12 = B12 + (size_t)i * 512;
            float *x = ws512b3.Xb0 + (size_t)i * 256, *y = ws512b3.Yb0 + (size_t)i * 256;
            for (int j = 0; j < 256; j += 16) {
                _mm256_store_ps(x + j,     _mm256_sub_ps(_mm256_loadu_ps(a11 + j),     _mm256_loadu_ps(a21 + j)));
                _mm256_store_ps(x + j + 8, _mm256_sub_ps(_mm256_loadu_ps(a11 + j + 8), _mm256_loadu_ps(a21 + j + 8)));
                _mm256_store_ps(y + j,     _mm256_sub_ps(_mm256_loadu_ps(b22 + j),     _mm256_loadu_ps(b12 + j)));
                _mm256_store_ps(y + j + 8, _mm256_sub_ps(_mm256_loadu_ps(b22 + j + 8), _mm256_loadu_ps(b12 + j + 8)));
            }
        }
        strassen_256(ws512b3.Xb0, 256, ws512b3.Yb0, 256, C21, ldc);

        for (int i = 0; i < 256; ++i) {
            const float *a21 = A21 + (size_t)i * 512, *a22 = A22 + (size_t)i * 512;
            const float *b12 = B12 + (size_t)i * 512, *b11 = B11 + (size_t)i * 512;
            float *x = ws512b3.Xb0 + (size_t)i * 256, *y = ws512b3.Yb0 + (size_t)i * 256;
            for (int j = 0; j < 256; j += 16) {
                _mm256_store_ps(x + j,     _mm256_add_ps(_mm256_loadu_ps(a21 + j),     _mm256_loadu_ps(a22 + j)));
                _mm256_store_ps(x + j + 8, _mm256_add_ps(_mm256_loadu_ps(a21 + j + 8), _mm256_loadu_ps(a22 + j + 8)));
                _mm256_store_ps(y + j,     _mm256_sub_ps(_mm256_loadu_ps(b12 + j),     _mm256_loadu_ps(b11 + j)));
                _mm256_store_ps(y + j + 8, _mm256_sub_ps(_mm256_loadu_ps(b12 + j + 8), _mm256_loadu_ps(b11 + j + 8)));
            }
        }
        strassen_256(ws512b3.Xb0, 256, ws512b3.Yb0, 256, C22, ldc);

        for (int i = 0; i < 256; ++i) {
            const float *a11 = A11 + (size_t)i * 512, *b22 = B22 + (size_t)i * 512;
            float *x = ws512b3.Xb0 + (size_t)i * 256, *y = ws512b3.Yb0 + (size_t)i * 256;
            for (int j = 0; j < 256; j += 16) {
                _mm256_store_ps(x + j,     _mm256_sub_ps(_mm256_load_ps(x + j),     _mm256_loadu_ps(a11 + j)));
                _mm256_store_ps(x + j + 8, _mm256_sub_ps(_mm256_load_ps(x + j + 8), _mm256_loadu_ps(a11 + j + 8)));
                _mm256_store_ps(y + j,     _mm256_sub_ps(_mm256_loadu_ps(b22 + j),     _mm256_load_ps(y + j)));
                _mm256_store_ps(y + j + 8, _mm256_sub_ps(_mm256_loadu_ps(b22 + j + 8), _mm256_load_ps(y + j + 8)));
            }
        }
        strassen_256(ws512b3.Xb0, 256, ws512b3.Yb0, 256, C12, ldc);

        for (int i = 0; i < 256; ++i) {
            const float *a12 = A12 + (size_t)i * 512;
            float *x = ws512b3.Xb0 + (size_t)i * 256;
            for (int j = 0; j < 256; j += 16) {
                _mm256_store_ps(x + j,     _mm256_sub_ps(_mm256_loadu_ps(a12 + j),     _mm256_load_ps(x + j)));
                _mm256_store_ps(x + j + 8, _mm256_sub_ps(_mm256_loadu_ps(a12 + j + 8), _mm256_load_ps(x + j + 8)));
            }
        }
        strassen_256(ws512b3.Xb0, 256, B22, ldb, C11, ldc);

        strassen_256(A11, lda, B11, ldb, ws512b3.Xb0, 256);

        for (int i = 0; i < 256; ++i) {
            const float *x = ws512b3.Xb0 + (size_t)i * 256, *b21 = B21 + (size_t)i * 512;
            float *y = ws512b3.Yb0 + (size_t)i * 256;
            float *c11 = C11 + (size_t)i * ldc, *c12 = C12 + (size_t)i * ldc;
            float *c21 = C21 + (size_t)i * ldc, *c22 = C22 + (size_t)i * ldc;
            for (int j = 0; j < 256; j += 16) {
                _mm256_store_ps(y + j,     _mm256_sub_ps(_mm256_load_ps(y + j),     _mm256_loadu_ps(b21 + j)));
                _mm256_store_ps(y + j + 8, _mm256_sub_ps(_mm256_load_ps(y + j + 8), _mm256_loadu_ps(b21 + j + 8)));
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

        product_sub256(A22,lda,ws512b3.Yb0,256,C11,ldc,C21);
        product_bias256(A12,lda,B21,ldb,C11,ldc,ws512b3.Xb0);
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}
