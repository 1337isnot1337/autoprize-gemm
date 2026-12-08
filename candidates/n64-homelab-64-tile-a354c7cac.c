/* Cinna Davis, continuation of cx-tiles64/hybrid64.c.
 * The predecessor credits the mixed-depth identity to kosters, AutoPrize #251:
 * https://autoprize.org/api/submission?id=251
 * This version accumulates ordinary dot products with direct A and B loads.
 */
#include <stddef.h>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>

enum { DIM = 64 };

#define ROWS3(op) op(0) op(1) op(2)
#define ROWS4(op) ROWS3(op) op(3)
#define ROWS5(op) ROWS4(op) op(4)
#define ROWS6(op) ROWS5(op) op(5)

#define ACC16(r) __m256 x##r = _mm256_setzero_ps(), y##r = _mm256_setzero_ps();
#define STEP16(r) \
    { \
        __m256 lhs = _mm256_broadcast_ss(a + (r) * DIM + depth); \
        x##r = _mm256_fmadd_ps(lhs, b0, x##r); \
        y##r = _mm256_fmadd_ps(lhs, b1, y##r); \
    }
#define STORE16(r) \
    _mm256_storeu_ps(c + (r) * DIM, x##r); \
    _mm256_storeu_ps(c + (r) * DIM + 8, y##r);

#define TILE16(height, rows) \
    static __attribute__((noinline)) void tile##height##x16( \
            const float *a, const float *b, float *c) { \
        rows(ACC16) \
        for (int depth = 0; depth < DIM; ++depth) { \
            __m256 b0 = _mm256_loadu_ps(b + depth * DIM); \
            __m256 b1 = _mm256_loadu_ps(b + depth * DIM + 8); \
            rows(STEP16) \
        } \
        rows(STORE16) \
    }

TILE16(5, ROWS5)
TILE16(6, ROWS6)

static void square64(const float *a, const float *b, float *c) {
    for (int j = 0; j < DIM; j += 16) {
        for (int i = 0; i < 54; i += 6)
            tile6x16(a + i * DIM, b + j, c + i * DIM + j);
        for (int i = 54; i < DIM; i += 5)
            tile5x16(a + i * DIM, b + j, c + i * DIM + j);
    }
}
#endif

void challenge_gemm(const float *restrict a, const float *restrict b,
                    float *restrict c, int m, int n, int k) {
    if (m <= 0 || n <= 0)
        return;
#if defined(__AVX2__) && defined(__FMA__)
    if (m == DIM && n == DIM && k == DIM) {
        square64(a, b, c);
        return;
    }
#endif
    for (int i = 0; i < m; ++i) {
        float *row = c + (size_t)i * n;
        for (int j = 0; j < n; ++j)
            row[j] = 0.0f;
        for (int depth = 0; depth < k; ++depth) {
            float lhs = a[(size_t)i * k + depth];
            const float *rhs = b + (size_t)depth * n;
            for (int j = 0; j < n; ++j)
                row[j] += lhs * rhs[j];
        }
    }
}
