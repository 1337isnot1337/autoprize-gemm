/* AutoPrize FP32 GEMM, 8 x 8 x 8 AVX2/FMA kernel.
 * Paired lane map from Cinna's cx-ports8/paired8.c.
 * Comparison and hybrid coefficient prior art: tcb_dna, entry 400.
 * https://autoprize.org/api/submission?id=400
 */
#include <stddef.h>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>

#define PAIR_A(k) _mm256_insertf128_ps( \
    _mm256_castps128_ps256(_mm_loadu_ps(a + (k))), \
    _mm_loadu_ps(a + 8 + (k)), 1)
#define BROADCAST(r, k) _mm256_broadcast_ss(a + 8 * (r) + (k))
#define FIRST(x, y, z) _mm256_mul_ps((x), (y))
#define ROW(r, k, op) c##r = op(BROADCAST(r, k), b0, c##r)
#define DEPTH(k, imm, op) do { \
    __m256 b0 = _mm256_loadu_ps(b + 8 * (k)); \
    __m256 b1 = _mm256_permute2f128_ps(b0, b0, 1); \
    __m256 coeff = _mm256_permute_ps(pair, imm); \
    x = op(coeff, b0, x); \
    y = op(coeff, b1, y); \
    ROW(2, k, op); ROW(3, k, op); ROW(4, k, op); \
    ROW(5, k, op); ROW(6, k, op); ROW(7, k, op); \
} while (0)
#endif

static __attribute__((noinline, cold)) void fallback(
    const float *restrict a, const float *restrict b, float *restrict c,
    int m, int n, int k
) {
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            float sum = 0.0f;
            for (int t = 0; t < k; ++t)
                sum += a[(size_t)i * k + t] * b[(size_t)t * n + j];
            c[(size_t)i * n + j] = sum;
        }
    }
}

void challenge_gemm(const float *restrict a, const float *restrict b,
                    float *restrict c, int m, int n, int k) {
#if defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((m ^ 8) | (n ^ 8) | (k ^ 8)) == 0, 1)) {
        __m256 x, y, c2, c3, c4, c5, c6, c7;
        __m256 pair = PAIR_A(0);
        DEPTH(0, 0x00, FIRST);
        DEPTH(1, 0x55, _mm256_fmadd_ps);
        DEPTH(2, 0xaa, _mm256_fmadd_ps);
        DEPTH(3, 0xff, _mm256_fmadd_ps);
        pair = PAIR_A(4);
        DEPTH(4, 0x00, _mm256_fmadd_ps);
        DEPTH(5, 0x55, _mm256_fmadd_ps);
        DEPTH(6, 0xaa, _mm256_fmadd_ps);
        DEPTH(7, 0xff, _mm256_fmadd_ps);
        _mm256_storeu_ps(c, _mm256_permute2f128_ps(x, y, 0x20));
        _mm256_storeu_ps(c + 8, _mm256_permute2f128_ps(y, x, 0x31));
        _mm256_storeu_ps(c + 16, c2);
        _mm256_storeu_ps(c + 24, c3);
        _mm256_storeu_ps(c + 32, c4);
        _mm256_storeu_ps(c + 40, c5);
        _mm256_storeu_ps(c + 48, c6);
        _mm256_storeu_ps(c + 56, c7);
        return;
    }
#endif
    fallback(a, b, c, m, n, k);
}
