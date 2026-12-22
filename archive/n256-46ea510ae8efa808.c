/*
 * AutoPrize FP32 GEMM, row-major C = A B.
 *
 * The experiments started with the compact seven-product order by kosters,
 * #533 (https://autoprize.org/api/submission?id=533), and the four-row,
 * eight-depth left packing by Davis, #525
 * (https://autoprize.org/api/submission?id=525). Davis credits the original
 * panel implementation by tcb_dna, #456
 * (https://autoprize.org/api/submission?id=456).
 *
 * This implementation keeps the four-row layout and uses direct FMA with
 * 24-column panels and a 16-column tail. Each packed right panel serves both
 * 128-row slabs. The two depth halves are reduced independently and summed.
 * Each FMA pairs A[i,k] with B[k,j], so exact reciprocal power-of-two scaling
 * at any k leaves its product unchanged within the representable range.
 */

#include <stddef.h>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>

enum { side = 256, half = 128, panel_width = 24 };

struct workspace {
    _Alignas(64) float left[2][half * half];
    _Alignas(64) float right[half * panel_width];
};

static inline __attribute__((always_inline))
void pack_left(const float *restrict src, float *restrict dst)
{
    for (int i = 0; i < half; i += 4) {
        for (int k = 0; k < half; k += 8) {
            float *stripe = dst + i * half + 4 * k;
            for (int row = 0; row < 4; ++row) {
                __m256 v = _mm256_loadu_ps(src + (i + row) * side + k);
                _mm256_store_ps(stripe + row * 8, v);
            }
        }
    }
}

static inline __attribute__((always_inline))
void pack_right(const float *restrict src, float *restrict dst, int width)
{
    for (int k = 0; k < half; ++k) {
        for (int col = 0; col < width; col += 8) {
            __m256 v = _mm256_loadu_ps(src + k * side + col);
            _mm256_store_ps(dst + k * width + col, v);
        }
    }
}

static inline __attribute__((always_inline))
void store_vector(float *dst, __m256 value, int add)
{
    if (add) value = _mm256_add_ps(_mm256_loadu_ps(dst), value);
    _mm256_storeu_ps(dst, value);
}

/*
 * The callers fix the panel width and store mode. Keep the output tile live
 * over a complete depth slab. Each left stripe has eight scalars per row.
 */
#define ACCUMULATE_ROW(r) do {                                            \
    __m256 av = _mm256_broadcast_ss(a + (r) * 8 + s);                     \
    c##r##0 = _mm256_fmadd_ps(av, b0, c##r##0);                          \
    c##r##1 = _mm256_fmadd_ps(av, b1, c##r##1);                          \
    if (width == panel_width) c##r##2 = _mm256_fmadd_ps(av, b2, c##r##2); \
} while (0)

#define STORE_ROW(r) do {                                                 \
    float *d = c + (i + (r)) * side;                                      \
    store_vector(d, c##r##0, add);                                        \
    store_vector(d + 8, c##r##1, add);                                    \
    if (width == panel_width) store_vector(d + 16, c##r##2, add);         \
} while (0)

static inline __attribute__((always_inline))
void run_panel(const float *restrict a_pack, const float *restrict b_pack,
               float *restrict c, int width, int add)
{
    for (int i = 0; i < half; i += 4) {
        const float *a = a_pack + i * half;
        const float *b = b_pack;
        const __m256 zero = _mm256_setzero_ps();
        __m256 c00 = zero, c01 = zero, c02 = zero;
        __m256 c10 = zero, c11 = zero, c12 = zero;
        __m256 c20 = zero, c21 = zero, c22 = zero;
        __m256 c30 = zero, c31 = zero, c32 = zero;

        for (int k = 0; k < half; k += 8, a += 32) {
            #pragma GCC unroll 2
            for (int s = 0; s < 8; ++s, b += width) {
                __m256 b0 = _mm256_load_ps(b);
                __m256 b1 = _mm256_load_ps(b + 8);
                __m256 b2 = width == panel_width ? _mm256_load_ps(b + 16) : zero;
                ACCUMULATE_ROW(0);
                ACCUMULATE_ROW(1);
                ACCUMULATE_ROW(2);
                ACCUMULATE_ROW(3);
            }
        }

        STORE_ROW(0);
        STORE_ROW(1);
        STORE_ROW(2);
        STORE_ROW(3);
    }
}
#undef ACCUMULATE_ROW
#undef STORE_ROW

static inline __attribute__((always_inline))
void multiply_panel(struct workspace *w, const float *b, float *c, int width,
                    int add)
{
    pack_right(b, w->right, width);
    run_panel(w->left[0], w->right, c, width, add);
    run_panel(w->left[1], w->right, c + half * side, width, add);
}

static inline __attribute__((always_inline))
void multiply_depth_half(struct workspace *w, const float *a, const float *b,
                         float *c, int add)
{
    pack_left(a, w->left[0]);
    pack_left(a + half * side, w->left[1]);
    for (int j = 0; j < side - side % panel_width; j += panel_width) {
        multiply_panel(w, b + j, c + j, panel_width, add);
    }
    multiply_panel(w, b + side - 16, c + side - 16, 16, add);
}

static __attribute__((noinline))
void square_gemm(const float *a, const float *b, float *c)
{
    struct workspace w;
    multiply_depth_half(&w, a, b, c, 0);
    multiply_depth_half(&w, a + half, b + half * side, c, 1);
}
#endif

void challenge_gemm(const float *restrict a, const float *restrict b,
                    float *restrict c, int m, int n, int k)
{
#if defined(__AVX2__) && defined(__FMA__)
    if (m == side && n == side && k == side) {
        square_gemm(a, b, c);
        return;
    }
#endif
    if (m <= 0 || n <= 0) return;
    for (int i = 0; i < m; ++i) {
        float *row = c + (size_t)i * n;
        for (int j = 0; j < n; ++j) row[j] = 0.0f;
        for (int p = 0; p < k; ++p) {
            float av = a[(size_t)i * k + p];
            const float *bk = b + (size_t)p * n;
            for (int j = 0; j < n; ++j) row[j] += av * bk[j];
        }
    }
}
