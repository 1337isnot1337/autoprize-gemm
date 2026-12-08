/*
 * AutoPrize 128x128 mixed-product GEMM, derived from runner2 #751.
 * Credits: kosters #719 and rpinho #407 for alternate packed SSP schedules,
 * guillochon #693 for next-panel prefetch, and Cinna Davis (1337isnot1337),
 * 128-equil, for the exact binary32 repair.
 * https://autoprize.org/api/submission?id=751
 * https://autoprize.org/api/submission?id=719
 * https://autoprize.org/api/submission?id=407
 * https://autoprize.org/api/submission?id=693
 *
 * C is row major and overwritten. All packed state belongs to this call.
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

/* Each finite float is a signed integer significand times a power of two.
 * Products share the unit 2^-298. Nineteen radix-2^32 bins hold the exact
 * signed sum even at the largest int depth.
 */
enum { BIN_COUNT = 19 };

static inline uint32_t float_bits(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof bits);
    return bits;
}

static inline float bits_float(uint32_t bits) {
    float result;
    memcpy(&result, &bits, sizeof result);
    return result;
}

static __attribute__((noinline, cold)) float nonfinite_dot(
    const float *a, const float *b, int n, int k) {
    double sum = 0.0;
    for (int depth = 0; depth < k; ++depth) {
        sum += (double)a[depth] * b[(size_t)depth * n];
    }
    return (float)sum;
}

/* Round the exact magnitude once, to binary32 nearest-even. */
static float round_bins(const int64_t bins[BIN_COUNT]) {
    uint32_t digits[BIN_COUNT];
    int64_t carry = 0;
    for (int i = 0; i < BIN_COUNT; ++i) {
        const int64_t total = bins[i] + carry;
        digits[i] = (uint32_t)total;
        carry = (total - digits[i]) / INT64_C(4294967296);
    }
    const uint32_t sign = carry < 0 ? UINT32_C(0x80000000) : 0;
    if (sign != 0) {
        uint64_t add = 1;
        for (int i = 0; i < BIN_COUNT; ++i) {
            add += (uint32_t)~digits[i];
            digits[i] = (uint32_t)add;
            add >>= 32;
        }
    }
    int high = BIN_COUNT - 1;
    while (high >= 0 && digits[high] == 0) {
        --high;
    }
    if (high < 0) {
        return 0.0f;
    }
    const int top = 32 * high + 31 - __builtin_clz(digits[high]);
    if (top > 425) {
        return bits_float(sign | UINT32_C(0x7f800000));
    }
    /* Bit 149 is the least subnormal, bit 172 the least normal. */
    const int discard = top >= 172 ? top - 23 : 149;
    const int word = discard / 32, shift = discard % 32;
    const uint64_t leading = ((uint64_t)digits[word + 1] << 32) | digits[word];
    uint32_t significand = (uint32_t)(leading >> shift);

    const int halfway_word = (discard - 1) / 32;
    const uint32_t halfway_bit = UINT32_C(1) << ((discard - 1) % 32);
    if (digits[halfway_word] & halfway_bit) {
        uint32_t sticky = digits[halfway_word] & (halfway_bit - 1);
        for (int i = 0; i < halfway_word; ++i) {
            sticky |= digits[i];
        }
        significand += (sticky != 0 || (significand & 1u));
    }
    const uint32_t exponent_base = top >= 172 ? (uint32_t)(top - 172) << 23 : 0;
    return bits_float(sign | (exponent_base + significand));
}

static __attribute__((noinline)) float exact_dot(const float *a, const float *b, int n, int k) {
    int64_t bins[BIN_COUNT] = {0};
    for (int depth = 0; depth < k; ++depth) {
        const uint32_t ab = float_bits(a[depth]), bb = float_bits(b[(size_t)depth * n]);
        const unsigned ae = (ab >> 23) & 255u, be = (bb >> 23) & 255u;
        if (ae == 255 || be == 255) {
            return nonfinite_dot(a, b, n, k);
        }
        const uint32_t af = (ab & 0x007fffffu) | (ae != 0 ? 0x00800000u : 0);
        const uint32_t bf = (bb & 0x007fffffu) | (be != 0 ? 0x00800000u : 0);
        const uint64_t product = (uint64_t)af * bf;
        if (product == 0) {
            continue;
        }
        const unsigned offset = (ae == 0 ? 0 : ae - 1) + (be == 0 ? 0 : be - 1);
        const unsigned index = offset / 32, shift = offset % 32;
        const uint64_t lo = (uint64_t)(uint32_t)product << shift;
        const uint64_t hi = (product >> 32) << shift;
        const int64_t sign = ((ab ^ bb) >> 31) ? -1 : 1;
        bins[index] += sign * (uint32_t)lo;
        bins[index + 1] += sign * (int64_t)((lo >> 32) | (uint32_t)hi);
        bins[index + 2] += sign * (int64_t)(hi >> 32);
    }
    return round_bins(bins);
}

static __attribute__((noinline, cold)) void exact_rows(
    const float *restrict a, const float *restrict b, float *restrict c,
    int m, int n, int k) {
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            c[(size_t)i * n + j] = exact_dot(a + (size_t)i * k, b + j, n, k);
        }
    }
}

#if defined(__AVX2__) && defined(__FMA__)
enum { SIDE = 128, WIDTH = 16, ROWS = 4 };
#ifndef SSP_PAIRS
#define SSP_PAIRS 32
#endif
#ifndef SSP_GUARD
#define SSP_GUARD 1
#endif
#ifndef SSP_EPILOGUE
#define SSP_EPILOGUE 1
#endif
#ifndef SSP_UNROLL
#define SSP_UNROLL 4
#endif
#ifndef SSP_PREFETCH
#define SSP_PREFETCH 0
#endif
enum { PAIRS = SSP_PAIRS, PAIRED_DEPTH = 2 * PAIRS,
       MIN_STRONG = PAIRED_DEPTH / 2 + PAIRED_DEPTH / 8 };
_Static_assert(PAIRS == 16 || PAIRS == 32 || PAIRS == 64, "unsupported pairing");
enum { DIRECT_PER_PAIR = SIDE / PAIRS - 2, UNROLL = SSP_UNROLL };

typedef struct {
    _Alignas(64) float b[SIDE][WIDTH];
    float eta[WIDTH];
    float xi[SIDE];
} panel;

static inline __m256i magnitude(__m256 x) {
    return _mm256_and_si256(_mm256_castps_si256(x), _mm256_set1_epi32(0x7fffffff));
}

static inline __m256i strong(__m256i bits) {
    return _mm256_cmpgt_epi32(bits, _mm256_set1_epi32(0x3dffffff));
}

static inline int any(__m256i bits) {
    return !_mm256_testz_si256(bits, bits);
}

/* The lane permutation from VHADD does not matter for the final sum. */
static inline int row_correction(const float *a, float *xi) {
    __m256 products0 = _mm256_setzero_ps(), products1 = products0;
    __m256i max_bits = _mm256_setzero_si256();
    int covered = 0;
    for (int k = 0; k < PAIRED_DEPTH; k += 16) {
        __m256 x = _mm256_loadu_ps(a + k);
        __m256 y = _mm256_loadu_ps(a + k + 8);
        __m256 even = _mm256_shuffle_ps(x, y, 0x88);
        __m256 odd = _mm256_shuffle_ps(x, y, 0xdd);
        if (k & 16)
            products1 = _mm256_fmadd_ps(even, odd, products1);
        else
            products0 = _mm256_fmadd_ps(even, odd, products0);
        if (SSP_GUARD) {
            __m256i xb = magnitude(x), yb = magnitude(y);
            max_bits = _mm256_max_epi32(max_bits, _mm256_max_epi32(xb, yb));
            unsigned sx = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(strong(xb)));
            unsigned sy = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(strong(yb)));
            covered += __builtin_popcount(sx | (sy << 8));
        }
    }
    if (SSP_GUARD) {
        for (int k = PAIRED_DEPTH; k < SIDE; k += 8)
            max_bits = _mm256_max_epi32(max_bits, magnitude(_mm256_loadu_ps(a + k)));
        if (covered < MIN_STRONG ||
            any(_mm256_cmpgt_epi32(max_bits, _mm256_set1_epi32(0x41000000))))
            return 0;
    }
    __m256 all = _mm256_add_ps(products0, products1);
    __m128 sum = _mm_add_ps(_mm256_castps256_ps128(all), _mm256_extractf128_ps(all, 1));
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 0x55));
    *xi = _mm_cvtss_f32(sum);
    return 1;
}

typedef struct {
    __m256 eta[2];
    __m256i max_bits[2];
    __m256i covered[2];
} reductions;

static inline __m256 pack_vector(reductions *r, const float *source, float *dest,
                                 int lane, int paired) {
    __m256 x = _mm256_loadu_ps(source + 8 * lane);
    _mm256_store_ps(dest + 8 * lane, x);
    if (SSP_GUARD) {
        __m256i bits = magnitude(x);
        r->max_bits[lane] = _mm256_max_epi32(r->max_bits[lane], bits);
        if (paired)
            r->covered[lane] = _mm256_sub_epi32(r->covered[lane], strong(bits));
    }
    return x;
}

/* Group g is [ordinary values, the two original operands of pair g]. */
static inline void pack_group(panel *p, reductions *r, const float *b, int g) {
    int dest = (DIRECT_PER_PAIR + 2) * g;
    for (int t = 0; t < DIRECT_PER_PAIR; ++t) {
        const float *source = b + (PAIRED_DEPTH + DIRECT_PER_PAIR * g + t) * SIDE;
        pack_vector(r, source, p->b[dest + t], 0, 0);
        pack_vector(r, source, p->b[dest + t], 1, 0);
    }
    const float *pair = b + 2 * g * SIDE;
    dest += DIRECT_PER_PAIR;
    for (int lane = 0; lane < 2; ++lane) {
        __m256 x = pack_vector(r, pair, p->b[dest], lane, 1);
        __m256 y = pack_vector(r, pair + SIDE, p->b[dest + 1], lane, 1);
        r->eta[lane] = _mm256_fmadd_ps(x, y, r->eta[lane]);
    }
}

/* The first panel shares the packing loop with all A row reductions.
 * Later panels reuse those row corrections and only repack B.
 * Return -1 for an A rejection, 0 for a B rejection, 1 for SSP. */
static inline int pack_panel(panel *p, const float *a, const float *b) {
    reductions r = {0};
    if (a) {
        enum { ROW_BATCH = SIDE / PAIRS };
        for (int g = 0; g < PAIRS; ++g) {
            pack_group(p, &r, b, g);
            for (int i = ROW_BATCH * g; i < ROW_BATCH * (g + 1); ++i)
                if (!row_correction(a + i * SIDE, p->xi + i))
                    return -1;
        }
    } else {
        for (int g = 0; g < PAIRS; ++g)
            pack_group(p, &r, b, g);
    }
    for (int lane = 0; lane < 2; ++lane) {
        if (SSP_GUARD &&
            (any(_mm256_cmpgt_epi32(r.max_bits[lane], _mm256_set1_epi32(0x41000000))) ||
             any(_mm256_cmpgt_epi32(_mm256_set1_epi32(MIN_STRONG), r.covered[lane]))))
            return 0;
        _mm256_store_ps(p->eta + 8 * lane, r.eta[lane]);
    }
    return 1;
}

/* FP64 true products for an unsafe panel. Track the sum of magnitudes
 * alongside each dot and use exact accumulation for heavy cancellation. */
static inline void store_wide(float *out, const float *row, const float *b,
                              __m256d lo, __m256d hi, __m256d ml, __m256d mh) {
    const __m256d sign = _mm256_castsi256_pd(_mm256_set1_epi64x(INT64_MIN));
    const __m256d threshold = _mm256_set1_pd(0x1p-24);
    _mm_storeu_ps(out, _mm256_cvtpd_ps(lo));
    _mm_storeu_ps(out + 4, _mm256_cvtpd_ps(hi));
    unsigned lanes = (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(
        _mm256_andnot_pd(sign, lo), _mm256_mul_pd(ml, threshold), _CMP_LT_OQ));
    lanes |= (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(
        _mm256_andnot_pd(sign, hi), _mm256_mul_pd(mh, threshold), _CMP_LT_OQ)) << 4;
    while (lanes) {
        int lane = __builtin_ctz(lanes);
        out[lane] = exact_dot(row, b + lane, SIDE, SIDE);
        lanes &= lanes - 1;
    }
}

static __attribute__((noinline, cold)) void wide_panel(
    const float *a, const float *b, float *c, int cols) {
    const unsigned saved = _mm_getcsr();
    const unsigned flush = saved & 0x8040u;
    if (flush)
        _mm_setcsr(saved & ~flush);
    const __m256d sign = _mm256_castsi256_pd(_mm256_set1_epi64x(INT64_MIN));
    for (int i = 0; i < SIDE; i += 2) {
        const float *row0 = a + i * SIDE, *row1 = row0 + SIDE;
        for (int j = 0; j < cols; j += 8) {
            __m256d s00 = _mm256_setzero_pd(), s01 = s00, s10 = s00, s11 = s00;
            __m256d m00 = s00, m01 = s00, m10 = s00, m11 = s00;
            for (int k = 0; k < SIDE; ++k) {
                const float *source = b + k * SIDE + j;
                const __m256d b0 = _mm256_cvtps_pd(_mm_loadu_ps(source));
                const __m256d b1 = _mm256_cvtps_pd(_mm_loadu_ps(source + 4));
                const __m256d x0 = _mm256_set1_pd((double)row0[k]);
                const __m256d x1 = _mm256_set1_pd((double)row1[k]);
                const __m256d p00 = _mm256_mul_pd(x0, b0), p01 = _mm256_mul_pd(x0, b1);
                const __m256d p10 = _mm256_mul_pd(x1, b0), p11 = _mm256_mul_pd(x1, b1);
                s00 = _mm256_add_pd(s00, p00);
                s01 = _mm256_add_pd(s01, p01);
                s10 = _mm256_add_pd(s10, p10);
                s11 = _mm256_add_pd(s11, p11);
                m00 = _mm256_add_pd(m00, _mm256_andnot_pd(sign, p00));
                m01 = _mm256_add_pd(m01, _mm256_andnot_pd(sign, p01));
                m10 = _mm256_add_pd(m10, _mm256_andnot_pd(sign, p10));
                m11 = _mm256_add_pd(m11, _mm256_andnot_pd(sign, p11));
            }
            float *out = c + i * SIDE + j;
            store_wide(out, row0, b + j, s00, s01, m00, m01);
            store_wide(out + SIDE, row1, b + j, s10, s11, m10, m11);
        }
    }
    if (flush)
        _mm_setcsr(saved | (_mm_getcsr() & 0x3fu));
}

static __attribute__((noinline, cold)) void repair_row(float *c, const float *a,
                                                       const float *b) {
    for (int j = 0; j < WIDTH; ++j)
        c[j] = exact_dot(a, b + j, SIDE, SIDE);
}

static inline void store_row(float *c, const float *a, const float *b,
                             __m256 lo, __m256 hi, __m256 e0, __m256 e1,
                             float xi) {
    __m256 row = _mm256_set1_ps(xi);
    lo = _mm256_sub_ps(lo, _mm256_add_ps(e0, row));
    hi = _mm256_sub_ps(hi, _mm256_add_ps(e1, row));
    if (SSP_GUARD && SSP_EPILOGUE) {
        __m256i bits = _mm256_max_epi32(magnitude(lo), magnitude(hi));
        if (__builtin_expect(!any(_mm256_cmpgt_epi32(bits, _mm256_set1_epi32(0x3d000000))), 0)) {
            repair_row(c, a, b);
            return;
        }
    }
    _mm256_storeu_ps(c, lo);
    _mm256_storeu_ps(c + 8, hi);
}

static __attribute__((noinline, hot)) void run_panel(const panel *p,
                                                     const float *a, const float *b, float *c,
                                                     const float *next_b) {
    __m256 e0 = _mm256_load_ps(p->eta), e1 = _mm256_load_ps(p->eta + 8);
    for (int i = 0; i < SIDE; i += ROWS) {
        if (SSP_PREFETCH && next_b)
            for (int r = 0; r < ROWS; ++r)
                _mm_prefetch((const char *)(next_b + (i + r) * SIDE), _MM_HINT_T0);
        const float *ab = a + i * SIDE;
        __m256 lo[ROWS] = {0}, hi[ROWS] = {0};
#define DO_STEP(row) do { \
        __m256 x = _mm256_broadcast_ss(ad + (row) * SIDE); \
        lo[row] = _mm256_fmadd_ps(x, b0, lo[row]); \
        hi[row] = _mm256_fmadd_ps(x, b1, hi[row]); \
    } while (0)
#define DO_PAIR(row) do { \
        __m256 x = _mm256_broadcast_ss(at + (row) * SIDE); \
        __m256 y = _mm256_broadcast_ss(at + (row) * SIDE + 1); \
        lo[row] = _mm256_fmadd_ps(_mm256_add_ps(x, v0), _mm256_add_ps(y, u0), lo[row]); \
        hi[row] = _mm256_fmadd_ps(_mm256_add_ps(x, v1), _mm256_add_ps(y, u1), hi[row]); \
    } while (0)
#pragma GCC unroll UNROLL
        for (int g = 0; g < PAIRS; ++g) {
            int start = (DIRECT_PER_PAIR + 2) * g;
            for (int t = 0; t < DIRECT_PER_PAIR; ++t) {
                const float *ad = ab + PAIRED_DEPTH + DIRECT_PER_PAIR * g + t;
                __m256 b0 = _mm256_load_ps(p->b[start + t]);
                __m256 b1 = _mm256_load_ps(p->b[start + t] + 8);
                DO_STEP(0); DO_STEP(1); DO_STEP(2); DO_STEP(3);
            }
            const float *at = ab + 2 * g;
            const float *u = p->b[start + DIRECT_PER_PAIR];
            const float *v = p->b[start + DIRECT_PER_PAIR + 1];
            __m256 u0 = _mm256_load_ps(u), u1 = _mm256_load_ps(u + 8);
            __m256 v0 = _mm256_load_ps(v), v1 = _mm256_load_ps(v + 8);
            DO_PAIR(0); DO_PAIR(1); DO_PAIR(2); DO_PAIR(3);
        }
#undef DO_STEP
#undef DO_PAIR
#pragma GCC unroll 4
        for (int r = 0; r < ROWS; ++r)
            store_row(c + (i + r) * SIDE, ab + r * SIDE, b,
                      lo[r], hi[r], e0, e1, p->xi[i + r]);
    }
}
#endif

void challenge_gemm(const float *restrict a, const float *restrict b, float *restrict c,
                    int m, int n, int k) {
    if (m <= 0 || n <= 0)
        return;
    if (k <= 0) {
        for (int i = 0; i < m; ++i)
            memset(c + (size_t)i * n, 0, (size_t)n * sizeof(*c));
        return;
    }
#if defined(__AVX2__) && defined(__FMA__)
    if (m == SIDE && n == SIDE && k == SIDE) {
        panel p;
        int ready = pack_panel(&p, a, b);
        if (ready < 0) {
            wide_panel(a, b, c, SIDE);
            return;
        }
        for (int j = 0; j < SIDE; j += WIDTH) {
            if (j)
                ready = pack_panel(&p, NULL, b + j);
            if (ready)
                run_panel(&p, a, b + j, c + j, j + WIDTH < SIDE ? b + j + WIDTH : NULL);
            else
                wide_panel(a, b + j, c + j, WIDTH);
        }
        return;
    }
#endif
    exact_rows(a, b, c, m, n, k);
}
