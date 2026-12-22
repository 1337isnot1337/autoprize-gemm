/*
 * 128x128 GEMM, adapted from the packed-B four-row organization of
 * Cinna Davis (1337isnot1337), AutoPrize #385:
 * https://autoprize.org/api/submission?id=385
 * #385 extends rpinho, AutoPrize #155:
 * https://autoprize.org/api/submission?id=155
 *
 * Direct FMAs replace the paired Winograd steps and their squared-operand
 * corrections. Compensated or exact accumulation handles severe cancellation
 * and exponent extremes. The interface is row-major C = A*B with no input from C.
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

static float exact_dot(const float *a, const float *b, int n, int k) {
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
typedef struct {
    uint32_t max_bits;
    uint32_t min_nonzero_bits;
} magnitude_range;

#if defined(__GNUC__) && !defined(__clang__)
#define STRICT_FP __attribute__((optimize("no-fast-math")))
#else
#define STRICT_FP
#endif

static inline STRICT_FP void add_product(__m256d product, __m256d *sum,
                                         __m256d *correction) {
#if defined(__clang__)
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
#endif
    const __m256d abs_mask = _mm256_castsi256_pd(
        _mm256_set1_epi64x(INT64_C(0x7fffffffffffffff)));
    const __m256d total = _mm256_add_pd(*sum, product);
    const __m256d sum_is_larger = _mm256_cmp_pd(_mm256_and_pd(abs_mask, *sum),
        _mm256_and_pd(abs_mask, product), _CMP_GE_OQ);
    const __m256d larger = _mm256_blendv_pd(product, *sum, sum_is_larger);
    const __m256d smaller = _mm256_blendv_pd(*sum, product, sum_is_larger);
    *correction = _mm256_add_pd(*correction,
                    _mm256_add_pd(_mm256_sub_pd(larger, total), smaller));
    *sum = total;
}

static __attribute__((noinline, cold)) STRICT_FP void compensated_row(
    const float *restrict a, const float *restrict b, float *restrict c) {
#if defined(__clang__)
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
#endif
    for (int j = 0; j < 128; j += 8) {
        __m256d sum_lo = _mm256_setzero_pd(), sum_hi = sum_lo;
        __m256d correction_lo = sum_lo, correction_hi = sum_lo;
        for (int k = 0; k < 128; ++k) {
            const float *bk = b + k * 128 + j;
            const __m256d av = _mm256_set1_pd((double)a[k]);
            const __m256d lo = _mm256_cvtps_pd(_mm_loadu_ps(bk));
            const __m256d hi = _mm256_cvtps_pd(_mm_loadu_ps(bk + 4));
            add_product(_mm256_mul_pd(av, lo), &sum_lo, &correction_lo);
            add_product(_mm256_mul_pd(av, hi), &sum_hi, &correction_hi);
        }
        _mm_storeu_ps(c + j, _mm256_cvtpd_ps(_mm256_add_pd(sum_lo, correction_lo)));
        _mm_storeu_ps(c + j + 4, _mm256_cvtpd_ps(_mm256_add_pd(sum_hi, correction_hi)));
    }
}

#undef STRICT_FP

static inline uint32_t horizontal_max(__m256i v) {
    __m128i x = _mm_max_epu32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    x = _mm_max_epu32(x, _mm_shuffle_epi32(x, _MM_SHUFFLE(1, 0, 3, 2)));
    x = _mm_max_epu32(x, _mm_shuffle_epi32(x, _MM_SHUFFLE(2, 3, 0, 1)));
    return (uint32_t)_mm_cvtsi128_si32(x);
}

static inline magnitude_range abs_range(const float *data, int count) {
    const __m256i signless = _mm256_set1_epi32(0x7fffffff);
    const __m256i one = _mm256_set1_epi32(1);
    __m256i max_bits = _mm256_setzero_si256();
    __m256i min_below = _mm256_set1_epi32(-1);
    for (int j = 0; j < count; j += 8) {
        const __m256i bits = _mm256_and_si256(
            _mm256_castps_si256(_mm256_loadu_ps(data + j)), signless);
        max_bits = _mm256_max_epu32(max_bits, bits);
        /* Unsigned zero minus one sorts after every nonzero magnitude. */
        min_below = _mm256_min_epu32(min_below, _mm256_sub_epi32(bits, one));
    }
    const uint32_t nonzero_min = 1u + ~horizontal_max(
        _mm256_xor_si256(min_below, _mm256_set1_epi32(-1)));
    return (magnitude_range){horizontal_max(max_bits), nonzero_min};
}

static inline uint32_t abs_row_max_bits(const float *data) {
    const __m256i signless = _mm256_set1_epi32(0x7fffffff);
    __m256i max_bits = _mm256_setzero_si256();
    for (int j = 0; j < 128; j += 8) {
        const __m256i bits = _mm256_and_si256(
            _mm256_castps_si256(_mm256_loadu_ps(data + j)), signless);
        max_bits = _mm256_max_epu32(max_bits, bits);
    }
    return horizontal_max(max_bits);
}

static inline int needs_wide_range(magnitude_range range) {
    return (range.min_nonzero_bits != 0 && range.min_nonzero_bits < 0x00800000u)
        || range.max_bits >= 0x7f800000u;
}

static __attribute__((noinline)) void tile_4x16(
    const float *restrict a, const float *restrict b, float *restrict c) {
    __m256 c00 = _mm256_setzero_ps();
    __m256 c01 = _mm256_setzero_ps();
    __m256 c10 = _mm256_setzero_ps();
    __m256 c11 = _mm256_setzero_ps();
    __m256 c20 = _mm256_setzero_ps();
    __m256 c21 = _mm256_setzero_ps();
    __m256 c30 = _mm256_setzero_ps();
    __m256 c31 = _mm256_setzero_ps();
    #pragma GCC unroll 4
    for (int k = 0; k < 128; ++k) {
        __m256 b0 = _mm256_load_ps(b + k * 16 + 0);
        __m256 b1 = _mm256_load_ps(b + k * 16 + 8);
        __m256 a0 = _mm256_broadcast_ss(a + 0 + k);
        c00 = _mm256_fmadd_ps(a0, b0, c00);
        c01 = _mm256_fmadd_ps(a0, b1, c01);
        __m256 a1 = _mm256_broadcast_ss(a + 128 + k);
        c10 = _mm256_fmadd_ps(a1, b0, c10);
        c11 = _mm256_fmadd_ps(a1, b1, c11);
        __m256 a2 = _mm256_broadcast_ss(a + 256 + k);
        c20 = _mm256_fmadd_ps(a2, b0, c20);
        c21 = _mm256_fmadd_ps(a2, b1, c21);
        __m256 a3 = _mm256_broadcast_ss(a + 384 + k);
        c30 = _mm256_fmadd_ps(a3, b0, c30);
        c31 = _mm256_fmadd_ps(a3, b1, c31);
    }
    _mm256_storeu_ps(c + 0, c00);
    _mm256_storeu_ps(c + 8, c01);
    _mm256_storeu_ps(c + 128, c10);
    _mm256_storeu_ps(c + 136, c11);
    _mm256_storeu_ps(c + 256, c20);
    _mm256_storeu_ps(c + 264, c21);
    _mm256_storeu_ps(c + 384, c30);
    _mm256_storeu_ps(c + 392, c31);
}

static __attribute__((noinline)) void tile_4x24(
    const float *restrict a, const float *restrict b, float *restrict c) {
    __m256 c00 = _mm256_setzero_ps();
    __m256 c01 = _mm256_setzero_ps();
    __m256 c02 = _mm256_setzero_ps();
    __m256 c10 = _mm256_setzero_ps();
    __m256 c11 = _mm256_setzero_ps();
    __m256 c12 = _mm256_setzero_ps();
    __m256 c20 = _mm256_setzero_ps();
    __m256 c21 = _mm256_setzero_ps();
    __m256 c22 = _mm256_setzero_ps();
    __m256 c30 = _mm256_setzero_ps();
    __m256 c31 = _mm256_setzero_ps();
    __m256 c32 = _mm256_setzero_ps();
    #pragma GCC unroll 4
    for (int k = 0; k < 128; ++k) {
        __m256 b0 = _mm256_load_ps(b + k * 24 + 0);
        __m256 b1 = _mm256_load_ps(b + k * 24 + 8);
        __m256 b2 = _mm256_load_ps(b + k * 24 + 16);
        __m256 a0 = _mm256_broadcast_ss(a + 0 + k);
        c00 = _mm256_fmadd_ps(a0, b0, c00);
        c01 = _mm256_fmadd_ps(a0, b1, c01);
        c02 = _mm256_fmadd_ps(a0, b2, c02);
        __m256 a1 = _mm256_broadcast_ss(a + 128 + k);
        c10 = _mm256_fmadd_ps(a1, b0, c10);
        c11 = _mm256_fmadd_ps(a1, b1, c11);
        c12 = _mm256_fmadd_ps(a1, b2, c12);
        __m256 a2 = _mm256_broadcast_ss(a + 256 + k);
        c20 = _mm256_fmadd_ps(a2, b0, c20);
        c21 = _mm256_fmadd_ps(a2, b1, c21);
        c22 = _mm256_fmadd_ps(a2, b2, c22);
        __m256 a3 = _mm256_broadcast_ss(a + 384 + k);
        c30 = _mm256_fmadd_ps(a3, b0, c30);
        c31 = _mm256_fmadd_ps(a3, b1, c31);
        c32 = _mm256_fmadd_ps(a3, b2, c32);
    }
    _mm256_storeu_ps(c + 0, c00);
    _mm256_storeu_ps(c + 8, c01);
    _mm256_storeu_ps(c + 16, c02);
    _mm256_storeu_ps(c + 128, c10);
    _mm256_storeu_ps(c + 136, c11);
    _mm256_storeu_ps(c + 144, c12);
    _mm256_storeu_ps(c + 256, c20);
    _mm256_storeu_ps(c + 264, c21);
    _mm256_storeu_ps(c + 272, c22);
    _mm256_storeu_ps(c + 384, c30);
    _mm256_storeu_ps(c + 392, c31);
    _mm256_storeu_ps(c + 400, c32);
}

static void direct_128(const float *restrict a, const float *restrict b, float *restrict c) {
    _Alignas(64) float packed[128 * 24];
    for (int j = 0; j < 96; j += 24) {
        for (int k = 0; k < 128; ++k) {
            _mm256_store_ps(packed + k * 24,
                            _mm256_loadu_ps(b + k * 128 + j));
            _mm256_store_ps(packed + k * 24 + 8,
                            _mm256_loadu_ps(b + k * 128 + j + 8));
            _mm256_store_ps(packed + k * 24 + 16,
                            _mm256_loadu_ps(b + k * 128 + j + 16));
        }
        for (int i = 0; i < 128; i += 4) {
            tile_4x24(a + i * 128, packed, c + i * 128 + j);
        }
    }
    for (int j = 96; j < 128; j += 16) {
        for (int k = 0; k < 128; ++k) {
            _mm256_store_ps(packed + k * 16,
                            _mm256_loadu_ps(b + k * 128 + j));
            _mm256_store_ps(packed + k * 16 + 8,
                            _mm256_loadu_ps(b + k * 128 + j + 8));
        }
        for (int i = 0; i < 128; i += 4) {
            tile_4x16(a + i * 128, packed, c + i * 128 + j);
        }
    }
}

static int disjoint_row(const float *a, const uint32_t *b_active) {
    const __m256i signless = _mm256_set1_epi32(0x7fffffff);
    __m256i overlap = _mm256_setzero_si256();
    for (int k = 0; k < 128; k += 8) {
        const __m256i a_bits = _mm256_castps_si256(_mm256_loadu_ps(a + k));
        const __m256i active = _mm256_loadu_si256((const __m256i *)(b_active + k));
        overlap = _mm256_or_si256(overlap, _mm256_and_si256(a_bits, active));
    }
    return _mm256_testz_si256(overlap, signless);
}

static void gemm_128(const float *restrict a, const float *restrict b, float *restrict c) {
    const magnitude_range ar = abs_range(a, 128 * 128);
    const magnitude_range br = abs_range(b, 128 * 128);
    if (needs_wide_range(ar) || needs_wide_range(br)) {
        exact_rows(a, b, c, 128, 128, 128);
        return;
    }
    const double b_max = bits_float(br.max_bits);
    const double largest_product = (double)bits_float(ar.max_bits) * b_max;
    if (largest_product >= 0x1p120 || (largest_product != 0.0 && largest_product < 0x1p-120)) {
        exact_rows(a, b, c, 128, 128, 128);
        return;
    }

    direct_128(a, b, c);

    /* The absolute sum bound is below 2^(Ea_max + Eb_max + 9).
     * All products are multiples of 2^(Ea_min + Eb_min - 46).
     * Up to 128 FastTwoSum residues fit exactly in one double when
     * the sum of the two exponent spans is at most 40.
     * The lower product bound keeps the product lattice above binary32's
     * subnormal range, even if flush-to-zero mode is active.
     */
    const unsigned span = (ar.max_bits >> 23) - (ar.min_nonzero_bits >> 23)
                        + (br.max_bits >> 23) - (br.min_nonzero_bits >> 23);
    const int use_compensation = span <= 40
        && largest_product >= 0x1p-38 && largest_product < 0x1p40;
    uint32_t b_active[128];
    int have_support = 0;

    /* Recompute when the observed row norm is below a single-term bound. */
    for (int i = 0; i < 128; ++i) {
        const float *ai = a + i * 128;
        float *ci = c + i * 128;
        const uint32_t c_max = abs_row_max_bits(ci);
        if ((double)bits_float(c_max) >= (double)bits_float(abs_row_max_bits(ai)) * b_max) {
            continue;
        }
        if (c_max == 0) {
            if (!have_support) {
                for (int k = 0; k < 128; ++k) {
                    b_active[k] = abs_row_max_bits(b + k * 128) != 0 ? UINT32_MAX : 0;
                }
                have_support = 1;
            }
            /* The direct pass already computed these products. A zero row
             * with no overlapping support also has no hidden cancellation.
             */
            if (disjoint_row(ai, b_active)) {
                continue;
            }
        }
        if (use_compensation) {
            compensated_row(ai, b, ci);
        } else {
            exact_rows(ai, b, ci, 1, 128, 128);
        }
    }
}
#endif

void challenge_gemm(const float *restrict A, const float *restrict B, float *restrict C,
                    int M, int N, int K) {
    if (M <= 0 || N <= 0) {
        return;
    }
    if (K <= 0) {
        memset(C, 0, (size_t)M * N * sizeof *C);
        return;
    }
#if defined(__AVX2__) && defined(__FMA__)
    if (M == 128 && N == 128 && K == 128) {
        gemm_128(A, B, C);
        return;
    }
#endif
    exact_rows(A, B, C, M, N, K);
}
