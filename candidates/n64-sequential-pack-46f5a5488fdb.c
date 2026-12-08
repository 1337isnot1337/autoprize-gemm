/*
 * 64x64 mixed Winograd-pair GEMM, derived from mustafa najm's #143
 * (https://autoprize.org/api/submission?id=143). The magnitude gate comes
 * from fleet/64-core (Davis / kosters, #332 and #251). #365's overlap of
 * B loads with ordinary FMAs informed the schedule. This version packs
 * the paired depths of four A rows into a depth-interleaved layout
 * and overlaps both operands' loads.
 */
#include <stddef.h>
#include <stdint.h>

static __attribute__((noinline, cold)) void ordinary_gemm(
    const float *restrict a, const float *restrict b, float *restrict c,
    int m, int n, int k)
{
    if (m <= 0 || n <= 0)
        return;
    if (k <= 0) {
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j)
                c[(size_t)i * n + j] = 0.0f;
        return;
    }

    /* Small column tiles retain a contiguous B access and avoid any
       intermediate FP32 overflow/underflow in the fallback. */
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n;) {
            int width = n - j < 16 ? n - j : 16;
            double sums[16] = {0};
            for (int p = 0; p < k; ++p) {
                double x = a[(size_t)i * k + p];
                const float *row = b + (size_t)p * n + j;
                for (int q = 0; q < width; ++q)
                    sums[q] += x * (double)row[q];
            }
            for (int q = 0; q < width; ++q)
                c[(size_t)i * n + j + q] = (float)sums[q];
            j += width;
        }
    }
}

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>

static inline __m256i update_abs(__m256i old, __m256 x)
{
    return _mm256_max_epu32(old, _mm256_and_si256(
        _mm256_castps_si256(x), _mm256_set1_epi32(0x7fffffff)));
}

static inline unsigned exponent(__m256i bits)
{
    __m128i v = _mm_max_epu32(_mm256_castsi256_si128(bits),
                               _mm256_extracti128_si256(bits, 1));
    v = _mm_max_epu32(v, _mm_srli_si128(v, 8));
    v = _mm_max_epu32(v, _mm_srli_si128(v, 4));
    return (unsigned)_mm_cvtsi128_si32(v) >> 23;
}

static inline __m128 load_two(const float *p)
{
    return _mm_castsi128_ps(_mm_loadl_epi64((const __m128i_u *)p));
}

static inline __m256i ordinary_peak(__m256i peak, const float *row)
{
    peak = update_abs(peak, _mm256_loadu_ps(row + 42));
    peak = update_abs(peak, _mm256_loadu_ps(row + 50));
    return update_abs(peak, _mm256_loadu_ps(row + 56));
}

/* Each 128-byte group contains four pairs over eight depths. The first
   64 bytes contain rows 0 and 1, then the same layout holds rows 2 and 3.
   Within each 64-byte slab, pair starts are at byte offsets 0, 32, 16, 48.
   The final 32-byte slab is a single pair across all four rows. */
static __attribute__((noinline)) unsigned prepare_a(
    const float *restrict a, float packed[restrict 64 * 42], float xi[restrict 64])
{
    __m256i pair_max = _mm256_setzero_si256(), std_max = pair_max;
    for (int i = 0; i < 64; i += 4) {
        const float *r0 = a + i * 64, *r1 = r0 + 64, *r2 = r1 + 64, *r3 = r2 + 64;
        float *dst = packed + i * 42;
        __m256 sum01 = _mm256_setzero_ps(), sum23 = sum01;
        for (int g = 0; g < 5; ++g, dst += 32) {
            __m256 x0 = _mm256_loadu_ps(r0 + 8*g), x1 = _mm256_loadu_ps(r1 + 8*g);
            __m256 x2 = _mm256_loadu_ps(r2 + 8*g), x3 = _mm256_loadu_ps(r3 + 8*g);
            pair_max = update_abs(update_abs(pair_max, x0), x1);
            pair_max = update_abs(update_abs(pair_max, x2), x3);

            __m256d l01 = _mm256_unpacklo_pd(_mm256_castps_pd(x0), _mm256_castps_pd(x1));
            __m256d h01 = _mm256_unpackhi_pd(_mm256_castps_pd(x0), _mm256_castps_pd(x1));
            __m256d l23 = _mm256_unpacklo_pd(_mm256_castps_pd(x2), _mm256_castps_pd(x3));
            __m256d h23 = _mm256_unpackhi_pd(_mm256_castps_pd(x2), _mm256_castps_pd(x3));
            _mm256_store_ps(dst +  0, _mm256_castpd_ps(l01));
            _mm256_store_ps(dst +  8, _mm256_castpd_ps(h01));
            _mm256_store_ps(dst + 16, _mm256_castpd_ps(l23));
            _mm256_store_ps(dst + 24, _mm256_castpd_ps(h23));
            sum01 = _mm256_fmadd_ps(_mm256_shuffle_ps(x0, x1, 0x88),
                                   _mm256_shuffle_ps(x0, x1, 0xdd), sum01);
            sum23 = _mm256_fmadd_ps(_mm256_shuffle_ps(x2, x3, 0x88),
                                   _mm256_shuffle_ps(x2, x3, 0xdd), sum23);
        }
        __m128 e0 = load_two(r0 + 40), e1 = load_two(r1 + 40);
        __m128 e2 = load_two(r2 + 40), e3 = load_two(r3 + 40);
        __m128 e01 = _mm_movelh_ps(e0, e1), e23 = _mm_movelh_ps(e2, e3);
        __m256 tail = _mm256_set_m128(e23, e01);
        _mm256_store_ps(dst, tail);
        pair_max = update_abs(pair_max, tail);
        __m128 s01 = _mm_add_ps(_mm256_castps256_ps128(sum01), _mm256_extractf128_ps(sum01, 1));
        __m128 s23 = _mm_add_ps(_mm256_castps256_ps128(sum23), _mm256_extractf128_ps(sum23, 1));
        __m128 sum = _mm_add_ps(_mm_shuffle_ps(s01, s23, 0x88), _mm_shuffle_ps(s01, s23, 0xdd));
        _mm_store_ps(xi + i, _mm_fmadd_ps(_mm_shuffle_ps(e01, e23, 0x88),
                                          _mm_shuffle_ps(e01, e23, 0xdd), sum));
        std_max = ordinary_peak(ordinary_peak(std_max, r0), r1);
        std_max = ordinary_peak(ordinary_peak(std_max, r2), r3);
    }
    unsigned p = exponent(pair_max);
    if (p > 177 || exponent(std_max) > 177)
        return 0;
    return p;
}

static inline void pack_s(const float *row, float *dst, __m256i *peak)
{
    __m256 l = _mm256_loadu_ps(row), r = _mm256_loadu_ps(row + 8);
    _mm256_store_ps(dst, l);
    _mm256_store_ps(dst + 8, r);
    *peak = update_abs(update_abs(*peak, l), r);
}

static inline void pack_p(const float *even, float *dst, __m256i *peak,
                          __m256 *el, __m256 *er)
{
    __m256 l0 = _mm256_loadu_ps(even),      l1 = _mm256_loadu_ps(even + 64);
    __m256 r0 = _mm256_loadu_ps(even + 8), r1 = _mm256_loadu_ps(even + 72);
    _mm256_store_ps(dst +  0, l0);
    _mm256_store_ps(dst +  8, l1);
    _mm256_store_ps(dst + 16, r0);
    _mm256_store_ps(dst + 24, r1);
    __m256i left = update_abs(update_abs(*peak, l0), l1);
    __m256i right = update_abs(update_abs(_mm256_setzero_si256(), r0), r1);
    *peak = _mm256_max_epu32(left, right);
    *el = _mm256_fnmadd_ps(l0, l1, *el);
    *er = _mm256_fnmadd_ps(r0, r1, *er);
}

static __attribute__((noinline)) unsigned prepare_b(const float *b, float *dst, float *eta)
{
    __m256 el0 = _mm256_setzero_ps(), er0 = el0, el1 = el0, er1 = el0;
    __m256i pair_max = _mm256_setzero_si256(), pair_max1 = pair_max, std_max = pair_max;
    const float *s = b + 42 * 64;
    for (int g = 0; g < 10; ++g, b += 256, s += 128, dst += 96) {
        pack_s(s,      dst,      &std_max);
        pack_p(b,      dst + 16, &pair_max,  &el0, &er0);
        pack_s(s + 64, dst + 48, &std_max);
        pack_p(b +128, dst + 64, &pair_max1, &el1, &er1);
    }
    pack_s(s,      dst,      &std_max);
    pack_p(b,      dst + 16, &pair_max, &el0, &er0);
    pack_s(s + 64, dst + 48, &std_max);
    _mm256_store_ps(eta,     _mm256_add_ps(el0, el1));
    _mm256_store_ps(eta + 8, _mm256_add_ps(er0, er1));
    unsigned p = exponent(_mm256_max_epu32(pair_max, pair_max1));
    if (p > 177 || exponent(std_max) > 177)
        return 0;
    return p;
}

#define Y(reg) "%%ymm" #reg
#define LA(d, o, reg) "vbroadcastss " #d "+" #o "(%[ap]), " Y(reg) "\n\t"
#define LS(d, o, reg) "vbroadcastss " #d "+" #o "(%[as]), " Y(reg) "\n\t"
#define LB(d, o, reg) "vmovaps " #d "+" #o "(%[bp]), " Y(reg) "\n\t"
#define ADD(a, b, c) "vaddps " Y(a) ", " Y(b) ", " Y(c) "\n\t"
#define SUB(a, b, c) "vsubps " Y(a) ", " Y(b) ", " Y(c) "\n\t"
#define FMA(a, b, c) "vfmadd231ps " Y(a) ", " Y(b) ", " Y(c) "\n\t"
#define OUT(off, reg) "vmovups " Y(reg) ", " #off "(%[cp])\n\t"
#define STD_ROW(ar, x, y) FMA(8, ar, x) FMA(9, ar, y)
#define PAIR_A(d, row, a, b) LA(d, row, a) LA(d, row+4, b)
#define PAIR_SUMS(a, b, u, v) ADD(11, a, u) ADD(10, b, v) ADD(9, a, a) ADD(8, b, b)

#define STD(sa, sb) \
    LB(sb, 0, 8) LB(sb, 32, 9) LS(sa, 0, 12) LS(sa, 256, 13) \
    STD_ROW(12, 0, 1) LS(sa, 512, 14) STD_ROW(13, 2, 3) \
    LS(sa, 768, 15) STD_ROW(14, 4, 5) STD_ROW(15, 6, 7)

/* Retire a standard coefficient after each row and use the freed registers
   for the next pair. Inside the pair, issue the next row's broadcasts
   between the current row's left and right FMAs. Alternate scratch banks. */
#define PAIRED_ROW_NEXT(d, next, a, b, u, v, x, y) \
    PAIR_SUMS(a, b, u, v) FMA(v, u, x) PAIR_A(d, next, u, v) FMA(b, a, y)
#define BOTH(sa, sb, pa, pb, bottom) \
    LB(sb, 0, 8) LB(sb, 32, 9) LS(sa, 0, 12) LS(sa, 256, 13) \
    STD_ROW(12, 0, 1) LS(sa, 512, 14) LB(pb, 0, 10) \
    STD_ROW(13, 2, 3) LB(pb, 32, 11) LS(sa, 768, 15) PAIR_A(pa, 0, 12, 13) \
    STD_ROW(14, 4, 5) ADD(11, 12, 14) FMA(8, 15, 6) LB(pb, 64, 8) \
    FMA(9, 15, 7) ADD(10, 13, 15) LB(pb, 96, 9) \
    ADD(9, 12, 12) ADD(8, 13, 13) FMA(15, 14, 0) PAIR_A(pa, 8, 14, 15) FMA(13, 12, 1) \
    PAIRED_ROW_NEXT(pa, bottom, 14, 15, 12, 13, 2, 3) \
    PAIRED_ROW_NEXT(pa, bottom+8, 12, 13, 14, 15, 4, 5) \
    PAIR_SUMS(14, 15, 12, 13) FMA(13, 12, 6) FMA(15, 14, 7)


static __attribute__((noinline)) void kernel(
    const float *ap, const float *as, const float *panel,
    const float *xi, const float *eta, float *cp)
{
    /* Bias AP into the middle of the four-step loop so all packed A
       displacements fit in one byte. BP starts 128 bytes into the panel. */
    ap += 16;
    const float *bp = panel + 32;
    ptrdiff_t rows = 16, groups;
    __asm__ volatile (
        ".p2align 5\n\t"
        "2:\n\t"
        "vmovaps 0(%[eta]), %%ymm8\n\t"
        "vmovaps 32(%[eta]), %%ymm9\n\t"
        "vbroadcastss  0(%[xi]), %%ymm12\n\t"
        "vbroadcastss  4(%[xi]), %%ymm13\n\t"
        SUB(12, 8, 0) SUB(12, 9, 1)
        "vbroadcastss  8(%[xi]), %%ymm14\n\t"
        SUB(13, 8, 2) SUB(13, 9, 3)
        "vbroadcastss 12(%[xi]), %%ymm15\n\t"
        SUB(14, 8, 4) SUB(14, 9, 5) SUB(15, 8, 6) SUB(15, 9, 7)
        "movq $5, %[groups]\n\t"
        ".p2align 5\n\t"
        "1:\n\t"
        BOTH( 0,-128,-64,-64,64)
        BOTH( 4,  64,-32,128,64)
        BOTH( 8, 256,-48,320,64)
        BOTH(12, 448,-16,512,64)
        "addq $128, %[ap]\n\t"
        "addq $16, %[as]\n\t"
        "addq $768, %[bp]\n\t"
        "decq %[groups]\n\t"
        "jnz 1b\n\t"
        BOTH(0,-128,-64,-64,16)
        STD(4, 64)
        OUT(0, 0) OUT(32, 1) OUT(256, 2) OUT(288, 3)
        OUT(512, 4) OUT(544, 5) OUT(768, 6) OUT(800, 7)
        "addq $32, %[ap]\n\t"
        "addq $944, %[as]\n\t"
        "subq $3840, %[bp]\n\t"
        "addq $16, %[xi]\n\t"
        "addq $1024, %[cp]\n\t"
        "decq %[rows]\n\t"
        "jnz 2b\n\t"
        : [ap] "+&r"(ap), [as] "+&r"(as), [bp] "+&r"(bp), [xi] "+&r"(xi),
          [cp] "+&r"(cp), [rows] "+&r"(rows), [groups] "=&r"(groups)
        : [eta] "r"(eta)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15",
          "cc","memory");
}
#endif

void challenge_gemm(const float *restrict a, const float *restrict b, float *restrict c,
                    int m, int n, int k)
{
#if defined(__AVX2__) && defined(__FMA__)
    if (m == 64 && n == 64 && k == 64) {
        /* (ae + bo) * (ao + be) adds ae*ao and be*bo to the two
           intended products. Seed the tile with their negative sums.
           Scratch is local and the fallback overwrites every output. */
        _Alignas(64) float ap[64*42], bp[64*16], xi[64], eta[16];
        unsigned ae = prepare_a(a, ap, xi);
        if (ae >= 77) {
            for (int j = 0; j < 64; j += 16) {
                unsigned be = prepare_b(b + j, bp, eta);
                /* Unbiased paired exponents in [-50, 50], differing by at
                   most three. Preparation also caps ordinary depths at 50. */
                if (be < 77 || ae > be + 3 || be > ae + 3)
                    goto fallback;
                kernel(ap, a + 42, bp, xi, eta, c + j);
            }
            return;
        }
    }
fallback:
#endif
    ordinary_gemm(a, b, c, m, n, k);
}
