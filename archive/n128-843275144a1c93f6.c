/*
 * FP32 GEMM, N = 128: broadcast-free k-vectorized pair-product kernel.
 *
 * Derived from rpinho's AutoPrize entry #155:
 *   https://autoprize.org/api/submission?id=155
 * Kept from that entry: the Winograd pair-product identity
 *   (a0 + b1) * (a1 + b0) = a0*b0 + a1*b1 + a0*a1 + b0*b1
 * mixed with plain FMA steps on 8 accumulators (4 x 2 operand sharing), the xi (row) / eta (column)
 * correction terms, the register allocation of the pair step and the cold scalar fallback.
 *
 * Changed here (the optimization): the kernel is vectorized along k instead of along j.
 * rpinho's kernel needs one vbroadcastss per A scalar (12 per 3 k-steps); on AMD Zen those are
 * load + FP-pipe micro-ops that compete with the FMAs/adds. Here every operand is a plain 256-bit
 * load: 8 consecutive k of a raw A row and 8 consecutive k of a column of B (B is transposed once,
 * 1x size, instead of re-packing a B panel per 16 columns). Each accumulator holds one C element;
 * the lane sums of four accumulators are reduced together with a shuffle/add tree straight into a
 * contiguous 4-float store. Pattern per block of 2 rows x 4 columns: STSTSTSTSTS (S = 8 k plain FMA, T = 16 k pair product).
 */
#include <stddef.h>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>

#define DN 128
#define DJB 32
static float dot_bt[DN * DN] __attribute__((aligned(64)));   /* dot_bt[j*DN + k] = B[k][j] */
static float dot_nx[4 * DN] __attribute__((aligned(64)));    /* -xi_i, four copies per row */
static float dot_ne[DN] __attribute__((aligned(64)));        /* -eta_j */
static const int dot_toff[] = { 8, 32, 56, 80, 104 };
#define DNT ((int)(sizeof dot_toff / sizeof dot_toff[0]))

static __attribute__((noinline)) void dot_prepare(const float * restrict A, const float * restrict B) {
    /* transpose B, 8 rows x 4 columns at a time */
    for (int k = 0; k < DN; k += 8) {
        const float *b = B + (size_t)k * DN;
        for (int j = 0; j < DN; j += 4) {
            __m256 r0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(b + j)),          _mm_loadu_ps(b + 4 * DN + j), 1);
            __m256 r1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(b + DN + j)),     _mm_loadu_ps(b + 5 * DN + j), 1);
            __m256 r2 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(b + 2 * DN + j)), _mm_loadu_ps(b + 6 * DN + j), 1);
            __m256 r3 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(b + 3 * DN + j)), _mm_loadu_ps(b + 7 * DN + j), 1);
            __m256 t0 = _mm256_unpacklo_ps(r0, r1), t1 = _mm256_unpackhi_ps(r0, r1);
            __m256 t2 = _mm256_unpacklo_ps(r2, r3), t3 = _mm256_unpackhi_ps(r2, r3);
            float *d = dot_bt + (size_t)j * DN + k;
            _mm256_store_ps(d,          _mm256_shuffle_ps(t0, t2, 0x44));
            _mm256_store_ps(d + DN,     _mm256_shuffle_ps(t0, t2, 0xEE));
            _mm256_store_ps(d + 2 * DN, _mm256_shuffle_ps(t1, t3, 0x44));
            _mm256_store_ps(d + 3 * DN, _mm256_shuffle_ps(t1, t3, 0xEE));
        }
    }
    /* eta_j = sum over pair steps of B[o+l][j] * B[o+8+l][j] */
    for (int j = 0; j < DN; j += 8) {
        __m256 e0 = _mm256_setzero_ps(), e1 = _mm256_setzero_ps();
        for (int t = 0; t < DNT; ++t) {
            const float *b = B + (size_t)dot_toff[t] * DN + j;
            for (int l = 0; l < 8; l += 2) {
                e0 = _mm256_fmadd_ps(_mm256_loadu_ps(b + l * DN),       _mm256_loadu_ps(b + (l + 8) * DN), e0);
                e1 = _mm256_fmadd_ps(_mm256_loadu_ps(b + (l + 1) * DN), _mm256_loadu_ps(b + (l + 9) * DN), e1);
            }
        }
        _mm256_store_ps(dot_ne + j, _mm256_sub_ps(_mm256_setzero_ps(), _mm256_add_ps(e0, e1)));
    }
    /* xi_i = sum over pair steps of A[i][o+l] * A[i][o+8+l], four rows per reduction */
    for (int i = 0; i < DN; i += 4) {
        const float *a = A + (size_t)i * DN;
        __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
        for (int t = 0; t < DNT; ++t) {
            int o = dot_toff[t];
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + o),          _mm256_loadu_ps(a + o + 8),          s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + DN + o),     _mm256_loadu_ps(a + DN + o + 8),     s1);
            s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 2 * DN + o), _mm256_loadu_ps(a + 2 * DN + o + 8), s2);
            s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 3 * DN + o), _mm256_loadu_ps(a + 3 * DN + o + 8), s3);
        }
        __m256 h = _mm256_hadd_ps(_mm256_hadd_ps(s0, s1), _mm256_hadd_ps(s2, s3));   /* [x0 x1 x2 x3 | ...] */
        __m128 x = _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
        x = _mm_sub_ps(_mm_setzero_ps(), x);
        __m256 y = _mm256_insertf128_ps(_mm256_castps128_ps256(x), x, 1);
        _mm256_store_ps(dot_nx + 4 * i,     _mm256_permutevar8x32_ps(y, _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1)));
        _mm256_store_ps(dot_nx + 4 * i + 8, _mm256_permutevar8x32_ps(y, _mm256_setr_epi32(2, 2, 2, 2, 3, 3, 3, 3)));
    }
}

static __attribute__((noinline)) void dot_gemm(const float * restrict A, const float * restrict B, float * restrict C) {
    dot_prepare(A, B);
    #pragma GCC unroll 1
    for (int jb = 0; jb < DN; jb += DJB) {
        #pragma GCC unroll 1
        for (int i = 0; i < DN; i += 2) {
            const float *a = A + (size_t)i * DN;
            const float *bt = dot_bt + (size_t)jb * DN;
            const float *ne = dot_ne + jb;
            const float *nx = dot_nx + 4 * i;
            float *c = C + (size_t)i * DN + jb;
            long cnt = DJB / 4;
            __asm__ __volatile__ (
                ".p2align 5\n\t"
                "1:\n\t"
                "vmovups 0(%[a]), %%ymm8\n\t"
                "vmovups 512(%[a]), %%ymm9\n\t"
                "vmovaps 0(%[bt]), %%ymm12\n\t"
                "vmulps %%ymm12, %%ymm8, %%ymm0\n\t"
                "vmulps %%ymm12, %%ymm9, %%ymm4\n\t"
                "vmovaps 512(%[bt]), %%ymm13\n\t"
                "vmulps %%ymm13, %%ymm8, %%ymm1\n\t"
                "vmulps %%ymm13, %%ymm9, %%ymm5\n\t"
                "vmovaps 1024(%[bt]), %%ymm14\n\t"
                "vmulps %%ymm14, %%ymm8, %%ymm2\n\t"
                "vmulps %%ymm14, %%ymm9, %%ymm6\n\t"
                "vmovaps 1536(%[bt]), %%ymm15\n\t"
                "vmulps %%ymm15, %%ymm8, %%ymm3\n\t"
                "vmulps %%ymm15, %%ymm9, %%ymm7\n\t"
                "vmovups 32(%[a]), %%ymm8\n\t"
                "vmovups 544(%[a]), %%ymm9\n\t"
                "vmovups 64(%[a]), %%ymm10\n\t"
                "vmovups 576(%[a]), %%ymm11\n\t"
                "vmovaps 32(%[bt]), %%ymm12\n\t"
                "vmovaps 64(%[bt]), %%ymm13\n\t"
                "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
                "vaddps %%ymm12, %%ymm10, %%ymm15\n\t"
                "vaddps %%ymm13, %%ymm9, %%ymm13\n\t"
                "vaddps %%ymm12, %%ymm11, %%ymm12\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm4\n\t"
                "vmovaps 544(%[bt]), %%ymm12\n\t"
                "vmovaps 576(%[bt]), %%ymm13\n\t"
                "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
                "vaddps %%ymm12, %%ymm10, %%ymm15\n\t"
                "vaddps %%ymm13, %%ymm9, %%ymm13\n\t"
                "vaddps %%ymm12, %%ymm11, %%ymm12\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm1\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm5\n\t"
                "vmovaps 1056(%[bt]), %%ymm12\n\t"
                "vmovaps 1088(%[bt]), %%ymm13\n\t"
                "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
                "vaddps %%ymm12, %%ymm10, %%ymm15\n\t"
                "vaddps %%ymm13, %%ymm9, %%ymm13\n\t"
                "vaddps %%ymm12, %%ymm11, %%ymm12\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm6\n\t"
                "vmovaps 1568(%[bt]), %%ymm12\n\t"
                "vmovaps 1600(%[bt]), %%ymm13\n\t"
                "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
                "vaddps %%ymm12, %%ymm10, %%ymm15\n\t"
                "vaddps %%ymm13, %%ymm9, %%ymm13\n\t"
                "vaddps %%ymm12, %%ymm11, %%ymm12\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm3\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm7\n\t"
                "vmovups 96(%[a]), %%ymm8\n\t"
                "vmovups 608(%[a]), %%ymm9\n\t"
                "vmovaps 96(%[bt]), %%ymm12\n\t"
                "vfmadd231ps %%ymm12, %%ymm8, %%ymm0\n\t"
                "vfmadd231ps %%ymm12, %%ymm9, %%ymm4\n\t"
                "vmovaps 608(%[bt]), %%ymm13\n\t"
                "vfmadd231ps %%ymm13, %%ymm8, %%ymm1\n\t"
                "vfmadd231ps %%ymm13, %%ymm9, %%ymm5\n\t"
                "vmovaps 1120(%[bt]), %%ymm14\n\t"
                "vfmadd231ps %%ymm14, %%ymm8, %%ymm2\n\t"
                "vfmadd231ps %%ymm14, %%ymm9, %%ymm6\n\t"
                "vmovaps 1632(%[bt]), %%ymm15\n\t"
                "vfmadd231ps %%ymm15, %%ymm8, %%ymm3\n\t"
                "vfmadd231ps %%ymm15, %%ymm9, %%ymm7\n\t"
                "vmovups 128(%[a]), %%ymm8\n\t"
                "vmovups 640(%[a]), %%ymm9\n\t"
                "vmovups 160(%[a]), %%ymm10\n\t"
                "vmovups 672(%[a]), %%ymm11\n\t"
                "vmovaps 128(%[bt]), %%ymm12\n\t"
                "vmovaps 160(%[bt]), %%ymm13\n\t"
                "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
                "vaddps %%ymm12, %%ymm10, %%ymm15\n\t"
                "vaddps %%ymm13, %%ymm9, %%ymm13\n\t"
                "vaddps %%ymm12, %%ymm11, %%ymm12\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm4\n\t"
                "vmovaps 640(%[bt]), %%ymm12\n\t"
                "vmovaps 672(%[bt]), %%ymm13\n\t"
                "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
                "vaddps %%ymm12, %%ymm10, %%ymm15\n\t"
                "vaddps %%ymm13, %%ymm9, %%ymm13\n\t"
                "vaddps %%ymm12, %%ymm11, %%ymm12\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm1\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm5\n\t"
                "vmovaps 1152(%[bt]), %%ymm12\n\t"
                "vmovaps 1184(%[bt]), %%ymm13\n\t"
                "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
                "vaddps %%ymm12, %%ymm10, %%ymm15\n\t"
                "vaddps %%ymm13, %%ymm9, %%ymm13\n\t"
                "vaddps %%ymm12, %%ymm11, %%ymm12\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm6\n\t"
                "vmovaps 1664(%[bt]), %%ymm12\n\t"
                "vmovaps 1696(%[bt]), %%ymm13\n\t"
                "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
                "vaddps %%ymm12, %%ymm10, %%ymm15\n\t"
                "vaddps %%ymm13, %%ymm9, %%ymm13\n\t"
                "vaddps %%ymm12, %%ymm11, %%ymm12\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm3\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm7\n\t"
                "vmovups 192(%[a]), %%ymm8\n\t"
                "vmovups 704(%[a]), %%ymm9\n\t"
                "vmovaps 192(%[bt]), %%ymm12\n\t"
                "vfmadd231ps %%ymm12, %%ymm8, %%ymm0\n\t"
                "vfmadd231ps %%ymm12, %%ymm9, %%ymm4\n\t"
                "vmovaps 704(%[bt]), %%ymm13\n\t"
                "vfmadd231ps %%ymm13, %%ymm8, %%ymm1\n\t"
                "vfmadd231ps %%ymm13, %%ymm9, %%ymm5\n\t"
                "vmovaps 1216(%[bt]), %%ymm14\n\t"
                "vfmadd231ps %%ymm14, %%ymm8, %%ymm2\n\t"
                "vfmadd231ps %%ymm14, %%ymm9, %%ymm6\n\t"
                "vmovaps 1728(%[bt]), %%ymm15\n\t"
                "vfmadd231ps %%ymm15, %%ymm8, %%ymm3\n\t"
                "vfmadd231ps %%ymm15, %%ymm9, %%ymm7\n\t"
                "vmovups 224(%[a]), %%ymm8\n\t"
                "vmovups 736(%[a]), %%ymm9\n\t"
                "vmovups 256(%[a]), %%ymm10\n\t"
                "vmovups 768(%[a]), %%ymm11\n\t"
                "vmovaps 224(%[bt]), %%ymm12\n\t"
                "vmovaps 256(%[bt]), %%ymm13\n\t"
                "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
                "vaddps %%ymm12, %%ymm10, %%ymm15\n\t"
                "vaddps %%ymm13, %%ymm9, %%ymm13\n\t"
                "vaddps %%ymm12, %%ymm11, %%ymm12\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm4\n\t"
                "vmovaps 736(%[bt]), %%ymm12\n\t"
                "vmovaps 768(%[bt]), %%ymm13\n\t"
                "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
                "vaddps %%ymm12, %%ymm10, %%ymm15\n\t"
                "vaddps %%ymm13, %%ymm9, %%ymm13\n\t"
                "vaddps %%ymm12, %%ymm11, %%ymm12\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm1\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm5\n\t"
                "vmovaps 1248(%[bt]), %%ymm12\n\t"
                "vmovaps 1280(%[bt]), %%ymm13\n\t"
                "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
                "vaddps %%ymm12, %%ymm10, %%ymm15\n\t"
                "vaddps %%ymm13, %%ymm9, %%ymm13\n\t"
                "vaddps %%ymm12, %%ymm11, %%ymm12\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm6\n\t"
                "vmovaps 1760(%[bt]), %%ymm12\n\t"
                "vmovaps 1792(%[bt]), %%ymm13\n\t"
                "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
                "vaddps %%ymm12, %%ymm10, %%ymm15\n\t"
                "vaddps %%ymm13, %%ymm9, %%ymm13\n\t"
                "vaddps %%ymm12, %%ymm11, %%ymm12\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm3\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm7\n\t"
                "vmovups 288(%[a]), %%ymm8\n\t"
                "vmovups 800(%[a]), %%ymm9\n\t"
                "vmovaps 288(%[bt]), %%ymm12\n\t"
                "vfmadd231ps %%ymm12, %%ymm8, %%ymm0\n\t"
                "vfmadd231ps %%ymm12, %%ymm9, %%ymm4\n\t"
                "vmovaps 800(%[bt]), %%ymm13\n\t"
                "vfmadd231ps %%ymm13, %%ymm8, %%ymm1\n\t"
                "vfmadd231ps %%ymm13, %%ymm9, %%ymm5\n\t"
                "vmovaps 1312(%[bt]), %%ymm14\n\t"
                "vfmadd231ps %%ymm14, %%ymm8, %%ymm2\n\t"
                "vfmadd231ps %%ymm14, %%ymm9, %%ymm6\n\t"
                "vmovaps 1824(%[bt]), %%ymm15\n\t"
                "vfmadd231ps %%ymm15, %%ymm8, %%ymm3\n\t"
                "vfmadd231ps %%ymm15, %%ymm9, %%ymm7\n\t"
                "vmovups 320(%[a]), %%ymm8\n\t"
                "vmovups 832(%[a]), %%ymm9\n\t"
                "vmovups 352(%[a]), %%ymm10\n\t"
                "vmovups 864(%[a]), %%ymm11\n\t"
                "vmovaps 320(%[bt]), %%ymm12\n\t"
                "vmovaps 352(%[bt]), %%ymm13\n\t"
                "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
                "vaddps %%ymm12, %%ymm10, %%ymm15\n\t"
                "vaddps %%ymm13, %%ymm9, %%ymm13\n\t"
                "vaddps %%ymm12, %%ymm11, %%ymm12\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm4\n\t"
                "vmovaps 832(%[bt]), %%ymm12\n\t"
                "vmovaps 864(%[bt]), %%ymm13\n\t"
                "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
                "vaddps %%ymm12, %%ymm10, %%ymm15\n\t"
                "vaddps %%ymm13, %%ymm9, %%ymm13\n\t"
                "vaddps %%ymm12, %%ymm11, %%ymm12\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm1\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm5\n\t"
                "vmovaps 1344(%[bt]), %%ymm12\n\t"
                "vmovaps 1376(%[bt]), %%ymm13\n\t"
                "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
                "vaddps %%ymm12, %%ymm10, %%ymm15\n\t"
                "vaddps %%ymm13, %%ymm9, %%ymm13\n\t"
                "vaddps %%ymm12, %%ymm11, %%ymm12\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm6\n\t"
                "vmovaps 1856(%[bt]), %%ymm12\n\t"
                "vmovaps 1888(%[bt]), %%ymm13\n\t"
                "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
                "vaddps %%ymm12, %%ymm10, %%ymm15\n\t"
                "vaddps %%ymm13, %%ymm9, %%ymm13\n\t"
                "vaddps %%ymm12, %%ymm11, %%ymm12\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm3\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm7\n\t"
                "vmovups 384(%[a]), %%ymm8\n\t"
                "vmovups 896(%[a]), %%ymm9\n\t"
                "vmovaps 384(%[bt]), %%ymm12\n\t"
                "vfmadd231ps %%ymm12, %%ymm8, %%ymm0\n\t"
                "vfmadd231ps %%ymm12, %%ymm9, %%ymm4\n\t"
                "vmovaps 896(%[bt]), %%ymm13\n\t"
                "vfmadd231ps %%ymm13, %%ymm8, %%ymm1\n\t"
                "vfmadd231ps %%ymm13, %%ymm9, %%ymm5\n\t"
                "vmovaps 1408(%[bt]), %%ymm14\n\t"
                "vfmadd231ps %%ymm14, %%ymm8, %%ymm2\n\t"
                "vfmadd231ps %%ymm14, %%ymm9, %%ymm6\n\t"
                "vmovaps 1920(%[bt]), %%ymm15\n\t"
                "vfmadd231ps %%ymm15, %%ymm8, %%ymm3\n\t"
                "vfmadd231ps %%ymm15, %%ymm9, %%ymm7\n\t"
                "vmovups 416(%[a]), %%ymm8\n\t"
                "vmovups 928(%[a]), %%ymm9\n\t"
                "vmovups 448(%[a]), %%ymm10\n\t"
                "vmovups 960(%[a]), %%ymm11\n\t"
                "vmovaps 416(%[bt]), %%ymm12\n\t"
                "vmovaps 448(%[bt]), %%ymm13\n\t"
                "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
                "vaddps %%ymm12, %%ymm10, %%ymm15\n\t"
                "vaddps %%ymm13, %%ymm9, %%ymm13\n\t"
                "vaddps %%ymm12, %%ymm11, %%ymm12\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm4\n\t"
                "vmovaps 928(%[bt]), %%ymm12\n\t"
                "vmovaps 960(%[bt]), %%ymm13\n\t"
                "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
                "vaddps %%ymm12, %%ymm10, %%ymm15\n\t"
                "vaddps %%ymm13, %%ymm9, %%ymm13\n\t"
                "vaddps %%ymm12, %%ymm11, %%ymm12\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm1\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm5\n\t"
                "vmovaps 1440(%[bt]), %%ymm12\n\t"
                "vmovaps 1472(%[bt]), %%ymm13\n\t"
                "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
                "vaddps %%ymm12, %%ymm10, %%ymm15\n\t"
                "vaddps %%ymm13, %%ymm9, %%ymm13\n\t"
                "vaddps %%ymm12, %%ymm11, %%ymm12\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm6\n\t"
                "vmovaps 1952(%[bt]), %%ymm12\n\t"
                "vmovaps 1984(%[bt]), %%ymm13\n\t"
                "vaddps %%ymm13, %%ymm8, %%ymm14\n\t"
                "vaddps %%ymm12, %%ymm10, %%ymm15\n\t"
                "vaddps %%ymm13, %%ymm9, %%ymm13\n\t"
                "vaddps %%ymm12, %%ymm11, %%ymm12\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm3\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm7\n\t"
                "vmovups 480(%[a]), %%ymm8\n\t"
                "vmovups 992(%[a]), %%ymm9\n\t"
                "vmovaps 480(%[bt]), %%ymm12\n\t"
                "vfmadd231ps %%ymm12, %%ymm8, %%ymm0\n\t"
                "vfmadd231ps %%ymm12, %%ymm9, %%ymm4\n\t"
                "vmovaps 992(%[bt]), %%ymm13\n\t"
                "vfmadd231ps %%ymm13, %%ymm8, %%ymm1\n\t"
                "vfmadd231ps %%ymm13, %%ymm9, %%ymm5\n\t"
                "vmovaps 1504(%[bt]), %%ymm14\n\t"
                "vfmadd231ps %%ymm14, %%ymm8, %%ymm2\n\t"
                "vfmadd231ps %%ymm14, %%ymm9, %%ymm6\n\t"
                "vmovaps 2016(%[bt]), %%ymm15\n\t"
                "vfmadd231ps %%ymm15, %%ymm8, %%ymm3\n\t"
                "vfmadd231ps %%ymm15, %%ymm9, %%ymm7\n\t"
                "vshufps $0x88, %%ymm1, %%ymm0, %%ymm8\n\t"
                "vshufps $0xDD, %%ymm1, %%ymm0, %%ymm9\n\t"
                "vshufps $0x88, %%ymm3, %%ymm2, %%ymm10\n\t"
                "vshufps $0xDD, %%ymm3, %%ymm2, %%ymm11\n\t"
                "vaddps %%ymm9, %%ymm8, %%ymm8\n\t"
                "vaddps %%ymm11, %%ymm10, %%ymm10\n\t"
                "vshufps $0x88, %%ymm10, %%ymm8, %%ymm0\n\t"
                "vshufps $0xDD, %%ymm10, %%ymm8, %%ymm1\n\t"
                "vaddps %%ymm1, %%ymm0, %%ymm0\n\t"
                "vextractf128 $1, %%ymm0, %%xmm1\n\t"
                "vaddps 0(%[nx]), %%xmm1, %%xmm1\n\t"
                "vaddps 0(%[ne]), %%xmm0, %%xmm0\n\t"
                "vaddps %%xmm1, %%xmm0, %%xmm0\n\t"
                "vmovups %%xmm0, 0(%[c])\n\t"
                "vshufps $0x88, %%ymm5, %%ymm4, %%ymm12\n\t"
                "vshufps $0xDD, %%ymm5, %%ymm4, %%ymm13\n\t"
                "vshufps $0x88, %%ymm7, %%ymm6, %%ymm14\n\t"
                "vshufps $0xDD, %%ymm7, %%ymm6, %%ymm15\n\t"
                "vaddps %%ymm13, %%ymm12, %%ymm12\n\t"
                "vaddps %%ymm15, %%ymm14, %%ymm14\n\t"
                "vshufps $0x88, %%ymm14, %%ymm12, %%ymm4\n\t"
                "vshufps $0xDD, %%ymm14, %%ymm12, %%ymm5\n\t"
                "vaddps %%ymm5, %%ymm4, %%ymm4\n\t"
                "vextractf128 $1, %%ymm4, %%xmm5\n\t"
                "vaddps 16(%[nx]), %%xmm5, %%xmm5\n\t"
                "vaddps 0(%[ne]), %%xmm4, %%xmm4\n\t"
                "vaddps %%xmm5, %%xmm4, %%xmm4\n\t"
                "vmovups %%xmm4, 512(%[c])\n\t"
                "addq $2048, %[bt]\n\t"
                "addq $16, %[ne]\n\t"
                "addq $16, %[c]\n\t"
                "decq %[cnt]\n\t"
                "jnz 1b\n\t"
                : [bt] "+r"(bt), [ne] "+r"(ne), [c] "+r"(c), [cnt] "+r"(cnt)
                : [a] "r"(a), [nx] "r"(nx)
                : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
                  "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
            );
        }
    }
}
#endif

static __attribute__((noinline, cold)) void gemm_fallback(
    const float * restrict A, const float * restrict B, float * restrict C, int M, int N, int K) {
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

__attribute__((aligned(64)))
void challenge_gemm(const float * restrict A, const float * restrict B, float * restrict C, int M, int N, int K) {
#if defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 128) | (N ^ 128) | (K ^ 128)) == 0, 1)) {
        dot_gemm(A, B, C);
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}
