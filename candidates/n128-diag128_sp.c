/*
 * FP32 GEMM, N = 128: the mixed pair-product kernel of rpinho's entry #155, made broadcast-free.
 *
 * Derived from rpinho's AutoPrize entry #155:
 *   https://autoprize.org/api/submission?id=155
 * Kept from that entry: the 4 x 16 register blocking with 8 accumulators, the alternation of a
 * plain FMA step with a Winograd pair step
 *   (a0 + b1) * (a1 + b0) = a0*b0 + a1*b1 + a0*a1 + b0*b1,
 * the xi (row) / eta (column) corrections folded into the accumulator start values, the packed
 * 16-column B panel, and the cold scalar fallback.
 *
 * The optimization: no vbroadcastss in the kernel. The original kernel broadcasts one A scalar per
 * accumulator row and depth (4 broadcasts per k). On AMD Zen a broadcast-from-memory is a load
 * plus an FP-pipe micro-op, so those compete with the FMAs and adds of the pair products. Here the
 * A operand is a real 8-lane vector: column k of A for 8 consecutive rows, stored in a doubled
 * 64-byte slot so that the lane rotations d = 0..7 are plain unaligned loads that never cross a
 * cache line. Accumulator (c, d) then holds C[i0 + (l + d) % 8][j0 + 8c + l] in lane l; two passes
 * (d = 0..3 and d = 4..7) cover an 8 x 16 block, and a 24-blend network per 8 x 8 block puts the
 * result back in row-major order. Loads per step and FMA/add counts are unchanged; the FP pipes no
 * longer carry any shuffle/broadcast work in the inner loop. The A slots are packed 16 rows at a
 * time into a buffer that stays in L1 while the pre-packed B panels stream past it.
 *
 * Depth schedule per k-range of 128 (S = plain FMA step, 1 k; T = pair step, 2 k): 10 x [S T S T S T S T] + [S T S T S S];
 * 42 pairs, 44 plain depths.
 */
#include <stddef.h>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>

#define DN 128
#define DKS 1                       /* k-ranges per product (keeps slots + panel inside L1) */
#define DKP (DN / DKS)
#define DRB 2                       /* 8-row chunks packed per A block */
static float dg_pa[DRB * DKP * 16] __attribute__((aligned(64)));             /* [row chunk][k][16]: column k, rows i0..i0+7, twice */
static float dg_pb[DKS * (DN / 16) * DKP * 16] __attribute__((aligned(64))); /* [k-range][panel][k][16]: B[k][j0..j0+15] */
static float dg_xi[DRB * 16] __attribute__((aligned(64)));                   /* [row chunk]: xi for 8 rows, twice */
static float dg_ne[DKS * DN] __attribute__((aligned(64)));                   /* [k-range][j]: -eta_j */
static float dg_sc[8 * 16] __attribute__((aligned(64)));                     /* rotated-diagonal result of one 8 x 16 block */
static const short dg_pairs[] = { 1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 37, 40, 43, 46, 49, 52, 55, 58, 61, 64, 67, 70, 73, 76, 79, 82, 85, 88, 91, 94, 97, 100, 103, 106, 109, 112, 115, 118, 121, 124 };                          /* first k of each pair step, per k-range */
#define DNP ((int)(sizeof dg_pairs / sizeof dg_pairs[0]))

/* Pack DRB chunks of 8 rows for k-range kh: slot [chunk][k] = column k of those rows, stored twice; plus xi. */
static __attribute__((noinline)) void dg_pack_a(const float * restrict A, int kh) {
    for (int ch = 0; ch < DRB; ++ch) {
        const float *a = A + (size_t)ch * 8 * DN + (size_t)kh * DKP;
        float *d = dg_pa + (size_t)ch * DKP * 16;
        for (int k = 0; k < DKP; k += 4, d += 64) {
            __m256 r0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(a + k)),          _mm_loadu_ps(a + 4 * DN + k), 1);
            __m256 r1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(a + DN + k)),     _mm_loadu_ps(a + 5 * DN + k), 1);
            __m256 r2 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(a + 2 * DN + k)), _mm_loadu_ps(a + 6 * DN + k), 1);
            __m256 r3 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(a + 3 * DN + k)), _mm_loadu_ps(a + 7 * DN + k), 1);
            __m256 t0 = _mm256_unpacklo_ps(r0, r1), t1 = _mm256_unpackhi_ps(r0, r1);
            __m256 t2 = _mm256_unpacklo_ps(r2, r3), t3 = _mm256_unpackhi_ps(r2, r3);
            __m256 v0 = _mm256_shuffle_ps(t0, t2, 0x44), v1 = _mm256_shuffle_ps(t0, t2, 0xEE);
            __m256 v2 = _mm256_shuffle_ps(t1, t3, 0x44), v3 = _mm256_shuffle_ps(t1, t3, 0xEE);
            _mm256_store_ps(d,      v0); _mm256_store_ps(d + 8,  v0);
            _mm256_store_ps(d + 16, v1); _mm256_store_ps(d + 24, v1);
            _mm256_store_ps(d + 32, v2); _mm256_store_ps(d + 40, v2);
            _mm256_store_ps(d + 48, v3); _mm256_store_ps(d + 56, v3);
        }
        /* xi for these 8 rows: one lane per row, no horizontal sums needed */
        const float *p = dg_pa + (size_t)ch * DKP * 16;
        __m256 x0 = _mm256_setzero_ps(), x1 = _mm256_setzero_ps();
        int t = 0;
        for (; t + 1 < DNP; t += 2) {
            x0 = _mm256_fmadd_ps(_mm256_load_ps(p + 16 * dg_pairs[t]),     _mm256_load_ps(p + 16 * dg_pairs[t] + 16),     x0);
            x1 = _mm256_fmadd_ps(_mm256_load_ps(p + 16 * dg_pairs[t + 1]), _mm256_load_ps(p + 16 * dg_pairs[t + 1] + 16), x1);
        }
        for (; t < DNP; ++t)
            x0 = _mm256_fmadd_ps(_mm256_load_ps(p + 16 * dg_pairs[t]), _mm256_load_ps(p + 16 * dg_pairs[t] + 16), x0);
        x0 = _mm256_add_ps(x0, x1);
        _mm256_store_ps(dg_xi + 16 * ch, x0);
        _mm256_store_ps(dg_xi + 16 * ch + 8, x0);
    }
}

static __attribute__((noinline)) void dg_pack_b(const float * restrict B) {
    for (int kh = 0; kh < DKS; ++kh) {
        for (int j = 0; j < DN; j += 16) {
            const float *b = B + (size_t)kh * DKP * DN + j;
            float *d = dg_pb + ((size_t)kh * (DN / 16) + j / 16) * DKP * 16;
            for (int k = 0; k < DKP; ++k) {
                _mm256_store_ps(d + 16 * k,     _mm256_loadu_ps(b + (size_t)k * DN));
                _mm256_store_ps(d + 16 * k + 8, _mm256_loadu_ps(b + (size_t)k * DN + 8));
            }
            __m256 e0 = _mm256_setzero_ps(), e1 = _mm256_setzero_ps();
            for (int t = 0; t < DNP; ++t) {
                const float *p = d + 16 * dg_pairs[t];
                e0 = _mm256_fmadd_ps(_mm256_load_ps(p),     _mm256_load_ps(p + 16), e0);
                e1 = _mm256_fmadd_ps(_mm256_load_ps(p + 8), _mm256_load_ps(p + 24), e1);
            }
            __m256 z = _mm256_setzero_ps();
            _mm256_store_ps(dg_ne + (size_t)kh * DN + j,     _mm256_sub_ps(z, e0));
            _mm256_store_ps(dg_ne + (size_t)kh * DN + j + 8, _mm256_sub_ps(z, e1));
        }
    }
}

/* One pass: 8 rows x 16 columns, four of the eight lane rotations, DKP k-steps. */
static inline __attribute__((always_inline)) void dg_pass(
    const float *pa, const float *pb, const float *ne, const float *xp, float *sk) {
    long cnt = 10;
    __asm__ __volatile__ (
        "vmovaps 0(%[ne]), %%ymm8\n\t"
        "vmovaps 32(%[ne]), %%ymm9\n\t"
        "vmovups 0(%[xp]), %%ymm12\n\t"
        "vmovups 4(%[xp]), %%ymm13\n\t"
        "vmovups 8(%[xp]), %%ymm14\n\t"
        "vmovups 12(%[xp]), %%ymm15\n\t"
        "vsubps %%ymm12, %%ymm8, %%ymm0\n\t"
        "vsubps %%ymm12, %%ymm9, %%ymm1\n\t"
        "vsubps %%ymm13, %%ymm8, %%ymm2\n\t"
        "vsubps %%ymm13, %%ymm9, %%ymm3\n\t"
        "vsubps %%ymm14, %%ymm8, %%ymm4\n\t"
        "vsubps %%ymm14, %%ymm9, %%ymm5\n\t"
        "vsubps %%ymm15, %%ymm8, %%ymm6\n\t"
        "vsubps %%ymm15, %%ymm9, %%ymm7\n\t"
        ".p2align 5\n\t"
        "1:\n\t"
        "vmovaps 0(%[pb]), %%ymm8\n\t"
        "vmovaps 32(%[pb]), %%ymm9\n\t"
        "vmovups 0(%[pa]), %%ymm12\n\t"
        "vmovups 4(%[pa]), %%ymm13\n\t"
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
        "vmovups 8(%[pa]), %%ymm14\n\t"
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
        "vmovups 12(%[pa]), %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"
        "vmovaps 64(%[pb]), %%ymm8\n\t"
        "vmovaps 96(%[pb]), %%ymm9\n\t"
        "vmovaps 128(%[pb]), %%ymm10\n\t"
        "vmovaps 160(%[pb]), %%ymm11\n\t"
        "vmovups 64(%[pa]), %%ymm12\n\t"
        "vmovups 128(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm1\n\t"
        "vmovups 68(%[pa]), %%ymm12\n\t"
        "vmovups 132(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm3\n\t"
        "vmovups 72(%[pa]), %%ymm12\n\t"
        "vmovups 136(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm5\n\t"
        "vmovups 76(%[pa]), %%ymm12\n\t"
        "vmovups 140(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm7\n\t"
        "vmovaps 192(%[pb]), %%ymm8\n\t"
        "vmovaps 224(%[pb]), %%ymm9\n\t"
        "vmovups 192(%[pa]), %%ymm12\n\t"
        "vmovups 196(%[pa]), %%ymm13\n\t"
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
        "vmovups 200(%[pa]), %%ymm14\n\t"
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
        "vmovups 204(%[pa]), %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"
        "vmovaps 256(%[pb]), %%ymm8\n\t"
        "vmovaps 288(%[pb]), %%ymm9\n\t"
        "vmovaps 320(%[pb]), %%ymm10\n\t"
        "vmovaps 352(%[pb]), %%ymm11\n\t"
        "vmovups 256(%[pa]), %%ymm12\n\t"
        "vmovups 320(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm1\n\t"
        "vmovups 260(%[pa]), %%ymm12\n\t"
        "vmovups 324(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm3\n\t"
        "vmovups 264(%[pa]), %%ymm12\n\t"
        "vmovups 328(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm5\n\t"
        "vmovups 268(%[pa]), %%ymm12\n\t"
        "vmovups 332(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm7\n\t"
        "vmovaps 384(%[pb]), %%ymm8\n\t"
        "vmovaps 416(%[pb]), %%ymm9\n\t"
        "vmovups 384(%[pa]), %%ymm12\n\t"
        "vmovups 388(%[pa]), %%ymm13\n\t"
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
        "vmovups 392(%[pa]), %%ymm14\n\t"
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
        "vmovups 396(%[pa]), %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"
        "vmovaps 448(%[pb]), %%ymm8\n\t"
        "vmovaps 480(%[pb]), %%ymm9\n\t"
        "vmovaps 512(%[pb]), %%ymm10\n\t"
        "vmovaps 544(%[pb]), %%ymm11\n\t"
        "vmovups 448(%[pa]), %%ymm12\n\t"
        "vmovups 512(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm1\n\t"
        "vmovups 452(%[pa]), %%ymm12\n\t"
        "vmovups 516(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm3\n\t"
        "vmovups 456(%[pa]), %%ymm12\n\t"
        "vmovups 520(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm5\n\t"
        "vmovups 460(%[pa]), %%ymm12\n\t"
        "vmovups 524(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm7\n\t"
        "vmovaps 576(%[pb]), %%ymm8\n\t"
        "vmovaps 608(%[pb]), %%ymm9\n\t"
        "vmovups 576(%[pa]), %%ymm12\n\t"
        "vmovups 580(%[pa]), %%ymm13\n\t"
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
        "vmovups 584(%[pa]), %%ymm14\n\t"
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
        "vmovups 588(%[pa]), %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"
        "vmovaps 640(%[pb]), %%ymm8\n\t"
        "vmovaps 672(%[pb]), %%ymm9\n\t"
        "vmovaps 704(%[pb]), %%ymm10\n\t"
        "vmovaps 736(%[pb]), %%ymm11\n\t"
        "vmovups 640(%[pa]), %%ymm12\n\t"
        "vmovups 704(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm1\n\t"
        "vmovups 644(%[pa]), %%ymm12\n\t"
        "vmovups 708(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm3\n\t"
        "vmovups 648(%[pa]), %%ymm12\n\t"
        "vmovups 712(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm5\n\t"
        "vmovups 652(%[pa]), %%ymm12\n\t"
        "vmovups 716(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm7\n\t"
        "addq $768, %[pa]\n\t"
        "addq $768, %[pb]\n\t"
        "decq %[cnt]\n\t"
        "jnz 1b\n\t"
        "vmovaps 0(%[pb]), %%ymm8\n\t"
        "vmovaps 32(%[pb]), %%ymm9\n\t"
        "vmovups 0(%[pa]), %%ymm12\n\t"
        "vmovups 4(%[pa]), %%ymm13\n\t"
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
        "vmovups 8(%[pa]), %%ymm14\n\t"
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
        "vmovups 12(%[pa]), %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"
        "vmovaps 64(%[pb]), %%ymm8\n\t"
        "vmovaps 96(%[pb]), %%ymm9\n\t"
        "vmovaps 128(%[pb]), %%ymm10\n\t"
        "vmovaps 160(%[pb]), %%ymm11\n\t"
        "vmovups 64(%[pa]), %%ymm12\n\t"
        "vmovups 128(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm1\n\t"
        "vmovups 68(%[pa]), %%ymm12\n\t"
        "vmovups 132(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm3\n\t"
        "vmovups 72(%[pa]), %%ymm12\n\t"
        "vmovups 136(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm5\n\t"
        "vmovups 76(%[pa]), %%ymm12\n\t"
        "vmovups 140(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm7\n\t"
        "vmovaps 192(%[pb]), %%ymm8\n\t"
        "vmovaps 224(%[pb]), %%ymm9\n\t"
        "vmovups 192(%[pa]), %%ymm12\n\t"
        "vmovups 196(%[pa]), %%ymm13\n\t"
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
        "vmovups 200(%[pa]), %%ymm14\n\t"
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
        "vmovups 204(%[pa]), %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"
        "vmovaps 256(%[pb]), %%ymm8\n\t"
        "vmovaps 288(%[pb]), %%ymm9\n\t"
        "vmovaps 320(%[pb]), %%ymm10\n\t"
        "vmovaps 352(%[pb]), %%ymm11\n\t"
        "vmovups 256(%[pa]), %%ymm12\n\t"
        "vmovups 320(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm1\n\t"
        "vmovups 260(%[pa]), %%ymm12\n\t"
        "vmovups 324(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm3\n\t"
        "vmovups 264(%[pa]), %%ymm12\n\t"
        "vmovups 328(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm5\n\t"
        "vmovups 268(%[pa]), %%ymm12\n\t"
        "vmovups 332(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm7\n\t"
        "vmovaps 384(%[pb]), %%ymm8\n\t"
        "vmovaps 416(%[pb]), %%ymm9\n\t"
        "vmovups 384(%[pa]), %%ymm12\n\t"
        "vmovups 388(%[pa]), %%ymm13\n\t"
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
        "vmovups 392(%[pa]), %%ymm14\n\t"
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
        "vmovups 396(%[pa]), %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"
        "vmovaps 448(%[pb]), %%ymm8\n\t"
        "vmovaps 480(%[pb]), %%ymm9\n\t"
        "vmovups 448(%[pa]), %%ymm12\n\t"
        "vmovups 452(%[pa]), %%ymm13\n\t"
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
        "vmovups 456(%[pa]), %%ymm14\n\t"
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
        "vmovups 460(%[pa]), %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"
        "vmovaps %%ymm0, 0(%[sk])\n\t"
        "vmovaps %%ymm1, 32(%[sk])\n\t"
        "vmovaps %%ymm2, 64(%[sk])\n\t"
        "vmovaps %%ymm3, 96(%[sk])\n\t"
        "vmovaps %%ymm4, 128(%[sk])\n\t"
        "vmovaps %%ymm5, 160(%[sk])\n\t"
        "vmovaps %%ymm6, 192(%[sk])\n\t"
        "vmovaps %%ymm7, 224(%[sk])\n\t"
        : [pa] "+r"(pa), [pb] "+r"(pb), [cnt] "+r"(cnt)
        : [ne] "r"(ne), [xp] "r"(xp), [sk] "r"(sk)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
    );
}

/* Rotated-diagonal layout -> row-major C for one 8 x 8 block: R[s][m] = M[(s - m) & 7][m]. */
static inline __attribute__((always_inline)) void dg_unskew(const float *s, float *c) {
    __m256 m0 = _mm256_load_ps(s),      m1 = _mm256_load_ps(s + 16);
    __m256 m2 = _mm256_load_ps(s + 32), m3 = _mm256_load_ps(s + 48);
    __m256 m4 = _mm256_load_ps(s + 64), m5 = _mm256_load_ps(s + 80);
    __m256 m6 = _mm256_load_ps(s + 96), m7 = _mm256_load_ps(s + 112);
    __m256 p0 = _mm256_blend_ps(m0, m7, 0xAA), p1 = _mm256_blend_ps(m1, m0, 0xAA);
    __m256 p2 = _mm256_blend_ps(m2, m1, 0xAA), p3 = _mm256_blend_ps(m3, m2, 0xAA);
    __m256 p4 = _mm256_blend_ps(m4, m3, 0xAA), p5 = _mm256_blend_ps(m5, m4, 0xAA);
    __m256 p6 = _mm256_blend_ps(m6, m5, 0xAA), p7 = _mm256_blend_ps(m7, m6, 0xAA);
    __m256 q0 = _mm256_blend_ps(p0, p6, 0xCC), q1 = _mm256_blend_ps(p1, p7, 0xCC);
    __m256 q2 = _mm256_blend_ps(p2, p0, 0xCC), q3 = _mm256_blend_ps(p3, p1, 0xCC);
    __m256 q4 = _mm256_blend_ps(p4, p2, 0xCC), q5 = _mm256_blend_ps(p5, p3, 0xCC);
    __m256 q6 = _mm256_blend_ps(p6, p4, 0xCC), q7 = _mm256_blend_ps(p7, p5, 0xCC);
    _mm256_storeu_ps(c,          _mm256_blend_ps(q0, q4, 0xF0));
    _mm256_storeu_ps(c + DN,     _mm256_blend_ps(q1, q5, 0xF0));
    _mm256_storeu_ps(c + 2 * DN, _mm256_blend_ps(q2, q6, 0xF0));
    _mm256_storeu_ps(c + 3 * DN, _mm256_blend_ps(q3, q7, 0xF0));
    _mm256_storeu_ps(c + 4 * DN, _mm256_blend_ps(q4, q0, 0xF0));
    _mm256_storeu_ps(c + 5 * DN, _mm256_blend_ps(q5, q1, 0xF0));
    _mm256_storeu_ps(c + 6 * DN, _mm256_blend_ps(q6, q2, 0xF0));
    _mm256_storeu_ps(c + 7 * DN, _mm256_blend_ps(q7, q3, 0xF0));
}

static __attribute__((noinline)) void dg_gemm(const float * restrict A, const float * restrict B, float * restrict C) {
    dg_pack_b(B);
    #pragma GCC unroll 1
    for (int i = 0; i < DN; i += 8 * DRB) {
        dg_pack_a(A + (size_t)i * DN, 0);
        #pragma GCC unroll 1
        for (int jp = 0; jp < DN / 16; ++jp) {{
            const float *pb = dg_pb + (size_t)jp * DKP * 16;
            const float *ne = dg_ne + 16 * jp;
            #pragma GCC unroll 1
            for (int ch = 0; ch < DRB; ++ch) {{
                const float *pa = dg_pa + (size_t)ch * DKP * 16;
                const float *xp = dg_xi + 16 * ch;
                float *c = C + (size_t)(i + 8 * ch) * DN + 16 * jp;
                dg_pass(pa,     pb, ne, xp,     dg_sc);
                dg_pass(pa + 4, pb, ne, xp + 4, dg_sc + 64);
                dg_unskew(dg_sc, c);
                dg_unskew(dg_sc + 8, c + 8);
            }}
        }}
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
        dg_gemm(A, B, C);
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}
