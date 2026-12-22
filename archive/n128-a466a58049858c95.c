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
 * (d = 0..3 and d = 4..7) cover an 8 x 16 block, and a 24-blend network per 8 x 8 block, run straight
 * from the accumulator registers at the end of the second pass, puts the result back in row-major order. Loads per step and FMA/add counts are unchanged; the FP pipes no
 * longer carry any shuffle/broadcast work in the inner loop. The A slots are packed 16 rows at a
 * time into a buffer that stays in L1 while the pre-packed B panels stream past it.
 *
 * Depth schedule per k-range of 128 (S = plain FMA step, 1 k; T = pair step, 2 k): 14 x [S S T S S T S] + [S S];
 * 28 pairs, 72 plain depths.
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
static float dg_sc[4 * 16] __attribute__((aligned(64)));                     /* first-pass rotations of one 8 x 16 block */
static const short dg_pairs[] = { 2, 6, 11, 15, 20, 24, 29, 33, 38, 42, 47, 51, 56, 60, 65, 69, 74, 78, 83, 87, 92, 96, 101, 105, 110, 114, 119, 123 };                          /* first k of each pair step, per k-range */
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

/* One pass: 8 rows x 16 columns, four of the eight lane rotations, DKP k-steps. The second pass of a
   block ends with the blend network that turns the eight rotations back into row-major C. */
static inline __attribute__((always_inline)) void dg_pass(
    const float *pa, const float *pb, const float *ne, const float *xp, float *sk) {
    long cnt = 14;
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
        "vmovups 64(%[pa]), %%ymm12\n\t"
        "vmovups 68(%[pa]), %%ymm13\n\t"
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
        "vmovups 72(%[pa]), %%ymm14\n\t"
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
        "vmovups 76(%[pa]), %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"
        "vmovaps 128(%[pb]), %%ymm8\n\t"
        "vmovaps 160(%[pb]), %%ymm9\n\t"
        "vmovaps 192(%[pb]), %%ymm10\n\t"
        "vmovaps 224(%[pb]), %%ymm11\n\t"
        "vmovups 128(%[pa]), %%ymm12\n\t"
        "vmovups 192(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm1\n\t"
        "vmovups 132(%[pa]), %%ymm12\n\t"
        "vmovups 196(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm3\n\t"
        "vmovups 136(%[pa]), %%ymm12\n\t"
        "vmovups 200(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm5\n\t"
        "vmovups 140(%[pa]), %%ymm12\n\t"
        "vmovups 204(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm7\n\t"
        "vmovaps 256(%[pb]), %%ymm8\n\t"
        "vmovaps 288(%[pb]), %%ymm9\n\t"
        "vmovups 256(%[pa]), %%ymm12\n\t"
        "vmovups 260(%[pa]), %%ymm13\n\t"
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
        "vmovups 264(%[pa]), %%ymm14\n\t"
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
        "vmovups 268(%[pa]), %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"
        "vmovaps 320(%[pb]), %%ymm8\n\t"
        "vmovaps 352(%[pb]), %%ymm9\n\t"
        "vmovups 320(%[pa]), %%ymm12\n\t"
        "vmovups 324(%[pa]), %%ymm13\n\t"
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
        "vmovups 328(%[pa]), %%ymm14\n\t"
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
        "vmovups 332(%[pa]), %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"
        "vmovaps 384(%[pb]), %%ymm8\n\t"
        "vmovaps 416(%[pb]), %%ymm9\n\t"
        "vmovaps 448(%[pb]), %%ymm10\n\t"
        "vmovaps 480(%[pb]), %%ymm11\n\t"
        "vmovups 384(%[pa]), %%ymm12\n\t"
        "vmovups 448(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm1\n\t"
        "vmovups 388(%[pa]), %%ymm12\n\t"
        "vmovups 452(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm3\n\t"
        "vmovups 392(%[pa]), %%ymm12\n\t"
        "vmovups 456(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm5\n\t"
        "vmovups 396(%[pa]), %%ymm12\n\t"
        "vmovups 460(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm7\n\t"
        "vmovaps 512(%[pb]), %%ymm8\n\t"
        "vmovaps 544(%[pb]), %%ymm9\n\t"
        "vmovups 512(%[pa]), %%ymm12\n\t"
        "vmovups 516(%[pa]), %%ymm13\n\t"
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
        "vmovups 520(%[pa]), %%ymm14\n\t"
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
        "vmovups 524(%[pa]), %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"
        "addq $576, %[pa]\n\t"
        "addq $576, %[pb]\n\t"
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
        "vmovups 64(%[pa]), %%ymm12\n\t"
        "vmovups 68(%[pa]), %%ymm13\n\t"
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
        "vmovups 72(%[pa]), %%ymm14\n\t"
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
        "vmovups 76(%[pa]), %%ymm15\n\t"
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

static inline __attribute__((always_inline)) void dg_pass_fin(
    const float *pa, const float *pb, const float *ne, const float *xp, const float *sk, float *c) {
    long cnt = 14;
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
        "vmovups 64(%[pa]), %%ymm12\n\t"
        "vmovups 68(%[pa]), %%ymm13\n\t"
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
        "vmovups 72(%[pa]), %%ymm14\n\t"
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
        "vmovups 76(%[pa]), %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"
        "vmovaps 128(%[pb]), %%ymm8\n\t"
        "vmovaps 160(%[pb]), %%ymm9\n\t"
        "vmovaps 192(%[pb]), %%ymm10\n\t"
        "vmovaps 224(%[pb]), %%ymm11\n\t"
        "vmovups 128(%[pa]), %%ymm12\n\t"
        "vmovups 192(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm1\n\t"
        "vmovups 132(%[pa]), %%ymm12\n\t"
        "vmovups 196(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm3\n\t"
        "vmovups 136(%[pa]), %%ymm12\n\t"
        "vmovups 200(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm5\n\t"
        "vmovups 140(%[pa]), %%ymm12\n\t"
        "vmovups 204(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm7\n\t"
        "vmovaps 256(%[pb]), %%ymm8\n\t"
        "vmovaps 288(%[pb]), %%ymm9\n\t"
        "vmovups 256(%[pa]), %%ymm12\n\t"
        "vmovups 260(%[pa]), %%ymm13\n\t"
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
        "vmovups 264(%[pa]), %%ymm14\n\t"
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
        "vmovups 268(%[pa]), %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"
        "vmovaps 320(%[pb]), %%ymm8\n\t"
        "vmovaps 352(%[pb]), %%ymm9\n\t"
        "vmovups 320(%[pa]), %%ymm12\n\t"
        "vmovups 324(%[pa]), %%ymm13\n\t"
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
        "vmovups 328(%[pa]), %%ymm14\n\t"
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
        "vmovups 332(%[pa]), %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"
        "vmovaps 384(%[pb]), %%ymm8\n\t"
        "vmovaps 416(%[pb]), %%ymm9\n\t"
        "vmovaps 448(%[pb]), %%ymm10\n\t"
        "vmovaps 480(%[pb]), %%ymm11\n\t"
        "vmovups 384(%[pa]), %%ymm12\n\t"
        "vmovups 448(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm1\n\t"
        "vmovups 388(%[pa]), %%ymm12\n\t"
        "vmovups 452(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm3\n\t"
        "vmovups 392(%[pa]), %%ymm12\n\t"
        "vmovups 456(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm5\n\t"
        "vmovups 396(%[pa]), %%ymm12\n\t"
        "vmovups 460(%[pa]), %%ymm13\n\t"
        "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
        "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
        "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
        "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t"
        "vfmadd231ps %%ymm13, %%ymm12, %%ymm7\n\t"
        "vmovaps 512(%[pb]), %%ymm8\n\t"
        "vmovaps 544(%[pb]), %%ymm9\n\t"
        "vmovups 512(%[pa]), %%ymm12\n\t"
        "vmovups 516(%[pa]), %%ymm13\n\t"
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
        "vmovups 520(%[pa]), %%ymm14\n\t"
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
        "vmovups 524(%[pa]), %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"
        "addq $576, %[pa]\n\t"
        "addq $576, %[pb]\n\t"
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
        "vmovups 64(%[pa]), %%ymm12\n\t"
        "vmovups 68(%[pa]), %%ymm13\n\t"
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
        "vmovups 72(%[pa]), %%ymm14\n\t"
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
        "vmovups 76(%[pa]), %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"
        "vmovaps 0(%[sk]), %%ymm8\n\t"
        "vmovaps 64(%[sk]), %%ymm9\n\t"
        "vmovaps 128(%[sk]), %%ymm10\n\t"
        "vmovaps 192(%[sk]), %%ymm11\n\t"
        "vblendps $170, %%ymm6, %%ymm8, %%ymm12\n\t"
        "vblendps $170, %%ymm8, %%ymm9, %%ymm8\n\t"
        "vblendps $170, %%ymm9, %%ymm10, %%ymm9\n\t"
        "vblendps $170, %%ymm10, %%ymm11, %%ymm10\n\t"
        "vblendps $170, %%ymm11, %%ymm0, %%ymm11\n\t"
        "vblendps $170, %%ymm0, %%ymm2, %%ymm0\n\t"
        "vblendps $170, %%ymm2, %%ymm4, %%ymm2\n\t"
        "vblendps $170, %%ymm4, %%ymm6, %%ymm4\n\t"
        "vblendps $204, %%ymm2, %%ymm12, %%ymm6\n\t"
        "vblendps $204, %%ymm4, %%ymm8, %%ymm13\n\t"
        "vblendps $204, %%ymm12, %%ymm9, %%ymm12\n\t"
        "vblendps $204, %%ymm8, %%ymm10, %%ymm8\n\t"
        "vblendps $204, %%ymm9, %%ymm11, %%ymm9\n\t"
        "vblendps $204, %%ymm10, %%ymm0, %%ymm10\n\t"
        "vblendps $204, %%ymm11, %%ymm2, %%ymm11\n\t"
        "vblendps $204, %%ymm0, %%ymm4, %%ymm0\n\t"
        "vblendps $240, %%ymm9, %%ymm6, %%ymm14\n\t"
        "vmovups %%ymm14, 0(%[c])\n\t"
        "vblendps $240, %%ymm6, %%ymm9, %%ymm14\n\t"
        "vmovups %%ymm14, 2048(%[c])\n\t"
        "vblendps $240, %%ymm10, %%ymm13, %%ymm14\n\t"
        "vmovups %%ymm14, 512(%[c])\n\t"
        "vblendps $240, %%ymm13, %%ymm10, %%ymm14\n\t"
        "vmovups %%ymm14, 2560(%[c])\n\t"
        "vblendps $240, %%ymm11, %%ymm12, %%ymm14\n\t"
        "vmovups %%ymm14, 1024(%[c])\n\t"
        "vblendps $240, %%ymm12, %%ymm11, %%ymm14\n\t"
        "vmovups %%ymm14, 3072(%[c])\n\t"
        "vblendps $240, %%ymm0, %%ymm8, %%ymm14\n\t"
        "vmovups %%ymm14, 1536(%[c])\n\t"
        "vblendps $240, %%ymm8, %%ymm0, %%ymm14\n\t"
        "vmovups %%ymm14, 3584(%[c])\n\t"
        "vmovaps 32(%[sk]), %%ymm8\n\t"
        "vmovaps 96(%[sk]), %%ymm9\n\t"
        "vmovaps 160(%[sk]), %%ymm10\n\t"
        "vmovaps 224(%[sk]), %%ymm11\n\t"
        "vblendps $170, %%ymm7, %%ymm8, %%ymm12\n\t"
        "vblendps $170, %%ymm8, %%ymm9, %%ymm8\n\t"
        "vblendps $170, %%ymm9, %%ymm10, %%ymm9\n\t"
        "vblendps $170, %%ymm10, %%ymm11, %%ymm10\n\t"
        "vblendps $170, %%ymm11, %%ymm1, %%ymm11\n\t"
        "vblendps $170, %%ymm1, %%ymm3, %%ymm1\n\t"
        "vblendps $170, %%ymm3, %%ymm5, %%ymm3\n\t"
        "vblendps $170, %%ymm5, %%ymm7, %%ymm5\n\t"
        "vblendps $204, %%ymm3, %%ymm12, %%ymm7\n\t"
        "vblendps $204, %%ymm5, %%ymm8, %%ymm13\n\t"
        "vblendps $204, %%ymm12, %%ymm9, %%ymm12\n\t"
        "vblendps $204, %%ymm8, %%ymm10, %%ymm8\n\t"
        "vblendps $204, %%ymm9, %%ymm11, %%ymm9\n\t"
        "vblendps $204, %%ymm10, %%ymm1, %%ymm10\n\t"
        "vblendps $204, %%ymm11, %%ymm3, %%ymm11\n\t"
        "vblendps $204, %%ymm1, %%ymm5, %%ymm1\n\t"
        "vblendps $240, %%ymm9, %%ymm7, %%ymm14\n\t"
        "vmovups %%ymm14, 32(%[c])\n\t"
        "vblendps $240, %%ymm7, %%ymm9, %%ymm14\n\t"
        "vmovups %%ymm14, 2080(%[c])\n\t"
        "vblendps $240, %%ymm10, %%ymm13, %%ymm14\n\t"
        "vmovups %%ymm14, 544(%[c])\n\t"
        "vblendps $240, %%ymm13, %%ymm10, %%ymm14\n\t"
        "vmovups %%ymm14, 2592(%[c])\n\t"
        "vblendps $240, %%ymm11, %%ymm12, %%ymm14\n\t"
        "vmovups %%ymm14, 1056(%[c])\n\t"
        "vblendps $240, %%ymm12, %%ymm11, %%ymm14\n\t"
        "vmovups %%ymm14, 3104(%[c])\n\t"
        "vblendps $240, %%ymm1, %%ymm8, %%ymm14\n\t"
        "vmovups %%ymm14, 1568(%[c])\n\t"
        "vblendps $240, %%ymm8, %%ymm1, %%ymm14\n\t"
        "vmovups %%ymm14, 3616(%[c])\n\t"
        : [pa] "+r"(pa), [pb] "+r"(pb), [cnt] "+r"(cnt)
        : [ne] "r"(ne), [xp] "r"(xp), [sk] "r"(sk), [c] "r"(c)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
    );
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
                dg_pass(pa, pb, ne, xp, dg_sc);
                dg_pass_fin(pa + 4, pb, ne, xp + 4, dg_sc, c);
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
