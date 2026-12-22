/* The packing pass also computes the first four output rows from the incoming vectors, eliminating a packed-panel traversal. */
/* Extends kosters, AutoPrize #251, https://autoprize.org/api/submission?id=251. Davis version: striped correction reduction and unrolled packed-panel construction, advance-load paired B vectors during ordinary multiply. */
#include <stddef.h>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>

static float Bp64[64 * 16] __attribute__((aligned(64)));
static float xi64[64] __attribute__((aligned(64)));
static float neg_eta64[16] __attribute__((aligned(64)));

static inline __attribute__((always_inline)) void compute_xi_4rows_k42(
    const float * restrict A, float * restrict out) {
    __m256 a0 = _mm256_loadu_ps(A +   0), a1 = _mm256_loadu_ps(A +  64);
    __m256 a2 = _mm256_loadu_ps(A + 128), a3 = _mm256_loadu_ps(A + 192);
    __m256 p01 = _mm256_mul_ps(_mm256_shuffle_ps(a0, a1, 0x88), _mm256_shuffle_ps(a0, a1, 0xDD));
    __m256 p23 = _mm256_mul_ps(_mm256_shuffle_ps(a2, a3, 0x88), _mm256_shuffle_ps(a2, a3, 0xDD));
    for (int k = 8; k < 40; k += 8) {
        a0 = _mm256_loadu_ps(A +   0 + k); a1 = _mm256_loadu_ps(A +  64 + k);
        a2 = _mm256_loadu_ps(A + 128 + k); a3 = _mm256_loadu_ps(A + 192 + k);
        p01 = _mm256_fmadd_ps(_mm256_shuffle_ps(a0, a1, 0x88), _mm256_shuffle_ps(a0, a1, 0xDD), p01);
        p23 = _mm256_fmadd_ps(_mm256_shuffle_ps(a2, a3, 0x88), _mm256_shuffle_ps(a2, a3, 0xDD), p23);
    }
    __m128 s01 = _mm_add_ps(_mm256_castps256_ps128(p01), _mm256_extractf128_ps(p01, 1));
    __m128 s23 = _mm_add_ps(_mm256_castps256_ps128(p23), _mm256_extractf128_ps(p23, 1));
    __m128 sum40 = _mm_add_ps(_mm_shuffle_ps(s01, s23, 0x88), _mm_shuffle_ps(s01, s23, 0xDD));

    __m128 t0 = _mm_castpd_ps(_mm_loadl_pd(_mm_setzero_pd(), (const double *)(A +  40)));
    t0 = _mm_castpd_ps(_mm_loadh_pd(_mm_castps_pd(t0), (const double *)(A + 104)));
    __m128 t1 = _mm_castpd_ps(_mm_loadl_pd(_mm_setzero_pd(), (const double *)(A + 168)));
    t1 = _mm_castpd_ps(_mm_loadh_pd(_mm_castps_pd(t1), (const double *)(A + 232)));
    __m128 res = _mm_fmadd_ps(_mm_shuffle_ps(t0, t1, 0x88), _mm_shuffle_ps(t0, t1, 0xDD), sum40);
    _mm_store_ps(out, res);
}

static __attribute__((noinline)) void pack_first(const float *a,const float *b,float *c) {
      const float *as=a+42,*at=a,*bs=b+2688,*bt=b;
      float *out=Bp64; int count=5;
      __asm__ volatile(
        "vxorps %%ymm0, %%ymm0, %%ymm0\n\t"
        "vxorps %%ymm1, %%ymm1, %%ymm1\n\t"
        "vxorps %%ymm2, %%ymm2, %%ymm2\n\t"
        "vxorps %%ymm3, %%ymm3, %%ymm3\n\t"
        "vxorps %%ymm4, %%ymm4, %%ymm4\n\t"
        "vxorps %%ymm5, %%ymm5, %%ymm5\n\t"
        "vxorps %%ymm6, %%ymm6, %%ymm6\n\t"
        "vxorps %%ymm7, %%ymm7, %%ymm7\n\t"
        "vxorps %%ymm8, %%ymm8, %%ymm8\n\t"
        "vxorps %%ymm9, %%ymm9, %%ymm9\n\t"
        ".p2align 5\n\t"
        "1:\n\t"
        "vmovups 0(%[bs]), %%ymm10\n\t"
        "vmovups 32(%[bs]), %%ymm11\n\t"
        "vmovaps %%ymm10, 0(%[out])\n\t"
        "vmovaps %%ymm11, 32(%[out])\n\t"
        "vbroadcastss 0(%[as]), %%ymm14\n\t"
        "vbroadcastss 256(%[as]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 512(%[as]), %%ymm14\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 768(%[as]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"
        "vmovups 0(%[bt]), %%ymm10\n\t"
        "vmovups 32(%[bt]), %%ymm11\n\t"
        "vmovaps %%ymm10, 64(%[out])\n\t"
        "vmovaps %%ymm11, 96(%[out])\n\t"
        "vbroadcastss 0(%[at]), %%ymm14\n\t"
        "vbroadcastss 256(%[at]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 512(%[at]), %%ymm14\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 768(%[at]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"
        "vmovups 256(%[bt]), %%ymm12\n\t"
        "vmovups 288(%[bt]), %%ymm13\n\t"
        "vfnmadd231ps %%ymm10, %%ymm12, %%ymm8\n\t"
        "vfnmadd231ps %%ymm11, %%ymm13, %%ymm9\n\t"
        "vmovaps %%ymm12, 128(%[out])\n\t"
        "vmovaps %%ymm13, 160(%[out])\n\t"
        "vbroadcastss 4(%[at]), %%ymm14\n\t"
        "vbroadcastss 260(%[at]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 516(%[at]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 772(%[at]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm7\n\t"
        "vmovups 256(%[bs]), %%ymm10\n\t"
        "vmovups 288(%[bs]), %%ymm11\n\t"
        "vmovaps %%ymm10, 192(%[out])\n\t"
        "vmovaps %%ymm11, 224(%[out])\n\t"
        "vbroadcastss 4(%[as]), %%ymm14\n\t"
        "vbroadcastss 260(%[as]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 516(%[as]), %%ymm14\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 772(%[as]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"
        "vmovups 512(%[bt]), %%ymm10\n\t"
        "vmovups 544(%[bt]), %%ymm11\n\t"
        "vmovaps %%ymm10, 256(%[out])\n\t"
        "vmovaps %%ymm11, 288(%[out])\n\t"
        "vbroadcastss 8(%[at]), %%ymm14\n\t"
        "vbroadcastss 264(%[at]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 520(%[at]), %%ymm14\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 776(%[at]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"
        "vmovups 768(%[bt]), %%ymm12\n\t"
        "vmovups 800(%[bt]), %%ymm13\n\t"
        "vfnmadd231ps %%ymm10, %%ymm12, %%ymm8\n\t"
        "vfnmadd231ps %%ymm11, %%ymm13, %%ymm9\n\t"
        "vmovaps %%ymm12, 320(%[out])\n\t"
        "vmovaps %%ymm13, 352(%[out])\n\t"
        "vbroadcastss 12(%[at]), %%ymm14\n\t"
        "vbroadcastss 268(%[at]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 524(%[at]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 780(%[at]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm7\n\t"
        "vmovups 512(%[bs]), %%ymm10\n\t"
        "vmovups 544(%[bs]), %%ymm11\n\t"
        "vmovaps %%ymm10, 384(%[out])\n\t"
        "vmovaps %%ymm11, 416(%[out])\n\t"
        "vbroadcastss 8(%[as]), %%ymm14\n\t"
        "vbroadcastss 264(%[as]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 520(%[as]), %%ymm14\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 776(%[as]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"
        "vmovups 1024(%[bt]), %%ymm10\n\t"
        "vmovups 1056(%[bt]), %%ymm11\n\t"
        "vmovaps %%ymm10, 448(%[out])\n\t"
        "vmovaps %%ymm11, 480(%[out])\n\t"
        "vbroadcastss 16(%[at]), %%ymm14\n\t"
        "vbroadcastss 272(%[at]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 528(%[at]), %%ymm14\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 784(%[at]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"
        "vmovups 1280(%[bt]), %%ymm12\n\t"
        "vmovups 1312(%[bt]), %%ymm13\n\t"
        "vfnmadd231ps %%ymm10, %%ymm12, %%ymm8\n\t"
        "vfnmadd231ps %%ymm11, %%ymm13, %%ymm9\n\t"
        "vmovaps %%ymm12, 512(%[out])\n\t"
        "vmovaps %%ymm13, 544(%[out])\n\t"
        "vbroadcastss 20(%[at]), %%ymm14\n\t"
        "vbroadcastss 276(%[at]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 532(%[at]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 788(%[at]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm7\n\t"
        "vmovups 768(%[bs]), %%ymm10\n\t"
        "vmovups 800(%[bs]), %%ymm11\n\t"
        "vmovaps %%ymm10, 576(%[out])\n\t"
        "vmovaps %%ymm11, 608(%[out])\n\t"
        "vbroadcastss 12(%[as]), %%ymm14\n\t"
        "vbroadcastss 268(%[as]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 524(%[as]), %%ymm14\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 780(%[as]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"
        "vmovups 1536(%[bt]), %%ymm10\n\t"
        "vmovups 1568(%[bt]), %%ymm11\n\t"
        "vmovaps %%ymm10, 640(%[out])\n\t"
        "vmovaps %%ymm11, 672(%[out])\n\t"
        "vbroadcastss 24(%[at]), %%ymm14\n\t"
        "vbroadcastss 280(%[at]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 536(%[at]), %%ymm14\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 792(%[at]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"
        "vmovups 1792(%[bt]), %%ymm12\n\t"
        "vmovups 1824(%[bt]), %%ymm13\n\t"
        "vfnmadd231ps %%ymm10, %%ymm12, %%ymm8\n\t"
        "vfnmadd231ps %%ymm11, %%ymm13, %%ymm9\n\t"
        "vmovaps %%ymm12, 704(%[out])\n\t"
        "vmovaps %%ymm13, 736(%[out])\n\t"
        "vbroadcastss 28(%[at]), %%ymm14\n\t"
        "vbroadcastss 284(%[at]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 540(%[at]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 796(%[at]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm7\n\t"
        "addq $16, %[as]\n\t"
        "addq $32, %[at]\n\t"
        "addq $1024, %[bs]\n\t"
        "addq $2048, %[bt]\n\t"
        "addq $768, %[out]\n\t"
        "dec %k[cnt]\n\t"
        "jne 1b\n\t"
        "vmovups 0(%[bs]), %%ymm10\n\t"
        "vmovups 32(%[bs]), %%ymm11\n\t"
        "vmovaps %%ymm10, 0(%[out])\n\t"
        "vmovaps %%ymm11, 32(%[out])\n\t"
        "vbroadcastss 0(%[as]), %%ymm14\n\t"
        "vbroadcastss 256(%[as]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 512(%[as]), %%ymm14\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 768(%[as]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"
        "vmovups 0(%[bt]), %%ymm10\n\t"
        "vmovups 32(%[bt]), %%ymm11\n\t"
        "vmovaps %%ymm10, 64(%[out])\n\t"
        "vmovaps %%ymm11, 96(%[out])\n\t"
        "vbroadcastss 0(%[at]), %%ymm14\n\t"
        "vbroadcastss 256(%[at]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 512(%[at]), %%ymm14\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 768(%[at]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"
        "vmovups 256(%[bt]), %%ymm12\n\t"
        "vmovups 288(%[bt]), %%ymm13\n\t"
        "vfnmadd231ps %%ymm10, %%ymm12, %%ymm8\n\t"
        "vfnmadd231ps %%ymm11, %%ymm13, %%ymm9\n\t"
        "vmovaps %%ymm12, 128(%[out])\n\t"
        "vmovaps %%ymm13, 160(%[out])\n\t"
        "vbroadcastss 4(%[at]), %%ymm14\n\t"
        "vbroadcastss 260(%[at]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 516(%[at]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 772(%[at]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm7\n\t"
        "vmovups 256(%[bs]), %%ymm10\n\t"
        "vmovups 288(%[bs]), %%ymm11\n\t"
        "vmovaps %%ymm10, 192(%[out])\n\t"
        "vmovaps %%ymm11, 224(%[out])\n\t"
        "vbroadcastss 4(%[as]), %%ymm14\n\t"
        "vbroadcastss 260(%[as]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 516(%[as]), %%ymm14\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 772(%[as]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"
        "vmovups %%ymm0, 0(%[c])\n\t"
        "vmovups %%ymm1, 32(%[c])\n\t"
        "vmovups %%ymm2, 256(%[c])\n\t"
        "vmovups %%ymm3, 288(%[c])\n\t"
        "vmovups %%ymm4, 512(%[c])\n\t"
        "vmovups %%ymm5, 544(%[c])\n\t"
        "vmovups %%ymm6, 768(%[c])\n\t"
        "vmovups %%ymm7, 800(%[c])\n\t"
        "vmovaps %%ymm8, 0(%[neg])\n\t"
        "vmovaps %%ymm9, 32(%[neg])\n\t"
        : [as] "+&r"(as),[at] "+&r"(at),[bs] "+&r"(bs),[bt] "+&r"(bt),
          [out] "+&r"(out),[cnt] "+&r"(count)
        : [c] "r"(c),[neg] "r"(neg_eta64)
        : "cc","memory","ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15");
}

#define STD64_K(oa, ob) \
    "vmovaps " #ob "(%[bp]),    %%ymm8\n\t" \
    "vmovaps " #ob "+32(%[bp]), %%ymm9\n\t" \
    "vbroadcastss " #oa "(%[as]),     %%ymm12\n\t" \
    "vbroadcastss " #oa "+256(%[as]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss " #oa "+512(%[as]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss " #oa "+768(%[as]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t" \
    "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"

#define TRK64_ROW(ro, oa, c0, c1) \
    "vbroadcastss " #ro "+" #oa "(%[at]),   %%ymm12\n\t" \
    "vbroadcastss " #ro "+" #oa "+4(%[at]), %%ymm13\n\t" \
    "vaddps %%ymm10, %%ymm12, %%ymm14\n\t" \
    "vaddps %%ymm8,  %%ymm13, %%ymm15\n\t" \
    "vaddps %%ymm11, %%ymm12, %%ymm12\n\t" \
    "vaddps %%ymm9,  %%ymm13, %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%" c0 "\n\t" \
    "vfmadd231ps %%ymm13, %%ymm12, %%" c1 "\n\t"

#define TRK64_PAIR(oa, ob) \
    "vmovaps " #ob "(%[bp]),    %%ymm8\n\t" \
    "vmovaps " #ob "+32(%[bp]), %%ymm9\n\t" \
    "vmovaps " #ob "+64(%[bp]), %%ymm10\n\t" \
    "vmovaps " #ob "+96(%[bp]), %%ymm11\n\t" \
    TRK64_ROW(  0, oa, "ymm0", "ymm1") \
    TRK64_ROW(256, oa, "ymm2", "ymm3") \
    TRK64_ROW(512, oa, "ymm4", "ymm5") \
    TRK64_ROW(768, oa, "ymm6", "ymm7")

#define BOTH_64(sa,so,pa,po) \
    "vmovaps " #so "(%[bp]),    %%ymm8\n\t" \
    "vmovaps " #so "+32(%[bp]), %%ymm9\n\t" \
    "vbroadcastss " #sa "(%[as]),     %%ymm12\n\t" \
    "vbroadcastss " #sa "+256(%[as]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss " #sa "+512(%[as]), %%ymm14\n\t" \
    "vmovaps " #po "+64(%[bp]), %%ymm10\n\t" \
    "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss " #sa "+768(%[as]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t" \
    "vmovaps " #po "+96(%[bp]), %%ymm11\n\t" \
    "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t" \
    "vmovaps " #po "(%[bp]),    %%ymm8\n\t" \
    "vmovaps " #po "+32(%[bp]), %%ymm9\n\t" \
    TRK64_ROW(  0, pa, "ymm0", "ymm1") \
    TRK64_ROW(256, pa, "ymm2", "ymm3") \
    TRK64_ROW(512, pa, "ymm4", "ymm5") \
    TRK64_ROW(768, pa, "ymm6", "ymm7")

#endif

static __attribute__((noinline, cold)) void gemm_fallback(
    const float * restrict A, const float * restrict B, float * restrict C, int M, int N, int K) {
    for (int i = 0; i < M; ++i) {
        float *ci = C + (size_t)i * N;
        for (int j = 0; j < N; ++j) ci[j] = 0.0f;
        for (int k = 0; k < K; ++k) {
            float a = A[(size_t)i * K + k];
            const float *bk = B + (size_t)k * N;
            for (int j = 0; j < N; ++j) ci[j] += a * bk[j];
        }
    }
}

__attribute__((aligned(64)))
void challenge_gemm(const float * restrict A, const float * restrict B, float * restrict C, int M, int N, int K) {
#if defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 64) | (N ^ 64) | (K ^ 64)) == 0, 1)) {
        for (int i = 4; i < 64; i += 4) compute_xi_4rows_k42(A + i * 64, xi64 + i);

        #pragma GCC unroll 1
        for (int jc = 0; jc < 64; jc += 16) {
            pack_first(A,B+jc,C+jc);
            const float *at = A + 256, *as = A + 298, *bp = Bp64, *xp = xi64 + 4;
            float *cp = C + 256 + jc;
            ptrdiff_t icnt = 15, gcnt = 0;
            __asm__ __volatile__ (
                ".p2align 5\n\t" "2:\n\t"
                "vmovaps   0(%[ne]), %%ymm8\n\t"  "vmovaps  32(%[ne]), %%ymm9\n\t"
                "vbroadcastss  0(%[xp]), %%ymm12\n\t" "vbroadcastss  4(%[xp]), %%ymm13\n\t"
                "vsubps %%ymm12, %%ymm8, %%ymm0\n\t" "vsubps %%ymm12, %%ymm9, %%ymm1\n\t"
                "vbroadcastss  8(%[xp]), %%ymm14\n\t"
                "vsubps %%ymm13, %%ymm8, %%ymm2\n\t" "vsubps %%ymm13, %%ymm9, %%ymm3\n\t"
                "vbroadcastss 12(%[xp]), %%ymm15\n\t"
                "vsubps %%ymm14, %%ymm8, %%ymm4\n\t" "vsubps %%ymm14, %%ymm9, %%ymm5\n\t"
                "vsubps %%ymm15, %%ymm8, %%ymm6\n\t" "vsubps %%ymm15, %%ymm9, %%ymm7\n\t"
                "movq $5, %[gcnt]\n\t"
                ".p2align 5\n\t" "1:\n\t"
                BOTH_64(0,0,0,64) BOTH_64(4,192,8,256)
                BOTH_64(8,384,16,448) BOTH_64(12,576,24,640)
                "addq $32,  %[at]\n\t" "addq $16,  %[as]\n\t" "addq $768, %[bp]\n\t"
                "decq %[gcnt]\n\t" "jnz 1b\n\t"
                BOTH_64(0,0,0,64) STD64_K(4, 192)
                "vmovups %%ymm0,   0(%[cp])\n\t" "vmovups %%ymm1,  32(%[cp])\n\t"
                "vmovups %%ymm2, 256(%[cp])\n\t" "vmovups %%ymm3, 288(%[cp])\n\t"
                "vmovups %%ymm4, 512(%[cp])\n\t" "vmovups %%ymm5, 544(%[cp])\n\t"
                "vmovups %%ymm6, 768(%[cp])\n\t" "vmovups %%ymm7, 800(%[cp])\n\t"
                "addq $864, %[at]\n\t" "addq $944, %[as]\n\t" "subq $3840, %[bp]\n\t"
                "addq $16,  %[xp]\n\t" "addq $1024, %[cp]\n\t"
                "decq %[icnt]\n\t" "jnz 2b\n\t"
                : [at] "+r"(at), [as] "+r"(as), [bp] "+r"(bp), [xp] "+r"(xp), [cp] "+r"(cp), [icnt] "+r"(icnt), [gcnt] "+r"(gcnt)
                : [ne] "r"(neg_eta64)
                : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
                  "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
            );
        }
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}
