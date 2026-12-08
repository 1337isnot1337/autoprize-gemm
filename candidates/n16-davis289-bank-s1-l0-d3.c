/* 1337isnot1337, AutoPrize #289: https://autoprize.org/api/submission?id=289.
 * Retain both column halves of the initial B row in otherwise unused registers
 * over all four 4x16 row tiles. Seed A for the successor while its predecessor is still live. */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((cold,noinline)) void rectangular(const float *a, const float *b, float *c,
                                                       int m, int n, int k) {
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            float s = 0;
            for (int p = 0; p < k; ++p) s += a[(size_t)i*k+p] * b[(size_t)p*n+j];
            c[(size_t)i*n+j] = s;
        }
    }
}
#define REPEATING_TILE \
            "vmulps %%ymm12, %%ymm8, %%ymm6\n\t"\
            "vmulps %%ymm13, %%ymm8, %%ymm7\n\t"\
            "vbroadcastss 0(%[a]), %%ymm14\n\t"\
            "vmovups -64(%[b]), %%ymm10\n\t"\
            "vmovups -32(%[b]), %%ymm11\n\t"\
            "vmulps %%ymm12, %%ymm9, %%ymm0\n\t"\
            "vmulps %%ymm13, %%ymm9, %%ymm1\n\t"\
            "vbroadcastss -64(%[a]), %%ymm15\n\t"\
            "vmulps %%ymm12, %%ymm14, %%ymm4\n\t"\
            "vmulps %%ymm13, %%ymm14, %%ymm5\n\t"\
            "vbroadcastss 68(%[a]), %%ymm14\n\t"\
            "vmulps %%ymm12, %%ymm15, %%ymm2\n\t"\
            "vmulps %%ymm13, %%ymm15, %%ymm3\n\t"\
            "vbroadcastss -124(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
            "vbroadcastss 4(%[a]), %%ymm14\n\t"\
            "vmovups 0(%[b]), %%ymm8\n\t"\
            "vmovups 32(%[b]), %%ymm9\n\t"\
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
            "vbroadcastss -60(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
            "vbroadcastss 72(%[a]), %%ymm14\n\t"\
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
            "vbroadcastss -120(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
            "vbroadcastss 8(%[a]), %%ymm14\n\t"\
            "vmovups 64(%[b]), %%ymm10\n\t"\
            "vmovups 96(%[b]), %%ymm11\n\t"\
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
            "vbroadcastss -56(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
            "vbroadcastss 76(%[a]), %%ymm14\n\t"\
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
            "vbroadcastss -116(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
            "vbroadcastss 12(%[a]), %%ymm14\n\t"\
            "vmovups 128(%[b]), %%ymm8\n\t"\
            "vmovups 160(%[b]), %%ymm9\n\t"\
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
            "vbroadcastss -52(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
            "vbroadcastss 80(%[a]), %%ymm14\n\t"\
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
            "vbroadcastss -112(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
            "vbroadcastss 16(%[a]), %%ymm14\n\t"\
            "vmovups 192(%[b]), %%ymm10\n\t"\
            "vmovups 224(%[b]), %%ymm11\n\t"\
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
            "vbroadcastss -48(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
            "vbroadcastss 84(%[a]), %%ymm14\n\t"\
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
            "vbroadcastss -108(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
            "vbroadcastss 20(%[a]), %%ymm14\n\t"\
            "vmovups 256(%[b]), %%ymm8\n\t"\
            "vmovups 288(%[b]), %%ymm9\n\t"\
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
            "vbroadcastss -44(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
            "vbroadcastss 88(%[a]), %%ymm14\n\t"\
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
            "vbroadcastss -104(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
            "vbroadcastss 24(%[a]), %%ymm14\n\t"\
            "vmovups 320(%[b]), %%ymm10\n\t"\
            "vmovups 352(%[b]), %%ymm11\n\t"\
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
            "vbroadcastss -40(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
            "vbroadcastss 92(%[a]), %%ymm14\n\t"\
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
            "vbroadcastss -100(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
            "vbroadcastss 28(%[a]), %%ymm14\n\t"\
            "vmovups 384(%[b]), %%ymm8\n\t"\
            "vmovups 416(%[b]), %%ymm9\n\t"\
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
            "vbroadcastss -36(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
            "vbroadcastss 96(%[a]), %%ymm14\n\t"\
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
            "vbroadcastss -96(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
            "vbroadcastss 32(%[a]), %%ymm14\n\t"\
            "vmovups 448(%[b]), %%ymm10\n\t"\
            "vmovups 480(%[b]), %%ymm11\n\t"\
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
            "vbroadcastss -32(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
            "vbroadcastss 100(%[a]), %%ymm14\n\t"\
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
            "vbroadcastss -92(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
            "vbroadcastss 36(%[a]), %%ymm14\n\t"\
            "vmovups 512(%[b]), %%ymm8\n\t"\
            "vmovups 544(%[b]), %%ymm9\n\t"\
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
            "vbroadcastss -28(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
            "vbroadcastss 104(%[a]), %%ymm14\n\t"\
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
            "vbroadcastss -88(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
            "vbroadcastss 40(%[a]), %%ymm14\n\t"\
            "vmovups 576(%[b]), %%ymm10\n\t"\
            "vmovups 608(%[b]), %%ymm11\n\t"\
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
            "vbroadcastss -24(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
            "vbroadcastss 108(%[a]), %%ymm14\n\t"\
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
            "vbroadcastss -84(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
            "vbroadcastss 44(%[a]), %%ymm14\n\t"\
            "vmovups 640(%[b]), %%ymm8\n\t"\
            "vmovups 672(%[b]), %%ymm9\n\t"\
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
            "vbroadcastss -20(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
            "vbroadcastss 112(%[a]), %%ymm14\n\t"\
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
            "vbroadcastss -80(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
            "vbroadcastss 48(%[a]), %%ymm14\n\t"\
            "vmovups 704(%[b]), %%ymm10\n\t"\
            "vmovups 736(%[b]), %%ymm11\n\t"\
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
            "vbroadcastss -16(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
            "vbroadcastss 116(%[a]), %%ymm14\n\t"\
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
            "vbroadcastss -76(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
            "vbroadcastss 52(%[a]), %%ymm14\n\t"\
            "vmovups 768(%[b]), %%ymm8\n\t"\
            "vmovups 800(%[b]), %%ymm9\n\t"\
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
            "vbroadcastss -12(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
            "vbroadcastss 120(%[a]), %%ymm14\n\t"\
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
            "vbroadcastss -72(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
            "vbroadcastss 56(%[a]), %%ymm14\n\t"\
            "vmovups 832(%[b]), %%ymm10\n\t"\
            "vmovups 864(%[b]), %%ymm11\n\t"\
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
            "vbroadcastss -8(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
            "vbroadcastss 124(%[a]), %%ymm14\n\t"\
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
            "vbroadcastss -68(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
            "vbroadcastss 60(%[a]), %%ymm14\n\t"\
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
            "vbroadcastss -4(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
            "vbroadcastss 320(%[a]), %%ymm8\n\t"\
            "vbroadcastss 128(%[a]), %%ymm9\n\t"\
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
            "vmovups %%ymm6, 64(%[c])\n\t"\
            "vmovups %%ymm7, 96(%[c])\n\t"\
            "vmovups %%ymm0, -128(%[c])\n\t"\
            "vmovups %%ymm1, -96(%[c])\n\t"\
            "vmovups %%ymm4, 0(%[c])\n\t"\
            "vmovups %%ymm5, 32(%[c])\n\t"\
            "vmovups %%ymm2, -64(%[c])\n\t"\
            "vmovups %%ymm3, -32(%[c])\n\t"
#define FINAL_TILE \
            "vmulps %%ymm12, %%ymm8, %%ymm6\n\t"\
            "vmulps %%ymm13, %%ymm8, %%ymm7\n\t"\
            "vbroadcastss 0(%[a]), %%ymm14\n\t"\
            "vmovups -64(%[b]), %%ymm10\n\t"\
            "vmovups -32(%[b]), %%ymm11\n\t"\
            "vmulps %%ymm12, %%ymm9, %%ymm0\n\t"\
            "vmulps %%ymm13, %%ymm9, %%ymm1\n\t"\
            "vbroadcastss -64(%[a]), %%ymm15\n\t"\
            "vmulps %%ymm12, %%ymm14, %%ymm4\n\t"\
            "vmulps %%ymm13, %%ymm14, %%ymm5\n\t"\
            "vbroadcastss 68(%[a]), %%ymm14\n\t"\
            "vmulps %%ymm12, %%ymm15, %%ymm2\n\t"\
            "vmulps %%ymm13, %%ymm15, %%ymm3\n\t"\
            "vbroadcastss -124(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
            "vbroadcastss 4(%[a]), %%ymm14\n\t"\
            "vmovups 0(%[b]), %%ymm8\n\t"\
            "vmovups 32(%[b]), %%ymm9\n\t"\
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
            "vbroadcastss -60(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
            "vbroadcastss 72(%[a]), %%ymm14\n\t"\
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
            "vbroadcastss -120(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
            "vbroadcastss 8(%[a]), %%ymm14\n\t"\
            "vmovups 64(%[b]), %%ymm10\n\t"\
            "vmovups 96(%[b]), %%ymm11\n\t"\
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
            "vbroadcastss -56(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
            "vbroadcastss 76(%[a]), %%ymm14\n\t"\
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
            "vbroadcastss -116(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
            "vbroadcastss 12(%[a]), %%ymm14\n\t"\
            "vmovups 128(%[b]), %%ymm8\n\t"\
            "vmovups 160(%[b]), %%ymm9\n\t"\
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
            "vbroadcastss -52(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
            "vbroadcastss 80(%[a]), %%ymm14\n\t"\
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
            "vbroadcastss -112(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
            "vbroadcastss 16(%[a]), %%ymm14\n\t"\
            "vmovups 192(%[b]), %%ymm10\n\t"\
            "vmovups 224(%[b]), %%ymm11\n\t"\
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
            "vbroadcastss -48(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
            "vbroadcastss 84(%[a]), %%ymm14\n\t"\
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
            "vbroadcastss -108(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
            "vbroadcastss 20(%[a]), %%ymm14\n\t"\
            "vmovups 256(%[b]), %%ymm8\n\t"\
            "vmovups 288(%[b]), %%ymm9\n\t"\
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
            "vbroadcastss -44(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
            "vbroadcastss 88(%[a]), %%ymm14\n\t"\
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
            "vbroadcastss -104(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
            "vbroadcastss 24(%[a]), %%ymm14\n\t"\
            "vmovups 320(%[b]), %%ymm10\n\t"\
            "vmovups 352(%[b]), %%ymm11\n\t"\
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
            "vbroadcastss -40(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
            "vbroadcastss 92(%[a]), %%ymm14\n\t"\
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
            "vbroadcastss -100(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
            "vbroadcastss 28(%[a]), %%ymm14\n\t"\
            "vmovups 384(%[b]), %%ymm8\n\t"\
            "vmovups 416(%[b]), %%ymm9\n\t"\
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
            "vbroadcastss -36(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
            "vbroadcastss 96(%[a]), %%ymm14\n\t"\
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
            "vbroadcastss -96(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
            "vbroadcastss 32(%[a]), %%ymm14\n\t"\
            "vmovups 448(%[b]), %%ymm10\n\t"\
            "vmovups 480(%[b]), %%ymm11\n\t"\
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
            "vbroadcastss -32(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
            "vbroadcastss 100(%[a]), %%ymm14\n\t"\
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
            "vbroadcastss -92(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
            "vbroadcastss 36(%[a]), %%ymm14\n\t"\
            "vmovups 512(%[b]), %%ymm8\n\t"\
            "vmovups 544(%[b]), %%ymm9\n\t"\
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
            "vbroadcastss -28(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
            "vbroadcastss 104(%[a]), %%ymm14\n\t"\
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
            "vbroadcastss -88(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
            "vbroadcastss 40(%[a]), %%ymm14\n\t"\
            "vmovups 576(%[b]), %%ymm10\n\t"\
            "vmovups 608(%[b]), %%ymm11\n\t"\
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
            "vbroadcastss -24(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
            "vbroadcastss 108(%[a]), %%ymm14\n\t"\
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
            "vbroadcastss -84(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
            "vbroadcastss 44(%[a]), %%ymm14\n\t"\
            "vmovups 640(%[b]), %%ymm8\n\t"\
            "vmovups 672(%[b]), %%ymm9\n\t"\
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
            "vbroadcastss -20(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
            "vbroadcastss 112(%[a]), %%ymm14\n\t"\
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
            "vbroadcastss -80(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
            "vbroadcastss 48(%[a]), %%ymm14\n\t"\
            "vmovups 704(%[b]), %%ymm10\n\t"\
            "vmovups 736(%[b]), %%ymm11\n\t"\
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
            "vbroadcastss -16(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
            "vbroadcastss 116(%[a]), %%ymm14\n\t"\
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
            "vbroadcastss -76(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
            "vbroadcastss 52(%[a]), %%ymm14\n\t"\
            "vmovups 768(%[b]), %%ymm8\n\t"\
            "vmovups 800(%[b]), %%ymm9\n\t"\
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
            "vbroadcastss -12(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
            "vbroadcastss 120(%[a]), %%ymm14\n\t"\
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
            "vbroadcastss -72(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
            "vbroadcastss 56(%[a]), %%ymm14\n\t"\
            "vmovups 832(%[b]), %%ymm10\n\t"\
            "vmovups 864(%[b]), %%ymm11\n\t"\
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
            "vbroadcastss -8(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
            "vbroadcastss 124(%[a]), %%ymm14\n\t"\
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
            "vbroadcastss -68(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
            "vbroadcastss 60(%[a]), %%ymm14\n\t"\
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
            "vbroadcastss -4(%[a]), %%ymm15\n\t"\
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
            "vmovups %%ymm6, 64(%[c])\n\t"\
            "vmovups %%ymm7, 96(%[c])\n\t"\
            "vmovups %%ymm0, -128(%[c])\n\t"\
            "vmovups %%ymm1, -96(%[c])\n\t"\
            "vmovups %%ymm4, 0(%[c])\n\t"\
            "vmovups %%ymm5, 32(%[c])\n\t"\
            "vmovups %%ymm2, -64(%[c])\n\t"\
            "vmovups %%ymm3, -32(%[c])\n\t"

void __attribute__((aligned(64))) challenge_gemm(const float *a,const float *b,float *c,int m,int n,int k) {
    if(__builtin_expect((m^16)|(n^16)|(k^16),0)){rectangular(a,b,c,m,n,k);return;}
    size_t ap=(size_t)a+128, bp=(size_t)b+128, cp=(size_t)c+128;
    unsigned count;
    __asm__ volatile(
        "vmovups -128(%[b]), %%ymm12\n\t"
        "vmovups -96(%[b]), %%ymm13\n\t"
        "vbroadcastss 64(%[a]), %%ymm8\n\t"
        "vbroadcastss -128(%[a]), %%ymm9\n\t"
        "mov $3, %k[count]\n\t" ".p2align 5\n1:\n\t"
        REPEATING_TILE
        "add $256, %[a]\n\t" "add $256, %[c]\n\t"
        "dec %k[count]\n\t" "jnz 1b\n\t"
        FINAL_TILE
        : [a] "+&r"(ap), [c] "+&r"(cp), [count] "=&r"(count)
        : [b] "r"(bp)
        : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory");
}
#undef REPEATING_TILE
#undef FINAL_TILE
