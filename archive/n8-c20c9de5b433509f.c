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
static __attribute__((always_inline,unused)) inline void product_8(const float *a, int lda, const float *b, int ldb, float *c, int ldc) {
    for (int j = 0; j < 8; j += 8) {
        for (int i = 0; i < 8; i += 4) {
        const float *ap = a+i*lda, *bp = b+j;
        __asm__ volatile (
            "vmovups 0(%[b]), %%ymm4\n\t"
            "vbroadcastss 0(%[a]), %%ymm5\n\t"
            "vbroadcastss 32(%[a]), %%ymm6\n\t"
            "vbroadcastss 64(%[a]), %%ymm7\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm0\n\t"
            "vbroadcastss 96(%[a]), %%ymm5\n\t"
            "vmulps %%ymm4, %%ymm6, %%ymm1\n\t"
            "vmulps %%ymm4, %%ymm7, %%ymm2\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm3\n\t"
            "vmovups 32(%[b]), %%ymm4\n\t"
            "vbroadcastss 4(%[a]), %%ymm5\n\t"
            "vbroadcastss 36(%[a]), %%ymm6\n\t"
            "vbroadcastss 68(%[a]), %%ymm7\n\t"
            "vfmadd231ps %%ymm4, %%ymm5, %%ymm0\n\t"
            "vbroadcastss 100(%[a]), %%ymm5\n\t"
            "vfmadd231ps %%ymm4, %%ymm6, %%ymm1\n\t"
            "vfmadd231ps %%ymm4, %%ymm7, %%ymm2\n\t"
            "vfmadd231ps %%ymm4, %%ymm5, %%ymm3\n\t"
            "vmovups 64(%[b]), %%ymm4\n\t"
            "vbroadcastss 8(%[a]), %%ymm5\n\t"
            "vbroadcastss 40(%[a]), %%ymm6\n\t"
            "vbroadcastss 72(%[a]), %%ymm7\n\t"
            "vfmadd231ps %%ymm4, %%ymm5, %%ymm0\n\t"
            "vbroadcastss 104(%[a]), %%ymm5\n\t"
            "vfmadd231ps %%ymm4, %%ymm6, %%ymm1\n\t"
            "vfmadd231ps %%ymm4, %%ymm7, %%ymm2\n\t"
            "vfmadd231ps %%ymm4, %%ymm5, %%ymm3\n\t"
            "vmovups 96(%[b]), %%ymm4\n\t"
            "vbroadcastss 12(%[a]), %%ymm5\n\t"
            "vbroadcastss 44(%[a]), %%ymm6\n\t"
            "vbroadcastss 76(%[a]), %%ymm7\n\t"
            "vfmadd231ps %%ymm4, %%ymm5, %%ymm0\n\t"
            "vbroadcastss 108(%[a]), %%ymm5\n\t"
            "vfmadd231ps %%ymm4, %%ymm6, %%ymm1\n\t"
            "vfmadd231ps %%ymm4, %%ymm7, %%ymm2\n\t"
            "vfmadd231ps %%ymm4, %%ymm5, %%ymm3\n\t"
            "vmovups 128(%[b]), %%ymm4\n\t"
            "vbroadcastss 16(%[a]), %%ymm5\n\t"
            "vbroadcastss 48(%[a]), %%ymm6\n\t"
            "vbroadcastss 80(%[a]), %%ymm7\n\t"
            "vfmadd231ps %%ymm4, %%ymm5, %%ymm0\n\t"
            "vbroadcastss 112(%[a]), %%ymm5\n\t"
            "vfmadd231ps %%ymm4, %%ymm6, %%ymm1\n\t"
            "vfmadd231ps %%ymm4, %%ymm7, %%ymm2\n\t"
            "vfmadd231ps %%ymm4, %%ymm5, %%ymm3\n\t"
            "vmovups 160(%[b]), %%ymm4\n\t"
            "vbroadcastss 20(%[a]), %%ymm5\n\t"
            "vbroadcastss 52(%[a]), %%ymm6\n\t"
            "vbroadcastss 84(%[a]), %%ymm7\n\t"
            "vfmadd231ps %%ymm4, %%ymm5, %%ymm0\n\t"
            "vbroadcastss 116(%[a]), %%ymm5\n\t"
            "vfmadd231ps %%ymm4, %%ymm6, %%ymm1\n\t"
            "vfmadd231ps %%ymm4, %%ymm7, %%ymm2\n\t"
            "vfmadd231ps %%ymm4, %%ymm5, %%ymm3\n\t"
            "vmovups 192(%[b]), %%ymm4\n\t"
            "vbroadcastss 24(%[a]), %%ymm5\n\t"
            "vbroadcastss 56(%[a]), %%ymm6\n\t"
            "vbroadcastss 88(%[a]), %%ymm7\n\t"
            "vfmadd231ps %%ymm4, %%ymm5, %%ymm0\n\t"
            "vbroadcastss 120(%[a]), %%ymm5\n\t"
            "vfmadd231ps %%ymm4, %%ymm6, %%ymm1\n\t"
            "vfmadd231ps %%ymm4, %%ymm7, %%ymm2\n\t"
            "vfmadd231ps %%ymm4, %%ymm5, %%ymm3\n\t"
            "vmovups 224(%[b]), %%ymm4\n\t"
            "vbroadcastss 28(%[a]), %%ymm5\n\t"
            "vbroadcastss 60(%[a]), %%ymm6\n\t"
            "vbroadcastss 92(%[a]), %%ymm7\n\t"
            "vfmadd231ps %%ymm4, %%ymm5, %%ymm0\n\t"
            "vbroadcastss 124(%[a]), %%ymm5\n\t"
            "vfmadd231ps %%ymm4, %%ymm6, %%ymm1\n\t"
            "vfmadd231ps %%ymm4, %%ymm7, %%ymm2\n\t"
            "vfmadd231ps %%ymm4, %%ymm5, %%ymm3\n\t"
            "vmovups %%ymm0, 0(%[out])\n\t"
            "vmovups %%ymm1, 32(%[out])\n\t"
            "vmovups %%ymm2, 64(%[out])\n\t"
            "vmovups %%ymm3, 96(%[out])\n\t"
            : 
            : [a] "r" (ap), [b] "r" (bp), [out] "r" (c + i*ldc + j)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory");
        }
    }
}

void __attribute__((aligned(64))) challenge_gemm(const float *a, const float *b, float *c, int m, int n, int k) {
    if (__builtin_expect(m == 8 && n == 8 && k == 8, 1)) product_8(a,8,b,8,c,8);
    else rectangular(a,b,c,m,n,k);
}
