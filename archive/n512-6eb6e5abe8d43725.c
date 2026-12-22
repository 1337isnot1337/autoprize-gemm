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
static __attribute__((noinline,unused)) void product_128(const float *a, int lda, const float *b, int ldb, float *c, int ldc) {
    _Alignas(64) float left[16384];
    _Alignas(64) float right[4096];
    for (int i = 0; i < 128; i += 2)
        for (int k = 0; k < 128; k += 8)
            for (int r = 0; r < 2; ++r)
                __builtin_memcpy(left+i*128+k*2+r*8, a+(i+r)*lda+k, 8*sizeof(float));
    for (int j = 0; j < 128; j += 32) {
        for (int k = 0; k < 128; ++k)
            __builtin_memcpy(right+k*32, b+k*ldb+j, 32*sizeof(float));
        for (int i = 0; i < 128; i += 2) {
        const float *ap = left+i*128, *bp = right;
        int count = 16;
        __asm__ volatile (
            "vxorps %%ymm0, %%ymm0, %%ymm0\n\t"
            "vxorps %%ymm1, %%ymm1, %%ymm1\n\t"
            "vxorps %%ymm2, %%ymm2, %%ymm2\n\t"
            "vxorps %%ymm3, %%ymm3, %%ymm3\n\t"
            "vxorps %%ymm4, %%ymm4, %%ymm4\n\t"
            "vxorps %%ymm5, %%ymm5, %%ymm5\n\t"
            "vxorps %%ymm6, %%ymm6, %%ymm6\n\t"
            "vxorps %%ymm7, %%ymm7, %%ymm7\n\t"
            ".p2align 5\n1:\n\t"
            "vmovups 0(%[b]), %%ymm8\n\t"
            "vmovups 32(%[b]), %%ymm9\n\t"
            "vmovups 64(%[b]), %%ymm10\n\t"
            "vmovups 96(%[b]), %%ymm11\n\t"
            "vbroadcastss 0(%[a]), %%ymm12\n\t"
            "vbroadcastss 32(%[a]), %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
            "vfmadd231ps %%ymm10, %%ymm12, %%ymm2\n\t"
            "vfmadd231ps %%ymm11, %%ymm12, %%ymm3\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm5\n\t"
            "vfmadd231ps %%ymm10, %%ymm13, %%ymm6\n\t"
            "vfmadd231ps %%ymm11, %%ymm13, %%ymm7\n\t"
            "vmovups 128(%[b]), %%ymm8\n\t"
            "vmovups 160(%[b]), %%ymm9\n\t"
            "vmovups 192(%[b]), %%ymm10\n\t"
            "vmovups 224(%[b]), %%ymm11\n\t"
            "vbroadcastss 4(%[a]), %%ymm12\n\t"
            "vbroadcastss 36(%[a]), %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
            "vfmadd231ps %%ymm10, %%ymm12, %%ymm2\n\t"
            "vfmadd231ps %%ymm11, %%ymm12, %%ymm3\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm5\n\t"
            "vfmadd231ps %%ymm10, %%ymm13, %%ymm6\n\t"
            "vfmadd231ps %%ymm11, %%ymm13, %%ymm7\n\t"
            "vmovups 256(%[b]), %%ymm8\n\t"
            "vmovups 288(%[b]), %%ymm9\n\t"
            "vmovups 320(%[b]), %%ymm10\n\t"
            "vmovups 352(%[b]), %%ymm11\n\t"
            "vbroadcastss 8(%[a]), %%ymm12\n\t"
            "vbroadcastss 40(%[a]), %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
            "vfmadd231ps %%ymm10, %%ymm12, %%ymm2\n\t"
            "vfmadd231ps %%ymm11, %%ymm12, %%ymm3\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm5\n\t"
            "vfmadd231ps %%ymm10, %%ymm13, %%ymm6\n\t"
            "vfmadd231ps %%ymm11, %%ymm13, %%ymm7\n\t"
            "vmovups 384(%[b]), %%ymm8\n\t"
            "vmovups 416(%[b]), %%ymm9\n\t"
            "vmovups 448(%[b]), %%ymm10\n\t"
            "vmovups 480(%[b]), %%ymm11\n\t"
            "vbroadcastss 12(%[a]), %%ymm12\n\t"
            "vbroadcastss 44(%[a]), %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
            "vfmadd231ps %%ymm10, %%ymm12, %%ymm2\n\t"
            "vfmadd231ps %%ymm11, %%ymm12, %%ymm3\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm5\n\t"
            "vfmadd231ps %%ymm10, %%ymm13, %%ymm6\n\t"
            "vfmadd231ps %%ymm11, %%ymm13, %%ymm7\n\t"
            "vmovups 512(%[b]), %%ymm8\n\t"
            "vmovups 544(%[b]), %%ymm9\n\t"
            "vmovups 576(%[b]), %%ymm10\n\t"
            "vmovups 608(%[b]), %%ymm11\n\t"
            "vbroadcastss 16(%[a]), %%ymm12\n\t"
            "vbroadcastss 48(%[a]), %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
            "vfmadd231ps %%ymm10, %%ymm12, %%ymm2\n\t"
            "vfmadd231ps %%ymm11, %%ymm12, %%ymm3\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm5\n\t"
            "vfmadd231ps %%ymm10, %%ymm13, %%ymm6\n\t"
            "vfmadd231ps %%ymm11, %%ymm13, %%ymm7\n\t"
            "vmovups 640(%[b]), %%ymm8\n\t"
            "vmovups 672(%[b]), %%ymm9\n\t"
            "vmovups 704(%[b]), %%ymm10\n\t"
            "vmovups 736(%[b]), %%ymm11\n\t"
            "vbroadcastss 20(%[a]), %%ymm12\n\t"
            "vbroadcastss 52(%[a]), %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
            "vfmadd231ps %%ymm10, %%ymm12, %%ymm2\n\t"
            "vfmadd231ps %%ymm11, %%ymm12, %%ymm3\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm5\n\t"
            "vfmadd231ps %%ymm10, %%ymm13, %%ymm6\n\t"
            "vfmadd231ps %%ymm11, %%ymm13, %%ymm7\n\t"
            "vmovups 768(%[b]), %%ymm8\n\t"
            "vmovups 800(%[b]), %%ymm9\n\t"
            "vmovups 832(%[b]), %%ymm10\n\t"
            "vmovups 864(%[b]), %%ymm11\n\t"
            "vbroadcastss 24(%[a]), %%ymm12\n\t"
            "vbroadcastss 56(%[a]), %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
            "vfmadd231ps %%ymm10, %%ymm12, %%ymm2\n\t"
            "vfmadd231ps %%ymm11, %%ymm12, %%ymm3\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm5\n\t"
            "vfmadd231ps %%ymm10, %%ymm13, %%ymm6\n\t"
            "vfmadd231ps %%ymm11, %%ymm13, %%ymm7\n\t"
            "vmovups 896(%[b]), %%ymm8\n\t"
            "vmovups 928(%[b]), %%ymm9\n\t"
            "vmovups 960(%[b]), %%ymm10\n\t"
            "vmovups 992(%[b]), %%ymm11\n\t"
            "vbroadcastss 28(%[a]), %%ymm12\n\t"
            "vbroadcastss 60(%[a]), %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
            "vfmadd231ps %%ymm10, %%ymm12, %%ymm2\n\t"
            "vfmadd231ps %%ymm11, %%ymm12, %%ymm3\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm5\n\t"
            "vfmadd231ps %%ymm10, %%ymm13, %%ymm6\n\t"
            "vfmadd231ps %%ymm11, %%ymm13, %%ymm7\n\t"
            "add $64, %[a]\n\t"
            "add $1024, %[b]\n\t"
            "dec %k[count]\n\t"
            "jnz 1b\n\t"
            "vmovups %%ymm0, 0(%[c0])\n\t"
            "vmovups %%ymm1, 32(%[c0])\n\t"
            "vmovups %%ymm2, 64(%[c0])\n\t"
            "vmovups %%ymm3, 96(%[c0])\n\t"
            "vmovups %%ymm4, 0(%[c1])\n\t"
            "vmovups %%ymm5, 32(%[c1])\n\t"
            "vmovups %%ymm6, 64(%[c1])\n\t"
            "vmovups %%ymm7, 96(%[c1])\n\t"
            : [a] "+&r" (ap), [b] "+&r" (bp), [count] "+&r" (count)
            : [c0] "r" (c + (size_t)(i+0)*ldc + j), [c1] "r" (c + (size_t)(i+1)*ldc + j)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory");
        }
    }
}

static __attribute__((noinline)) void product_256(const float *a, int lda, const float *b, int ldb, float *c, int ldc) {
    enum { h = 128 };
    _Alignas(64) float x[h*h], y[h*h], z[h*h];
    const float *a12=a+h, *a21=a+h*lda, *a22=a21+h;
    const float *b12=b+h, *b21=b+h*ldb, *b22=b21+h;
    float *c12=c+h, *c21=c+h*ldc, *c22=c21+h;
    product_128(a,lda,b,ldb,c,ldc);
    for(int i=0;i<h;++i) for(int j=0;j<h;++j) {
        x[i*h+j]=a[i*lda+j]-a21[i*lda+j];
        y[i*h+j]=b22[i*ldb+j]-b12[i*ldb+j];
    }
    product_128(x,h,y,h,c21,ldc);
    for(int i=0;i<h;++i) for(int j=0;j<h;++j) {
        x[i*h+j]=a21[i*lda+j]+a22[i*lda+j];
        y[i*h+j]=b12[i*ldb+j]-b[i*ldb+j];
    }
    product_128(x,h,y,h,c22,ldc);
    for(int i=0;i<h;++i) for(int j=0;j<h;++j) {
        x[i*h+j]-=a[i*lda+j];
        y[i*h+j]=b22[i*ldb+j]-y[i*h+j];
    }
    product_128(x,h,y,h,c12,ldc);
    for(int i=0;i<h;++i) for(int j=0;j<h;++j) {
        x[i*h+j]=a12[i*lda+j]-x[i*h+j];
        y[i*h+j]-=b21[i*ldb+j];
    }
    product_128(x,h,b22,ldb,z,h);
    for(int i=0;i<h;++i) for(int j=0;j<h;++j) {
        int ij=i*ldc+j;
        float u2=c[ij]+c12[ij];
        c21[ij]+=u2;
        c12[ij]=(u2+c22[ij])+z[i*h+j];
        c22[ij]+=c21[ij];
    }
    product_128(a22,lda,y,h,z,h);
    for(int i=0;i<h;++i) for(int j=0;j<h;++j) c21[i*ldc+j]-=z[i*h+j];
    product_128(a12,lda,b21,ldb,z,h);
    for(int i=0;i<h;++i) for(int j=0;j<h;++j) c[i*ldc+j]+=z[i*h+j];
}

static __attribute__((noinline)) void product_512(const float *a, int lda, const float *b, int ldb, float *c, int ldc) {
    enum { h = 256 };
    _Alignas(64) float x[h*h], y[h*h], z[h*h];
    const float *a12=a+h, *a21=a+h*lda, *a22=a21+h;
    const float *b12=b+h, *b21=b+h*ldb, *b22=b21+h;
    float *c12=c+h, *c21=c+h*ldc, *c22=c21+h;
    product_256(a,lda,b,ldb,c,ldc);
    for(int i=0;i<h;++i) for(int j=0;j<h;++j) {
        x[i*h+j]=a[i*lda+j]-a21[i*lda+j];
        y[i*h+j]=b22[i*ldb+j]-b12[i*ldb+j];
    }
    product_256(x,h,y,h,c21,ldc);
    for(int i=0;i<h;++i) for(int j=0;j<h;++j) {
        x[i*h+j]=a21[i*lda+j]+a22[i*lda+j];
        y[i*h+j]=b12[i*ldb+j]-b[i*ldb+j];
    }
    product_256(x,h,y,h,c22,ldc);
    for(int i=0;i<h;++i) for(int j=0;j<h;++j) {
        x[i*h+j]-=a[i*lda+j];
        y[i*h+j]=b22[i*ldb+j]-y[i*h+j];
    }
    product_256(x,h,y,h,c12,ldc);
    for(int i=0;i<h;++i) for(int j=0;j<h;++j) {
        x[i*h+j]=a12[i*lda+j]-x[i*h+j];
        y[i*h+j]-=b21[i*ldb+j];
    }
    product_256(x,h,b22,ldb,z,h);
    for(int i=0;i<h;++i) for(int j=0;j<h;++j) {
        int ij=i*ldc+j;
        float u2=c[ij]+c12[ij];
        c21[ij]+=u2;
        c12[ij]=(u2+c22[ij])+z[i*h+j];
        c22[ij]+=c21[ij];
    }
    product_256(a22,lda,y,h,z,h);
    for(int i=0;i<h;++i) for(int j=0;j<h;++j) c21[i*ldc+j]-=z[i*h+j];
    product_256(a12,lda,b21,ldb,z,h);
    for(int i=0;i<h;++i) for(int j=0;j<h;++j) c[i*ldc+j]+=z[i*h+j];
}

void __attribute__((aligned(64))) challenge_gemm(const float *a, const float *b, float *c, int m, int n, int k) {
    if (__builtin_expect(m == 512 && n == 512 && k == 512, 1)) product_512(a,512,b,512,c,512);
    else rectangular(a,b,c,m,n,k);
}
