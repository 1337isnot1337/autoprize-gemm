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

enum { D=128, P=40, T=40, S=48 };
static inline float horizontal(__m256 a) {
    __m128 x=_mm_add_ps(_mm256_castps256_ps128(a),_mm256_extractf128_ps(a,1));
    x=_mm_add_ps(x,_mm_movehl_ps(x,x));
    return _mm_cvtss_f32(_mm_add_ss(x,_mm_shuffle_ps(x,x,0x55)));
}
static __attribute__((noinline)) void panel_gemm(const float *restrict a,const float *restrict b,float *restrict c) {
    _Alignas(64) float row_product[D], packed[D*16], col_product[16];
    for(int r=0;r<D;r++) {
        const float *x=a+r*D;
        __m256 sum=_mm256_setzero_ps();
        for(int t=0;t<(P&~7);t+=8) sum=_mm256_fmadd_ps(_mm256_loadu_ps(x+t),_mm256_loadu_ps(x+P+t),sum);
        float f=horizontal(sum);
        for(int t=P&~7;t<P;++t) f+=x[t]*x[t+P];
        row_product[r]=f;
    }
    for(int j=0;j<D;j+=16) {
        __m256 x0=_mm256_setzero_ps(), x1=_mm256_setzero_ps();
        float *write=packed;
        for(int t=0;t<P;++t) {
            const float *a0=b+t*D+j,*a1=a0+P*D;
            __m256 u0=_mm256_loadu_ps(a0),u1=_mm256_loadu_ps(a0+8);
            __m256 v0=_mm256_loadu_ps(a1),v1=_mm256_loadu_ps(a1+8);
            x0=_mm256_fmadd_ps(u0,v0,x0);x1=_mm256_fmadd_ps(u1,v1,x1);
            _mm256_storeu_ps(write,u0); _mm256_storeu_ps(write+8,u1);
            _mm256_storeu_ps(write+16,v0); _mm256_storeu_ps(write+24,v1);
            write+=32;
            if(t<T) {
                __builtin_memcpy(write,b+(2*P+t)*D+j,16*sizeof(float));
                write+=16;
            }
        }
        for(int t=T;t<S;++t) {
            __builtin_memcpy(write,b+(2*P+t)*D+j,16*sizeof(float));
            write+=16;
        }
        _mm256_store_ps(col_product,x0);_mm256_store_ps(col_product+8,x1);
        for(int i=0;i<D;i+=4) {
            const float *ap=a+i*D,*bp=packed;unsigned cnt;
            __asm__ volatile(
            "vxorps %%ymm0, %%ymm0, %%ymm0\n\t"
            "vxorps %%ymm1, %%ymm1, %%ymm1\n\t"
            "vxorps %%ymm2, %%ymm2, %%ymm2\n\t"
            "vxorps %%ymm3, %%ymm3, %%ymm3\n\t"
            "vxorps %%ymm4, %%ymm4, %%ymm4\n\t"
            "vxorps %%ymm5, %%ymm5, %%ymm5\n\t"
            "vxorps %%ymm6, %%ymm6, %%ymm6\n\t"
            "vxorps %%ymm7, %%ymm7, %%ymm7\n\t"
            "mov $10, %k[cnt]\n\t"
            ".p2align 5\n\t"
            "1:\n\t"
            "vmovaps 128(%[b]), %%ymm8\n\t"
            "vmovaps 160(%[b]), %%ymm9\n\t"
            "vbroadcastss 320(%[a]), %%ymm10\n\t"
            "vbroadcastss 832(%[a]), %%ymm11\n\t"
            "vbroadcastss 1344(%[a]), %%ymm12\n\t"
            "vbroadcastss 1856(%[a]), %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm10, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm10, %%ymm1\n\t"
            "vfmadd231ps %%ymm8, %%ymm11, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm11, %%ymm3\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm5\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm7\n\t"
            "vmovaps 0(%[b]), %%ymm8\n\t"
            "vmovaps 32(%[b]), %%ymm9\n\t"
            "vmovaps 64(%[b]), %%ymm10\n\t"
            "vmovaps 96(%[b]), %%ymm11\n\t"
            "vbroadcastss 0(%[a]), %%ymm12\n\t"
            "vbroadcastss 160(%[a]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm12, %%ymm13, %%ymm1\n\t"
            "vbroadcastss 512(%[a]), %%ymm12\n\t"
            "vbroadcastss 672(%[a]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm12, %%ymm13, %%ymm3\n\t"
            "vbroadcastss 1024(%[a]), %%ymm12\n\t"
            "vbroadcastss 1184(%[a]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm4\n\t"
            "vfmadd231ps %%ymm12, %%ymm13, %%ymm5\n\t"
            "vbroadcastss 1536(%[a]), %%ymm12\n\t"
            "vbroadcastss 1696(%[a]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm6\n\t"
            "vfmadd231ps %%ymm12, %%ymm13, %%ymm7\n\t"
            "vmovaps 320(%[b]), %%ymm8\n\t"
            "vmovaps 352(%[b]), %%ymm9\n\t"
            "vbroadcastss 324(%[a]), %%ymm10\n\t"
            "vbroadcastss 836(%[a]), %%ymm11\n\t"
            "vbroadcastss 1348(%[a]), %%ymm12\n\t"
            "vbroadcastss 1860(%[a]), %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm10, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm10, %%ymm1\n\t"
            "vfmadd231ps %%ymm8, %%ymm11, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm11, %%ymm3\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm5\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm7\n\t"
            "vmovaps 192(%[b]), %%ymm8\n\t"
            "vmovaps 224(%[b]), %%ymm9\n\t"
            "vmovaps 256(%[b]), %%ymm10\n\t"
            "vmovaps 288(%[b]), %%ymm11\n\t"
            "vbroadcastss 4(%[a]), %%ymm12\n\t"
            "vbroadcastss 164(%[a]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm12, %%ymm13, %%ymm1\n\t"
            "vbroadcastss 516(%[a]), %%ymm12\n\t"
            "vbroadcastss 676(%[a]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm12, %%ymm13, %%ymm3\n\t"
            "vbroadcastss 1028(%[a]), %%ymm12\n\t"
            "vbroadcastss 1188(%[a]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm4\n\t"
            "vfmadd231ps %%ymm12, %%ymm13, %%ymm5\n\t"
            "vbroadcastss 1540(%[a]), %%ymm12\n\t"
            "vbroadcastss 1700(%[a]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm6\n\t"
            "vfmadd231ps %%ymm12, %%ymm13, %%ymm7\n\t"
            "vmovaps 512(%[b]), %%ymm8\n\t"
            "vmovaps 544(%[b]), %%ymm9\n\t"
            "vbroadcastss 328(%[a]), %%ymm10\n\t"
            "vbroadcastss 840(%[a]), %%ymm11\n\t"
            "vbroadcastss 1352(%[a]), %%ymm12\n\t"
            "vbroadcastss 1864(%[a]), %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm10, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm10, %%ymm1\n\t"
            "vfmadd231ps %%ymm8, %%ymm11, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm11, %%ymm3\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm5\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm7\n\t"
            "vmovaps 384(%[b]), %%ymm8\n\t"
            "vmovaps 416(%[b]), %%ymm9\n\t"
            "vmovaps 448(%[b]), %%ymm10\n\t"
            "vmovaps 480(%[b]), %%ymm11\n\t"
            "vbroadcastss 8(%[a]), %%ymm12\n\t"
            "vbroadcastss 168(%[a]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm12, %%ymm13, %%ymm1\n\t"
            "vbroadcastss 520(%[a]), %%ymm12\n\t"
            "vbroadcastss 680(%[a]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm12, %%ymm13, %%ymm3\n\t"
            "vbroadcastss 1032(%[a]), %%ymm12\n\t"
            "vbroadcastss 1192(%[a]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm4\n\t"
            "vfmadd231ps %%ymm12, %%ymm13, %%ymm5\n\t"
            "vbroadcastss 1544(%[a]), %%ymm12\n\t"
            "vbroadcastss 1704(%[a]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm6\n\t"
            "vfmadd231ps %%ymm12, %%ymm13, %%ymm7\n\t"
            "vmovaps 704(%[b]), %%ymm8\n\t"
            "vmovaps 736(%[b]), %%ymm9\n\t"
            "vbroadcastss 332(%[a]), %%ymm10\n\t"
            "vbroadcastss 844(%[a]), %%ymm11\n\t"
            "vbroadcastss 1356(%[a]), %%ymm12\n\t"
            "vbroadcastss 1868(%[a]), %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm10, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm10, %%ymm1\n\t"
            "vfmadd231ps %%ymm8, %%ymm11, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm11, %%ymm3\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm5\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm7\n\t"
            "vmovaps 576(%[b]), %%ymm8\n\t"
            "vmovaps 608(%[b]), %%ymm9\n\t"
            "vmovaps 640(%[b]), %%ymm10\n\t"
            "vmovaps 672(%[b]), %%ymm11\n\t"
            "vbroadcastss 12(%[a]), %%ymm12\n\t"
            "vbroadcastss 172(%[a]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm12, %%ymm13, %%ymm1\n\t"
            "vbroadcastss 524(%[a]), %%ymm12\n\t"
            "vbroadcastss 684(%[a]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm12, %%ymm13, %%ymm3\n\t"
            "vbroadcastss 1036(%[a]), %%ymm12\n\t"
            "vbroadcastss 1196(%[a]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm4\n\t"
            "vfmadd231ps %%ymm12, %%ymm13, %%ymm5\n\t"
            "vbroadcastss 1548(%[a]), %%ymm12\n\t"
            "vbroadcastss 1708(%[a]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm6\n\t"
            "vfmadd231ps %%ymm12, %%ymm13, %%ymm7\n\t"
            "addq $16, %[a]\n\t"
            "addq $768, %[b]\n\t"
            "dec %k[cnt]\n\t"
            "jne 1b\n\t"
            "mov $8, %k[cnt]\n\t"
            ".p2align 5\n\t"
            "1:\n\t"
            "vmovaps 0(%[b]), %%ymm8\n\t"
            "vmovaps 32(%[b]), %%ymm9\n\t"
            "vbroadcastss 320(%[a]), %%ymm10\n\t"
            "vbroadcastss 832(%[a]), %%ymm11\n\t"
            "vbroadcastss 1344(%[a]), %%ymm12\n\t"
            "vbroadcastss 1856(%[a]), %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm10, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm10, %%ymm1\n\t"
            "vfmadd231ps %%ymm8, %%ymm11, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm11, %%ymm3\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm5\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm7\n\t"
            "addq $4, %[a]\n\t"
            "addq $64, %[b]\n\t"
            "dec %k[cnt]\n\t"
            "jne 1b\n\t"
            "vmovaps 0(%[col]), %%ymm8\n\t"
            "vmovaps 32(%[col]), %%ymm9\n\t"
            "vbroadcastss 0(%[row]), %%ymm10\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm11\n\t"
            "vsubps %%ymm11, %%ymm0, %%ymm0\n\t"
            "vmovups %%ymm0, 0(%[c])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vsubps %%ymm11, %%ymm1, %%ymm1\n\t"
            "vmovups %%ymm1, 32(%[c])\n\t"
            "vbroadcastss 4(%[row]), %%ymm10\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm11\n\t"
            "vsubps %%ymm11, %%ymm2, %%ymm2\n\t"
            "vmovups %%ymm2, 512(%[c])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vsubps %%ymm11, %%ymm3, %%ymm3\n\t"
            "vmovups %%ymm3, 544(%[c])\n\t"
            "vbroadcastss 8(%[row]), %%ymm10\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm11\n\t"
            "vsubps %%ymm11, %%ymm4, %%ymm4\n\t"
            "vmovups %%ymm4, 1024(%[c])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vsubps %%ymm11, %%ymm5, %%ymm5\n\t"
            "vmovups %%ymm5, 1056(%[c])\n\t"
            "vbroadcastss 12(%[row]), %%ymm10\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm11\n\t"
            "vsubps %%ymm11, %%ymm6, %%ymm6\n\t"
            "vmovups %%ymm6, 1536(%[c])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vsubps %%ymm11, %%ymm7, %%ymm7\n\t"
            "vmovups %%ymm7, 1568(%[c])\n\t"
              : [a] "+&r"(ap), [b] "+&r"(bp), [cnt] "=&r"(cnt)
              : [c] "r"(c+i*D+j),[row] "r"(row_product+i),[col] "r"(col_product)
              : "cc","memory","ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15");
        }
    }
}

static __attribute__((noinline)) void mul_256(const float *restrict a, const float *restrict b, float *restrict c) {
    enum { z=16384 };
    _Alignas(64) float x[z],y[z],p[z];
    const float *a12=a+z, *a21=a+2*z, *a22=a+3*z;
    const float *b12=b+z, *b21=b+2*z, *b22=b+3*z;
    float *c12=c+z,*c21=c+2*z,*c22=c+3*z;
    panel_gemm(a,b,c);
    for(int i=0;i<z;++i) { x[i]=a[i]-a21[i]; y[i]=b22[i]-b12[i]; }
    panel_gemm(x,y,c21);
    for(int i=0;i<z;++i) { x[i]=a21[i]+a22[i]; y[i]=b12[i]-b[i]; }
    panel_gemm(x,y,c22);
    for(int i=0;i<z;++i) { x[i]-=a[i]; y[i]=b22[i]-y[i]; }
    panel_gemm(x,y,c12);
    for(int i=0;i<z;++i) { x[i]=a12[i]-x[i]; y[i]-=b21[i]; }
    panel_gemm(x,b22,p);
    for(int i=0;i<z;++i) { float u2=c[i]+c12[i]; c21[i]+=u2; c12[i]=(u2+c22[i])+p[i]; c22[i]+=c21[i]; }
    panel_gemm(a22,y,p);
    for(int i=0;i<z;++i) c21[i]-=p[i];
    panel_gemm(a12,b21,p);
    for(int i=0;i<z;++i) c[i]+=p[i];
}

static __attribute__((noinline)) void mul_512(const float *restrict a, const float *restrict b, float *restrict c) {
    enum { z=65536 };
    _Alignas(64) float x[z],y[z],p[z];
    const float *a12=a+z, *a21=a+2*z, *a22=a+3*z;
    const float *b12=b+z, *b21=b+2*z, *b22=b+3*z;
    float *c12=c+z,*c21=c+2*z,*c22=c+3*z;
    mul_256(a,b,c);
    for(int i=0;i<z;++i) { x[i]=a[i]-a21[i]; y[i]=b22[i]-b12[i]; }
    mul_256(x,y,c21);
    for(int i=0;i<z;++i) { x[i]=a21[i]+a22[i]; y[i]=b12[i]-b[i]; }
    mul_256(x,y,c22);
    for(int i=0;i<z;++i) { x[i]-=a[i]; y[i]=b22[i]-y[i]; }
    mul_256(x,y,c12);
    for(int i=0;i<z;++i) { x[i]=a12[i]-x[i]; y[i]-=b21[i]; }
    mul_256(x,b22,p);
    for(int i=0;i<z;++i) { float u2=c[i]+c12[i]; c21[i]+=u2; c12[i]=(u2+c22[i])+p[i]; c22[i]+=c21[i]; }
    mul_256(a22,y,p);
    for(int i=0;i<z;++i) c21[i]-=p[i];
    mul_256(a12,b21,p);
    for(int i=0;i<z;++i) c[i]+=p[i];
}
static inline void packa_128(const float *s,float *d) {
for(int i=0;i<128;++i) __builtin_memcpy(d+i*128,s+i*512,128*sizeof(float));
}
static inline void packb_128(const float *s,float *d) {
for(int i=0;i<128;++i) __builtin_memcpy(d+i*128,s+i*512,128*sizeof(float));
}
static inline void unpack_128(const float *s,float *d) {
for(int i=0;i<128;++i) __builtin_memcpy(d+i*512,s+i*128,128*sizeof(float));
}
static inline void packa_256(const float *s,float *d) {
 packa_128(s+0,d+0);
 packa_128(s+128,d+16384);
 packa_128(s+65536,d+32768);
 packa_128(s+65664,d+49152);
}
static inline void packb_256(const float *s,float *d) {
 packb_128(s+0,d+0);
 packb_128(s+128,d+16384);
 packb_128(s+65536,d+32768);
 packb_128(s+65664,d+49152);
}
static inline void unpack_256(const float *s,float *d) {
 unpack_128(s+0,d+0);
 unpack_128(s+16384,d+128);
 unpack_128(s+32768,d+65536);
 unpack_128(s+49152,d+65664);
}
static inline void packa_512(const float *s,float *d) {
 packa_256(s+0,d+0);
 packa_256(s+256,d+65536);
 packa_256(s+131072,d+131072);
 packa_256(s+131328,d+196608);
}
static inline void packb_512(const float *s,float *d) {
 packb_256(s+0,d+0);
 packb_256(s+256,d+65536);
 packb_256(s+131072,d+131072);
 packb_256(s+131328,d+196608);
}
static inline void unpack_512(const float *s,float *d) {
 unpack_256(s+0,d+0);
 unpack_256(s+65536,d+256);
 unpack_256(s+131072,d+131072);
 unpack_256(s+196608,d+131328);
}

void challenge_gemm(const float *restrict a,const float *restrict b,float *restrict c,int m,int n,int k){
    if(__builtin_expect(m!=512||n!=512||k!=512,0)){rectangular(a,b,c,m,n,k);return;}
    static _Thread_local _Alignas(64) float A[262144+16],B[262144+16],C[262144];
    packa_512(a,A); packb_512(b,B); mul_512(A,B,C); unpack_512(C,c);
}
