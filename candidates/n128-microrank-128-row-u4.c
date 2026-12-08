/* Cinna Davis. Each tile holds two independent instances of all seven Strassen intermediates in AVX2 registers through the full depth. Reconstruct four output quadrants directly at the tile store. */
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

enum {N=128,H=64,W=1,R=2};
static __attribute__((noinline)) void transform_a(const float *src,float *dst){
    for(int r=0;r<H;++r)for(int k=0;k<H;k+=8){
       const float *p=src+r*N+k;
       __m256 a=_mm256_loadu_ps(p),b=_mm256_loadu_ps(p+H),c=_mm256_loadu_ps(p+H*N),d=_mm256_loadu_ps(p+H*N+H);
       _mm256_store_ps(dst+(r*7+0)*H+k,_mm256_add_ps(a,d));
       _mm256_store_ps(dst+(r*7+1)*H+k,_mm256_add_ps(c,d));
       _mm256_store_ps(dst+(r*7+2)*H+k,a);
       _mm256_store_ps(dst+(r*7+3)*H+k,d);
       _mm256_store_ps(dst+(r*7+4)*H+k,_mm256_add_ps(a,b));
       _mm256_store_ps(dst+(r*7+5)*H+k,_mm256_sub_ps(c,a));
       _mm256_store_ps(dst+(r*7+6)*H+k,_mm256_sub_ps(b,d));
    }
}
static __attribute__((noinline)) void transform_b(const float *src,float *dst){
    for(int k=0;k<H;++k)for(int j=0;j<W;++j){
       const float *p=src+k*N+8*j;
       __m256 e=_mm256_loadu_ps(p),f=_mm256_loadu_ps(p+H),g=_mm256_loadu_ps(p+H*N),h=_mm256_loadu_ps(p+H*N+H);
       _mm256_store_ps(dst+(k*7*W+0*W+j)*8,_mm256_add_ps(e,h));
       _mm256_store_ps(dst+(k*7*W+1*W+j)*8,e);
       _mm256_store_ps(dst+(k*7*W+2*W+j)*8,_mm256_sub_ps(f,h));
       _mm256_store_ps(dst+(k*7*W+3*W+j)*8,_mm256_sub_ps(g,e));
       _mm256_store_ps(dst+(k*7*W+4*W+j)*8,h);
       _mm256_store_ps(dst+(k*7*W+5*W+j)*8,_mm256_add_ps(e,f));
       _mm256_store_ps(dst+(k*7*W+6*W+j)*8,_mm256_add_ps(g,h));
    }
}
static __attribute__((noinline)) void contract(const float *a,const float *b,float *c){
    for(int r=0;r<H;r+=R){
      const float *ap=a+r*7*H,*bp=b;ptrdiff_t turns=H/4;
     register __m256 p0 asm("ymm0");
     register __m256 p1 asm("ymm1");
     register __m256 p2 asm("ymm2");
     register __m256 p3 asm("ymm3");
     register __m256 p4 asm("ymm4");
     register __m256 p5 asm("ymm5");
     register __m256 p6 asm("ymm6");
     register __m256 p7 asm("ymm7");
     register __m256 p8 asm("ymm8");
     register __m256 p9 asm("ymm9");
     register __m256 p10 asm("ymm10");
     register __m256 p11 asm("ymm11");
     register __m256 p12 asm("ymm12");
     register __m256 p13 asm("ymm13");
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
        "vxorps %%ymm10, %%ymm10, %%ymm10\n\t"
        "vxorps %%ymm11, %%ymm11, %%ymm11\n\t"
        "vxorps %%ymm12, %%ymm12, %%ymm12\n\t"
        "vxorps %%ymm13, %%ymm13, %%ymm13\n\t"
        ".p2align 5\n\t"
        "1:\n\t"
        "vmovaps 0(%[bp]), %%ymm15\n\t"
        "vbroadcastss 0(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
        "vbroadcastss 1792(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm7\n\t"
        "vmovaps 32(%[bp]), %%ymm15\n\t"
        "vbroadcastss 256(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 2048(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm8\n\t"
        "vmovaps 64(%[bp]), %%ymm15\n\t"
        "vbroadcastss 512(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
        "vbroadcastss 2304(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm9\n\t"
        "vmovaps 96(%[bp]), %%ymm15\n\t"
        "vbroadcastss 768(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm3\n\t"
        "vbroadcastss 2560(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm10\n\t"
        "vmovaps 128(%[bp]), %%ymm15\n\t"
        "vbroadcastss 1024(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t"
        "vbroadcastss 2816(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm11\n\t"
        "vmovaps 160(%[bp]), %%ymm15\n\t"
        "vbroadcastss 1280(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm5\n\t"
        "vbroadcastss 3072(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm12\n\t"
        "vmovaps 192(%[bp]), %%ymm15\n\t"
        "vbroadcastss 1536(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t"
        "vbroadcastss 3328(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm13\n\t"
        "vmovaps 224(%[bp]), %%ymm15\n\t"
        "vbroadcastss 4(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
        "vbroadcastss 1796(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm7\n\t"
        "vmovaps 256(%[bp]), %%ymm15\n\t"
        "vbroadcastss 260(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 2052(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm8\n\t"
        "vmovaps 288(%[bp]), %%ymm15\n\t"
        "vbroadcastss 516(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
        "vbroadcastss 2308(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm9\n\t"
        "vmovaps 320(%[bp]), %%ymm15\n\t"
        "vbroadcastss 772(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm3\n\t"
        "vbroadcastss 2564(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm10\n\t"
        "vmovaps 352(%[bp]), %%ymm15\n\t"
        "vbroadcastss 1028(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t"
        "vbroadcastss 2820(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm11\n\t"
        "vmovaps 384(%[bp]), %%ymm15\n\t"
        "vbroadcastss 1284(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm5\n\t"
        "vbroadcastss 3076(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm12\n\t"
        "vmovaps 416(%[bp]), %%ymm15\n\t"
        "vbroadcastss 1540(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t"
        "vbroadcastss 3332(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm13\n\t"
        "vmovaps 448(%[bp]), %%ymm15\n\t"
        "vbroadcastss 8(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
        "vbroadcastss 1800(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm7\n\t"
        "vmovaps 480(%[bp]), %%ymm15\n\t"
        "vbroadcastss 264(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 2056(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm8\n\t"
        "vmovaps 512(%[bp]), %%ymm15\n\t"
        "vbroadcastss 520(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
        "vbroadcastss 2312(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm9\n\t"
        "vmovaps 544(%[bp]), %%ymm15\n\t"
        "vbroadcastss 776(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm3\n\t"
        "vbroadcastss 2568(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm10\n\t"
        "vmovaps 576(%[bp]), %%ymm15\n\t"
        "vbroadcastss 1032(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t"
        "vbroadcastss 2824(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm11\n\t"
        "vmovaps 608(%[bp]), %%ymm15\n\t"
        "vbroadcastss 1288(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm5\n\t"
        "vbroadcastss 3080(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm12\n\t"
        "vmovaps 640(%[bp]), %%ymm15\n\t"
        "vbroadcastss 1544(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t"
        "vbroadcastss 3336(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm13\n\t"
        "vmovaps 672(%[bp]), %%ymm15\n\t"
        "vbroadcastss 12(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
        "vbroadcastss 1804(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm7\n\t"
        "vmovaps 704(%[bp]), %%ymm15\n\t"
        "vbroadcastss 268(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 2060(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm8\n\t"
        "vmovaps 736(%[bp]), %%ymm15\n\t"
        "vbroadcastss 524(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
        "vbroadcastss 2316(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm9\n\t"
        "vmovaps 768(%[bp]), %%ymm15\n\t"
        "vbroadcastss 780(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm3\n\t"
        "vbroadcastss 2572(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm10\n\t"
        "vmovaps 800(%[bp]), %%ymm15\n\t"
        "vbroadcastss 1036(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t"
        "vbroadcastss 2828(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm11\n\t"
        "vmovaps 832(%[bp]), %%ymm15\n\t"
        "vbroadcastss 1292(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm5\n\t"
        "vbroadcastss 3084(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm12\n\t"
        "vmovaps 864(%[bp]), %%ymm15\n\t"
        "vbroadcastss 1548(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t"
        "vbroadcastss 3340(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm15, %%ymm14, %%ymm13\n\t"
        "addq $16, %[ap]\n\t"
        "addq $896, %[bp]\n\t"
        "decq %[turns]\n\t"
        "jnz 1b\n\t"
        : "=v"(p0),"=v"(p1),"=v"(p2),"=v"(p3),"=v"(p4),"=v"(p5),"=v"(p6),"=v"(p7),"=v"(p8),"=v"(p9),"=v"(p10),"=v"(p11),"=v"(p12),"=v"(p13), [ap] "+&r"(ap),[bp] "+&r"(bp),[turns] "+&r"(turns) : : "cc", "memory", "ymm14", "ymm15");
      _mm256_storeu_ps(c+(r+0)*N+0+0,_mm256_add_ps(_mm256_sub_ps(p0,p4),_mm256_add_ps(p3,p6)));
      _mm256_storeu_ps(c+(r+0)*N+0+H,_mm256_add_ps(p2,p4));
      _mm256_storeu_ps(c+(r+0)*N+0+H*N,_mm256_add_ps(p1,p3));
      _mm256_storeu_ps(c+(r+0)*N+0+H*N+H,_mm256_add_ps(_mm256_sub_ps(p0,p1),_mm256_add_ps(p2,p5)));
      _mm256_storeu_ps(c+(r+1)*N+0+0,_mm256_add_ps(_mm256_sub_ps(p7,p11),_mm256_add_ps(p10,p13)));
      _mm256_storeu_ps(c+(r+1)*N+0+H,_mm256_add_ps(p9,p11));
      _mm256_storeu_ps(c+(r+1)*N+0+H*N,_mm256_add_ps(p8,p10));
      _mm256_storeu_ps(c+(r+1)*N+0+H*N+H,_mm256_add_ps(_mm256_sub_ps(p7,p8),_mm256_add_ps(p9,p12)));
   }
}
void challenge_gemm(const float *a,const float *b,float *c,int m,int n,int k){
    if(__builtin_expect((m^N)|(n^N)|(k^N),0)){rectangular(a,b,c,m,n,k);return;}
    _Alignas(64) float ap[H*7*H],bp[H*7*W*8];
    transform_a(a,ap);
    for(int j=0;j<H;j+=W*8){transform_b(b+j,bp);contract(ap,bp,c+j);}
}
