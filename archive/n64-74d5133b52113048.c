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

enum { D=64, P=20, T=20, S=24 };
static inline float horizontal(__m256 a) {
    __m128 x=_mm_add_ps(_mm256_castps256_ps128(a),_mm256_extractf128_ps(a,1));
    x=_mm_add_ps(x,_mm_movehl_ps(x,x));
    return _mm_cvtss_f32(_mm_add_ss(x,_mm_shuffle_ps(x,x,0x55)));
}
static __attribute__((noinline)) void panel_gemm(const float *restrict a,const float *restrict b,float *restrict c) {
    _Alignas(64) float row_product[D], all_b[D/16][D*16+16], all_col[D], expanded_a[4][D][8];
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
        float *write=all_b[j/16];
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
                _mm256_store_ps(all_col+j,x0);_mm256_store_ps(all_col+j+8,x1);
    }
    for(int i=0;i<D;i+=4) {
        for(int r=0;r<4;++r) for(int depth=0;depth<D;++depth)
            if ((3 & (depth<P ? 1 : depth<2*P ? 2 : 4))!=0)
                _mm256_store_ps(expanded_a[r][depth],_mm256_set1_ps(a[(i+r)*D+depth]));
        for(int j=0;j<D;j+=16) {
            const float *packed=all_b[j/16],*col_product=all_col+j;
            const float *ap=a+i*D,*ep=&expanded_a[0][0][0],*bp=packed;unsigned cnt;
            __asm__ volatile(
            "vxorps %%ymm0, %%ymm0, %%ymm0\n\t"
            "vxorps %%ymm1, %%ymm1, %%ymm1\n\t"
            "vxorps %%ymm2, %%ymm2, %%ymm2\n\t"
            "vxorps %%ymm3, %%ymm3, %%ymm3\n\t"
            "vxorps %%ymm4, %%ymm4, %%ymm4\n\t"
            "vxorps %%ymm5, %%ymm5, %%ymm5\n\t"
            "vxorps %%ymm6, %%ymm6, %%ymm6\n\t"
            "vxorps %%ymm7, %%ymm7, %%ymm7\n\t"
            "mov $5, %k[cnt]\n\t"
            ".p2align 5\n\t"
            "1:\n\t"
            "vmovaps 128(%[b]), %%ymm8\n\t"
            "vmovaps 160(%[b]), %%ymm9\n\t"
            "vbroadcastss 160(%[a]), %%ymm10\n\t"
            "vbroadcastss 416(%[a]), %%ymm11\n\t"
            "vbroadcastss 672(%[a]), %%ymm12\n\t"
            "vbroadcastss 928(%[a]), %%ymm13\n\t"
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
            "vmovaps 0(%[e]), %%ymm12\n\t"
            "vmovaps 640(%[e]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm12, %%ymm13, %%ymm1\n\t"
            "vmovaps 2048(%[e]), %%ymm12\n\t"
            "vmovaps 2688(%[e]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm12, %%ymm13, %%ymm3\n\t"
            "vmovaps 4096(%[e]), %%ymm12\n\t"
            "vmovaps 4736(%[e]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm4\n\t"
            "vfmadd231ps %%ymm12, %%ymm13, %%ymm5\n\t"
            "vmovaps 6144(%[e]), %%ymm12\n\t"
            "vmovaps 6784(%[e]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm6\n\t"
            "vfmadd231ps %%ymm12, %%ymm13, %%ymm7\n\t"
            "vmovaps 320(%[b]), %%ymm8\n\t"
            "vmovaps 352(%[b]), %%ymm9\n\t"
            "vbroadcastss 164(%[a]), %%ymm10\n\t"
            "vbroadcastss 420(%[a]), %%ymm11\n\t"
            "vbroadcastss 676(%[a]), %%ymm12\n\t"
            "vbroadcastss 932(%[a]), %%ymm13\n\t"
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
            "vmovaps 32(%[e]), %%ymm12\n\t"
            "vmovaps 672(%[e]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm12, %%ymm13, %%ymm1\n\t"
            "vmovaps 2080(%[e]), %%ymm12\n\t"
            "vmovaps 2720(%[e]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm12, %%ymm13, %%ymm3\n\t"
            "vmovaps 4128(%[e]), %%ymm12\n\t"
            "vmovaps 4768(%[e]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm4\n\t"
            "vfmadd231ps %%ymm12, %%ymm13, %%ymm5\n\t"
            "vmovaps 6176(%[e]), %%ymm12\n\t"
            "vmovaps 6816(%[e]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm6\n\t"
            "vfmadd231ps %%ymm12, %%ymm13, %%ymm7\n\t"
            "vmovaps 512(%[b]), %%ymm8\n\t"
            "vmovaps 544(%[b]), %%ymm9\n\t"
            "vbroadcastss 168(%[a]), %%ymm10\n\t"
            "vbroadcastss 424(%[a]), %%ymm11\n\t"
            "vbroadcastss 680(%[a]), %%ymm12\n\t"
            "vbroadcastss 936(%[a]), %%ymm13\n\t"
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
            "vmovaps 64(%[e]), %%ymm12\n\t"
            "vmovaps 704(%[e]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm12, %%ymm13, %%ymm1\n\t"
            "vmovaps 2112(%[e]), %%ymm12\n\t"
            "vmovaps 2752(%[e]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm12, %%ymm13, %%ymm3\n\t"
            "vmovaps 4160(%[e]), %%ymm12\n\t"
            "vmovaps 4800(%[e]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm4\n\t"
            "vfmadd231ps %%ymm12, %%ymm13, %%ymm5\n\t"
            "vmovaps 6208(%[e]), %%ymm12\n\t"
            "vmovaps 6848(%[e]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm6\n\t"
            "vfmadd231ps %%ymm12, %%ymm13, %%ymm7\n\t"
            "vmovaps 704(%[b]), %%ymm8\n\t"
            "vmovaps 736(%[b]), %%ymm9\n\t"
            "vbroadcastss 172(%[a]), %%ymm10\n\t"
            "vbroadcastss 428(%[a]), %%ymm11\n\t"
            "vbroadcastss 684(%[a]), %%ymm12\n\t"
            "vbroadcastss 940(%[a]), %%ymm13\n\t"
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
            "vmovaps 96(%[e]), %%ymm12\n\t"
            "vmovaps 736(%[e]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm12, %%ymm13, %%ymm1\n\t"
            "vmovaps 2144(%[e]), %%ymm12\n\t"
            "vmovaps 2784(%[e]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm12, %%ymm13, %%ymm3\n\t"
            "vmovaps 4192(%[e]), %%ymm12\n\t"
            "vmovaps 4832(%[e]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm4\n\t"
            "vfmadd231ps %%ymm12, %%ymm13, %%ymm5\n\t"
            "vmovaps 6240(%[e]), %%ymm12\n\t"
            "vmovaps 6880(%[e]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm6\n\t"
            "vfmadd231ps %%ymm12, %%ymm13, %%ymm7\n\t"
            "addq $16, %[a]\n\t"
            "addq $128, %[e]\n\t"
            "addq $768, %[b]\n\t"
            "dec %k[cnt]\n\t"
            "jne 1b\n\t"
            "mov $4, %k[cnt]\n\t"
            ".p2align 5\n\t"
            "1:\n\t"
            "vmovaps 0(%[b]), %%ymm8\n\t"
            "vmovaps 32(%[b]), %%ymm9\n\t"
            "vbroadcastss 160(%[a]), %%ymm10\n\t"
            "vbroadcastss 416(%[a]), %%ymm11\n\t"
            "vbroadcastss 672(%[a]), %%ymm12\n\t"
            "vbroadcastss 928(%[a]), %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm10, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm10, %%ymm1\n\t"
            "vfmadd231ps %%ymm8, %%ymm11, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm11, %%ymm3\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm5\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm7\n\t"
            "addq $4, %[a]\n\t"
            "addq $32, %[e]\n\t"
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
            "vmovups %%ymm2, 256(%[c])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vsubps %%ymm11, %%ymm3, %%ymm3\n\t"
            "vmovups %%ymm3, 288(%[c])\n\t"
            "vbroadcastss 8(%[row]), %%ymm10\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm11\n\t"
            "vsubps %%ymm11, %%ymm4, %%ymm4\n\t"
            "vmovups %%ymm4, 512(%[c])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vsubps %%ymm11, %%ymm5, %%ymm5\n\t"
            "vmovups %%ymm5, 544(%[c])\n\t"
            "vbroadcastss 12(%[row]), %%ymm10\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm11\n\t"
            "vsubps %%ymm11, %%ymm6, %%ymm6\n\t"
            "vmovups %%ymm6, 768(%[c])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vsubps %%ymm11, %%ymm7, %%ymm7\n\t"
            "vmovups %%ymm7, 800(%[c])\n\t"
              : [e] "+&r"(ep), [a] "+&r"(ap), [b] "+&r"(bp), [cnt] "=&r"(cnt)
              : [c] "r"(c+i*D+j),[row] "r"(row_product+i),[col] "r"(col_product)
              : "cc","memory","ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15");
        }
    }
}
void __attribute__((aligned(64))) challenge_gemm(const float *a,const float *b,float *c,int m,int n,int k) {
    if(__builtin_expect((m^D)|(n^D)|(k^D),0)) rectangular(a,b,c,m,n,k);
    else panel_gemm(a,b,c);
}
