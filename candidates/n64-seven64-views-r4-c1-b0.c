/* Address original quadrants directly and pack only transformed input rows. */
/* 1337isnot1337. Derived from kosters' 32x32 pipeline #134 at
   https://autoprize.org/api/submission?id=134 . Compute one 64x64 product from seven
   32x32 products. Interleave quadrant transforms in the same pass over caller data
   and reconstruct small output tiles while all seven intermediates are in L1. */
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
        #define P4_32(k, b0, b1, bn0, bn1) \
            "vbroadcastss (" #k ")*4(%[r0]), %%ymm12\n\t" \
            "vbroadcastss (" #k ")*4(%[r1]), %%ymm13\n\t" \
            "vfmadd231ps " b0 ", %%ymm12, %%ymm0\n\t" \
            "vbroadcastss (" #k ")*4(%[r2]), %%ymm14\n\t" \
            "vfmadd231ps " b1 ", %%ymm12, %%ymm1\n\t" \
            "vbroadcastss (" #k ")*4(%[r3]), %%ymm15\n\t" \
            "vfmadd231ps " b0 ", %%ymm13, %%ymm2\n\t" \
            "vfmadd231ps " b1 ", %%ymm13, %%ymm3\n\t" \
            "vmovups (" #k "+1 )*64(%[bp]), " bn0 "\n\t" \
            "vfmadd231ps " b0 ", %%ymm14, %%ymm4\n\t" \
            "vfmadd231ps " b1 ", %%ymm14, %%ymm5\n\t" \
            "vmovups (" #k "+1 )*64+32(%[bp]), " bn1 "\n\t" \
            "vfmadd231ps " b0 ", %%ymm15, %%ymm6\n\t" \
            "vfmadd231ps " b1 ", %%ymm15, %%ymm7\n\t"

        #define P4_PAIR(k) \
            P4_32(k,   "%%ymm10", "%%ymm11", "%%ymm8",  "%%ymm9") \
            P4_32(k+1, "%%ymm8",  "%%ymm9",  "%%ymm10", "%%ymm11")


static __attribute__((noinline,aligned(64))) void four_rows(const float *a,int lda,const float *bp,float *cp) {
    __asm__ volatile (
            "vmovups   0(%[bp]), %%ymm8\n\t"
            "vmovups  32(%[bp]), %%ymm9\n\t"
            "vbroadcastss 0(%[r0]), %%ymm12\n\t"
            "vbroadcastss 0(%[r1]), %%ymm13\n\t"
            "vmulps %%ymm8, %%ymm12, %%ymm0\n\t"
            "vbroadcastss 0(%[r2]), %%ymm14\n\t"
            "vmulps %%ymm9, %%ymm12, %%ymm1\n\t"
            "vbroadcastss 0(%[r3]), %%ymm15\n\t"
            "vmulps %%ymm8, %%ymm13, %%ymm2\n\t"
            "vmulps %%ymm9, %%ymm13, %%ymm3\n\t"
            "vmovups 64(%[bp]), %%ymm10\n\t"
            "vmulps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vmulps %%ymm9, %%ymm14, %%ymm5\n\t"
            "vmovups 96(%[bp]), %%ymm11\n\t"
            "vmulps %%ymm8, %%ymm15, %%ymm6\n\t"
            "vmulps %%ymm9, %%ymm15, %%ymm7\n\t"

            P4_PAIR(1)  P4_PAIR(3)  P4_PAIR(5)  P4_PAIR(7)  P4_PAIR(9)
            P4_PAIR(11) P4_PAIR(13) P4_PAIR(15) P4_PAIR(17) P4_PAIR(19)
            P4_PAIR(21) P4_PAIR(23) P4_PAIR(25) P4_PAIR(27)
            P4_32(29, "%%ymm10", "%%ymm11", "%%ymm8",  "%%ymm9")
            P4_32(30, "%%ymm8",  "%%ymm9",  "%%ymm10", "%%ymm11")

            "vbroadcastss 124(%[r0]), %%ymm12\n\t"
            "vbroadcastss 124(%[r1]), %%ymm13\n\t"
            "vfmadd231ps %%ymm10, %%ymm12, %%ymm0\n\t"
            "vbroadcastss 124(%[r2]), %%ymm14\n\t"
            "vfmadd231ps %%ymm11, %%ymm12, %%ymm1\n\t"
            "vbroadcastss 124(%[r3]), %%ymm15\n\t"
            "vfmadd231ps %%ymm10, %%ymm13, %%ymm2\n\t"
            "vfmadd231ps %%ymm11, %%ymm13, %%ymm3\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"

        "vmovups %%ymm0, 0(%[cp])\n\t"
        "vmovups %%ymm1, 32(%[cp])\n\t"
        "vmovups %%ymm2, 64(%[cp])\n\t"
        "vmovups %%ymm3, 96(%[cp])\n\t"
        "vmovups %%ymm4, 128(%[cp])\n\t"
        "vmovups %%ymm5, 160(%[cp])\n\t"
        "vmovups %%ymm6, 192(%[cp])\n\t"
        "vmovups %%ymm7, 224(%[cp])\n\t"

        : : [r0] "r"(a),[r1] "r"(a+lda),[r2] "r"(a+2*lda),[r3] "r"(a+3*lda), [bp] "r"(bp), [cp] "r"(cp)
        : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "memory");
}
#undef P4_32
#undef P4_PAIR

void challenge_gemm(const float *a,const float *b,float *c,int m,int n,int k){
    enum { R=4, panels=1, groups=8 };
    if(__builtin_expect((m^64)|(n^64)|(k^64),0)){rectangular(a,b,c,m,n,k);return;}
    _Alignas(64) float left[groups][4][R*32+16],right[panels][7][32*16+16];
    _Alignas(64) float prod[7][R*16+16];
    for(int start=0;start<32;start+=R*groups){
     for(int jb0=0;jb0<2;jb0+=panels){
      for(int jb=0;jb<panels;++jb) for(int dep=0;dep<32;++dep) for(int col=0;col<16;col+=8){
        const float *s=b+dep*64+(jb0+jb)*16+col;
        __m256 aa=_mm256_loadu_ps(s),ab=_mm256_loadu_ps(s+32),ac=_mm256_loadu_ps(s+32*64),ad=_mm256_loadu_ps(s+32*64+32);
        __m256 t1=ab-aa,t2=ad-t1;
        __m256 z[7]={aa,ac,ad,t2-ac,t1,t2,ad-ab};
        for(int q=0;q<7;++q) _mm256_store_ps(right[jb][q]+dep*16+col,z[q]);
      }
      for(int g=0;g<groups;g++) {
       if(jb0==0) for(int r=0;r<R;++r) for(int dep=0;dep<32;dep+=8){
        const float *s=a+(start+g*R+r)*64+dep;
        __m256 aa=_mm256_loadu_ps(s),ab=_mm256_loadu_ps(s+32),ac=_mm256_loadu_ps(s+32*64),ad=_mm256_loadu_ps(s+32*64+32);
        __m256 s1=ac+ad,s2=s1-aa;
        __m256 z[4]={ab-s2,s1,s2,aa-ac};
        for(int q=0;q<4;++q) _mm256_store_ps(left[g][q]+r*32+dep,z[q]);
       }
       for(int jb=0;jb<panels;++jb){
        const float *aa=a+(start+g*R)*64,*bb=b+(jb0+jb)*16;
        for(int r=0;r<R;r+=4) four_rows(aa+r*64,64,right[jb][0],prod[0]+r*16);
        for(int r=0;r<R;r+=4) four_rows(aa+32+r*64,64,right[jb][1],prod[1]+r*16);
        for(int r=0;r<R;r+=4) four_rows(left[g][0]+r*32,32,right[jb][2],prod[2]+r*16);
        for(int r=0;r<R;r+=4) four_rows(aa+2080+r*64,64,right[jb][3],prod[3]+r*16);
        for(int r=0;r<R;r+=4) four_rows(left[g][1]+r*32,32,right[jb][4],prod[4]+r*16);
        for(int r=0;r<R;r+=4) four_rows(left[g][2]+r*32,32,right[jb][5],prod[5]+r*16);
        for(int r=0;r<R;r+=4) four_rows(left[g][3]+r*32,32,right[jb][6],prod[6]+r*16);
        for(int r=0;r<R;++r) for(int j=0;j<16;j+=8){
            int off=r*16+j;float *dest=c+(start+g*R+r)*64+(jb0+jb)*16+j;
            __m256 p[7];for(int q=0;q<7;++q)p[q]=_mm256_load_ps(prod[q]+off);
            __m256 u=p[0]+p[5], v=u+p[6];
            _mm256_storeu_ps(dest,p[0]+p[1]); _mm256_storeu_ps(dest+32,u+p[4]+p[2]);
            _mm256_storeu_ps(dest+32*64,v-p[3]); _mm256_storeu_ps(dest+32*64+32,v+p[4]);
        }
       }
      }
     }
    }
}
