/* Reconstruct the four final quadrants directly from the live result registers of seven leaf products. */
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


static __attribute__((noinline,aligned(64))) void four_rows(const float *a,int lda,const float *bp,float *cp,int product) {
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

            "cmp $0, %k[product]\n\t"
            "jne 1f\n\t"
            "vmovups %%ymm0, 0(%[cp])\n\t"
            "vmovups %%ymm1, 32(%[cp])\n\t"
            "vmovups %%ymm2, 256(%[cp])\n\t"
            "vmovups %%ymm3, 288(%[cp])\n\t"
            "vmovups %%ymm4, 512(%[cp])\n\t"
            "vmovups %%ymm5, 544(%[cp])\n\t"
            "vmovups %%ymm6, 768(%[cp])\n\t"
            "vmovups %%ymm7, 800(%[cp])\n\t"
            "jmp 9f\n\t"
            "1:\n\t"
            "cmp $5, %k[product]\n\t"
            "jne 6f\n\t"
            "vaddps 0(%[cp]), %%ymm0, %%ymm0\n\t"
            "vmovups %%ymm0, 128(%[cp])\n\t"
            "vaddps 32(%[cp]), %%ymm1, %%ymm1\n\t"
            "vmovups %%ymm1, 160(%[cp])\n\t"
            "vaddps 256(%[cp]), %%ymm2, %%ymm2\n\t"
            "vmovups %%ymm2, 384(%[cp])\n\t"
            "vaddps 288(%[cp]), %%ymm3, %%ymm3\n\t"
            "vmovups %%ymm3, 416(%[cp])\n\t"
            "vaddps 512(%[cp]), %%ymm4, %%ymm4\n\t"
            "vmovups %%ymm4, 640(%[cp])\n\t"
            "vaddps 544(%[cp]), %%ymm5, %%ymm5\n\t"
            "vmovups %%ymm5, 672(%[cp])\n\t"
            "vaddps 768(%[cp]), %%ymm6, %%ymm6\n\t"
            "vmovups %%ymm6, 896(%[cp])\n\t"
            "vaddps 800(%[cp]), %%ymm7, %%ymm7\n\t"
            "vmovups %%ymm7, 928(%[cp])\n\t"
            "jmp 9f\n\t"
            "6:\n\t"
            "cmp $6, %k[product]\n\t"
            "jne 7f\n\t"
            "vaddps 128(%[cp]), %%ymm0, %%ymm0\n\t"
            "vmovups %%ymm0, 8192(%[cp])\n\t"
            "vaddps 160(%[cp]), %%ymm1, %%ymm1\n\t"
            "vmovups %%ymm1, 8224(%[cp])\n\t"
            "vaddps 384(%[cp]), %%ymm2, %%ymm2\n\t"
            "vmovups %%ymm2, 8448(%[cp])\n\t"
            "vaddps 416(%[cp]), %%ymm3, %%ymm3\n\t"
            "vmovups %%ymm3, 8480(%[cp])\n\t"
            "vaddps 640(%[cp]), %%ymm4, %%ymm4\n\t"
            "vmovups %%ymm4, 8704(%[cp])\n\t"
            "vaddps 672(%[cp]), %%ymm5, %%ymm5\n\t"
            "vmovups %%ymm5, 8736(%[cp])\n\t"
            "vaddps 896(%[cp]), %%ymm6, %%ymm6\n\t"
            "vmovups %%ymm6, 8960(%[cp])\n\t"
            "vaddps 928(%[cp]), %%ymm7, %%ymm7\n\t"
            "vmovups %%ymm7, 8992(%[cp])\n\t"
            "jmp 9f\n\t"
            "7:\n\t"
            "cmp $4, %k[product]\n\t"
            "jne 5f\n\t"
            "vaddps 8192(%[cp]), %%ymm0, %%ymm8\n\t"
            "vmovups %%ymm8, 8320(%[cp])\n\t"
            "vaddps 128(%[cp]), %%ymm0, %%ymm0\n\t"
            "vmovups %%ymm0, 128(%[cp])\n\t"
            "vaddps 8224(%[cp]), %%ymm1, %%ymm8\n\t"
            "vmovups %%ymm8, 8352(%[cp])\n\t"
            "vaddps 160(%[cp]), %%ymm1, %%ymm1\n\t"
            "vmovups %%ymm1, 160(%[cp])\n\t"
            "vaddps 8448(%[cp]), %%ymm2, %%ymm8\n\t"
            "vmovups %%ymm8, 8576(%[cp])\n\t"
            "vaddps 384(%[cp]), %%ymm2, %%ymm2\n\t"
            "vmovups %%ymm2, 384(%[cp])\n\t"
            "vaddps 8480(%[cp]), %%ymm3, %%ymm8\n\t"
            "vmovups %%ymm8, 8608(%[cp])\n\t"
            "vaddps 416(%[cp]), %%ymm3, %%ymm3\n\t"
            "vmovups %%ymm3, 416(%[cp])\n\t"
            "vaddps 8704(%[cp]), %%ymm4, %%ymm8\n\t"
            "vmovups %%ymm8, 8832(%[cp])\n\t"
            "vaddps 640(%[cp]), %%ymm4, %%ymm4\n\t"
            "vmovups %%ymm4, 640(%[cp])\n\t"
            "vaddps 8736(%[cp]), %%ymm5, %%ymm8\n\t"
            "vmovups %%ymm8, 8864(%[cp])\n\t"
            "vaddps 672(%[cp]), %%ymm5, %%ymm5\n\t"
            "vmovups %%ymm5, 672(%[cp])\n\t"
            "vaddps 8960(%[cp]), %%ymm6, %%ymm8\n\t"
            "vmovups %%ymm8, 9088(%[cp])\n\t"
            "vaddps 896(%[cp]), %%ymm6, %%ymm6\n\t"
            "vmovups %%ymm6, 896(%[cp])\n\t"
            "vaddps 8992(%[cp]), %%ymm7, %%ymm8\n\t"
            "vmovups %%ymm8, 9120(%[cp])\n\t"
            "vaddps 928(%[cp]), %%ymm7, %%ymm7\n\t"
            "vmovups %%ymm7, 928(%[cp])\n\t"
            "jmp 9f\n\t"
            "5:\n\t"
            "cmp $2, %k[product]\n\t"
            "jne 3f\n\t"
            "vaddps 128(%[cp]), %%ymm0, %%ymm0\n\t"
            "vmovups %%ymm0, 128(%[cp])\n\t"
            "vaddps 160(%[cp]), %%ymm1, %%ymm1\n\t"
            "vmovups %%ymm1, 160(%[cp])\n\t"
            "vaddps 384(%[cp]), %%ymm2, %%ymm2\n\t"
            "vmovups %%ymm2, 384(%[cp])\n\t"
            "vaddps 416(%[cp]), %%ymm3, %%ymm3\n\t"
            "vmovups %%ymm3, 416(%[cp])\n\t"
            "vaddps 640(%[cp]), %%ymm4, %%ymm4\n\t"
            "vmovups %%ymm4, 640(%[cp])\n\t"
            "vaddps 672(%[cp]), %%ymm5, %%ymm5\n\t"
            "vmovups %%ymm5, 672(%[cp])\n\t"
            "vaddps 896(%[cp]), %%ymm6, %%ymm6\n\t"
            "vmovups %%ymm6, 896(%[cp])\n\t"
            "vaddps 928(%[cp]), %%ymm7, %%ymm7\n\t"
            "vmovups %%ymm7, 928(%[cp])\n\t"
            "jmp 9f\n\t"
            "3:\n\t"
            "cmp $3, %k[product]\n\t"
            "jne 4f\n\t"
            "vmovups 8192(%[cp]), %%ymm8\n\t"
            "vsubps %%ymm0, %%ymm8, %%ymm0\n\t"
            "vmovups %%ymm0, 8192(%[cp])\n\t"
            "vmovups 8224(%[cp]), %%ymm8\n\t"
            "vsubps %%ymm1, %%ymm8, %%ymm1\n\t"
            "vmovups %%ymm1, 8224(%[cp])\n\t"
            "vmovups 8448(%[cp]), %%ymm8\n\t"
            "vsubps %%ymm2, %%ymm8, %%ymm2\n\t"
            "vmovups %%ymm2, 8448(%[cp])\n\t"
            "vmovups 8480(%[cp]), %%ymm8\n\t"
            "vsubps %%ymm3, %%ymm8, %%ymm3\n\t"
            "vmovups %%ymm3, 8480(%[cp])\n\t"
            "vmovups 8704(%[cp]), %%ymm8\n\t"
            "vsubps %%ymm4, %%ymm8, %%ymm4\n\t"
            "vmovups %%ymm4, 8704(%[cp])\n\t"
            "vmovups 8736(%[cp]), %%ymm8\n\t"
            "vsubps %%ymm5, %%ymm8, %%ymm5\n\t"
            "vmovups %%ymm5, 8736(%[cp])\n\t"
            "vmovups 8960(%[cp]), %%ymm8\n\t"
            "vsubps %%ymm6, %%ymm8, %%ymm6\n\t"
            "vmovups %%ymm6, 8960(%[cp])\n\t"
            "vmovups 8992(%[cp]), %%ymm8\n\t"
            "vsubps %%ymm7, %%ymm8, %%ymm7\n\t"
            "vmovups %%ymm7, 8992(%[cp])\n\t"
            "jmp 9f\n\t"
            "4:\n\t"
            "vaddps 0(%[cp]), %%ymm0, %%ymm0\n\t"
            "vmovups %%ymm0, 0(%[cp])\n\t"
            "vaddps 32(%[cp]), %%ymm1, %%ymm1\n\t"
            "vmovups %%ymm1, 32(%[cp])\n\t"
            "vaddps 256(%[cp]), %%ymm2, %%ymm2\n\t"
            "vmovups %%ymm2, 256(%[cp])\n\t"
            "vaddps 288(%[cp]), %%ymm3, %%ymm3\n\t"
            "vmovups %%ymm3, 288(%[cp])\n\t"
            "vaddps 512(%[cp]), %%ymm4, %%ymm4\n\t"
            "vmovups %%ymm4, 512(%[cp])\n\t"
            "vaddps 544(%[cp]), %%ymm5, %%ymm5\n\t"
            "vmovups %%ymm5, 544(%[cp])\n\t"
            "vaddps 768(%[cp]), %%ymm6, %%ymm6\n\t"
            "vmovups %%ymm6, 768(%[cp])\n\t"
            "vaddps 800(%[cp]), %%ymm7, %%ymm7\n\t"
            "vmovups %%ymm7, 800(%[cp])\n\t"
            "9:\n\t"
        : : [r0] "r"(a),[r1] "r"(a+lda),[r2] "r"(a+2*lda),[r3] "r"(a+3*lda), [bp] "r"(bp), [cp] "r"(cp), [product] "r"(product)
        : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "memory");
}
#undef P4_32
#undef P4_PAIR

void challenge_gemm(const float *a,const float *b,float *c,int m,int n,int k){
    enum { R=8, panels=1, groups=4 };
    if(__builtin_expect((m^64)|(n^64)|(k^64),0)){rectangular(a,b,c,m,n,k);return;}
    _Alignas(64) float left[groups][4][R*32+16],right[panels][7][32*16+16];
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
        const float *aa=a+(start+g*R)*64;
        float *dest=c+(start+g*R)*64+(jb0+jb)*16;
        for(int r=0;r<R;r+=4) four_rows(aa+r*64,64,right[jb][0],dest+r*64,0);
        for(int r=0;r<R;r+=4) four_rows(left[g][2]+r*32,32,right[jb][5],dest+r*64,5);
        for(int r=0;r<R;r+=4) four_rows(left[g][3]+r*32,32,right[jb][6],dest+r*64,6);
        for(int r=0;r<R;r+=4) four_rows(left[g][1]+r*32,32,right[jb][4],dest+r*64,4);
        for(int r=0;r<R;r+=4) four_rows(left[g][0]+r*32,32,right[jb][2],dest+r*64,2);
        for(int r=0;r<R;r+=4) four_rows(aa+2080+r*64,64,right[jb][3],dest+r*64,3);
        for(int r=0;r<R;r+=4) four_rows(aa+32+r*64,64,right[jb][1],dest+r*64,1);
       }
      }
     }
    }
}
