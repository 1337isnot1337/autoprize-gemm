/* Move seven pairs of Winograd bias vectors through the linear output reconstruction. Apply the four resulting row and column corrections once per result quadrant. */
/* Based on rpinho #356 (https://autoprize.org/api/submission?id=356).
   Build all seven rank-seven right operands in the same vector pass over the four
   source quadrants. Each packed right operand is reused across every row slab. */
/* Adapted from rpinho, AutoPrize entry 356: https://autoprize.org/api/submission?id=356
   Computes and reconstructs one slice of all seven products at once; transformed left operands share a single input scan. */
#include <stddef.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

static __attribute__((noinline, cold)) void gemm_fallback(
    const float * restrict A, const float * restrict B, float * restrict C,
    int M, int N, int K) {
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

#if defined(__AVX2__) && defined(__FMA__)

#define BP_STRIDE (128 * 16 + 16)

static struct {
    float Xb0[256 * 256];       float p00[16];
    float Yb0[256 * 256];       float p01[16];
    float Xb1[128 * 128];       float p0[16];
    float Yb1[8 * BP_STRIDE];   float p1[16];
    float Bp128[8 * BP_STRIDE]; float p2[16];
    float Acopy[128 * 128];     float p3[16];
    float xi[128];              float p4[16];
    float neg_eta[128];
} ws __attribute__((aligned(64)));

#define STD128_K(oa, ob) \
    "vmovaps " #ob "(%[bp]),    %%ymm8\n\t" \
    "vmovaps " #ob "+32(%[bp]), %%ymm9\n\t" \
    "vbroadcastss " #oa "(%[as]),      %%ymm12\n\t" \
    "vbroadcastss " #oa "+512(%[as]),  %%ymm13\n\t" \
    "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss " #oa "+1024(%[as]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss " #oa "+1536(%[as]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t" \
    "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"

#define TRK128_ROW(ro, oa, c0, c1) \
    "vbroadcastss " #ro "+" #oa "(%[at]),   %%ymm12\n\t" \
    "vbroadcastss " #ro "+" #oa "+4(%[at]), %%ymm13\n\t" \
    "vaddps %%ymm10, %%ymm12, %%ymm14\n\t" \
    "vaddps %%ymm8,  %%ymm13, %%ymm15\n\t" \
    "vaddps %%ymm11, %%ymm12, %%ymm12\n\t" \
    "vaddps %%ymm9,  %%ymm13, %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%" c0 "\n\t" \
    "vfmadd231ps %%ymm13, %%ymm12, %%" c1 "\n\t"

#define TRK128_PAIR(oa, ob) \
    "vmovaps " #ob "(%[bp]),    %%ymm8\n\t" \
    "vmovaps " #ob "+32(%[bp]), %%ymm9\n\t" \
    "vmovaps " #ob "+64(%[bp]), %%ymm10\n\t" \
    "vmovaps " #ob "+96(%[bp]), %%ymm11\n\t" \
    TRK128_ROW(   0, oa, "ymm0", "ymm1") \
    TRK128_ROW( 512, oa, "ymm2", "ymm3") \
    TRK128_ROW(1024, oa, "ymm4", "ymm5") \
    TRK128_ROW(1536, oa, "ymm6", "ymm7")

#define MIX128_CORE \
    "vxorps %%ymm0, %%ymm0, %%ymm0\n\t" \
    "vxorps %%ymm1, %%ymm1, %%ymm1\n\t" \
    "vxorps %%ymm2, %%ymm2, %%ymm2\n\t" \
    "vxorps %%ymm3, %%ymm3, %%ymm3\n\t" \
    "vxorps %%ymm4, %%ymm4, %%ymm4\n\t" \
    "vxorps %%ymm5, %%ymm5, %%ymm5\n\t" \
    "vxorps %%ymm6, %%ymm6, %%ymm6\n\t" \
    "vxorps %%ymm7, %%ymm7, %%ymm7\n\t" \
    "movq $10, %[gcnt]\n\t" \
    ".p2align 5\n\t" \
    "1:\n\t" \
    STD128_K( 0, -128) TRK128_PAIR( 0,  -64) \
    STD128_K( 4,   64) TRK128_PAIR( 8,  128) \
    STD128_K( 8,  256) TRK128_PAIR(16,  320) \
    STD128_K(12,  448) TRK128_PAIR(24,  512) \
    "addq $32,  %[at]\n\t" \
    "addq $16,  %[as]\n\t" \
    "addq $768, %[bp]\n\t" \
    "decq %[gcnt]\n\t" \
    "jnz 1b\n\t" \
    STD128_K( 0, -128) \
    TRK128_PAIR(0, -64) \
    STD128_K( 4,   64) \
    TRK128_PAIR(8, 128) \
    STD128_K( 8,  256) \
    STD128_K(12,  320)

static __attribute__((noinline)) void multiply_one_panel(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,
    const float * restrict xi, const float * restrict neg_eta,int rows)
{
    long ldc_b = (long)ldc * 4;
    { const int jb=0;
        const float *at = A128, *as = A128 + 84;
        const float *bp = Bp + jb * BP_STRIDE + 32;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        ptrdiff_t icnt = rows/4, gcnt = 0;
        __asm__ __volatile__ (
            ".p2align 5\n\t" "2:\n\t"
            MIX128_CORE
            "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "addq $1728, %[at]\n\t" "addq $1888, %[as]\n\t" "subq $7680, %[bp]\n\t"
            "decq %[icnt]\n\t" "jnz 2b\n\t"
            : [at] "+r"(at), [as] "+r"(as), [bp] "+r"(bp), [cp] "+r"(cp), [icnt] "+r"(icnt), [gcnt] "+r"(gcnt)
            : [ldc] "r"(ldc_b)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
        );
    }
}

static inline void xi_4rows_128(const float * restrict A128, float * restrict out) {
    __m256 a0 = _mm256_load_ps(A128 +   0), a1 = _mm256_load_ps(A128 + 128);
    __m256 a2 = _mm256_load_ps(A128 + 256), a3 = _mm256_load_ps(A128 + 384);
    __m256 p01 = _mm256_mul_ps(_mm256_shuffle_ps(a0, a1, 0x88), _mm256_shuffle_ps(a0, a1, 0xDD));
    __m256 p23 = _mm256_mul_ps(_mm256_shuffle_ps(a2, a3, 0x88), _mm256_shuffle_ps(a2, a3, 0xDD));
    for (int k = 8; k < 80; k += 8) {
        a0 = _mm256_load_ps(A128 +   0 + k); a1 = _mm256_load_ps(A128 + 128 + k);
        a2 = _mm256_load_ps(A128 + 256 + k); a3 = _mm256_load_ps(A128 + 384 + k);
        p01 = _mm256_fmadd_ps(_mm256_shuffle_ps(a0, a1, 0x88), _mm256_shuffle_ps(a0, a1, 0xDD), p01);
        p23 = _mm256_fmadd_ps(_mm256_shuffle_ps(a2, a3, 0x88), _mm256_shuffle_ps(a2, a3, 0xDD), p23);
    }
    __m128 s01 = _mm_add_ps(_mm256_castps256_ps128(p01), _mm256_extractf128_ps(p01, 1));
    __m128 s23 = _mm_add_ps(_mm256_castps256_ps128(p23), _mm256_extractf128_ps(p23, 1));
    __m128 t0 = _mm_load_ps(A128 +   0 + 80), t1 = _mm_load_ps(A128 + 128 + 80);
    __m128 t2 = _mm_load_ps(A128 + 256 + 80), t3 = _mm_load_ps(A128 + 384 + 80);
    s01 = _mm_fmadd_ps(_mm_shuffle_ps(t0, t1, 0x88), _mm_shuffle_ps(t0, t1, 0xDD), s01);
    s23 = _mm_fmadd_ps(_mm_shuffle_ps(t2, t3, 0x88), _mm_shuffle_ps(t2, t3, 0xDD), s23);
    _mm_store_ps(out, _mm_add_ps(_mm_shuffle_ps(s01, s23, 0x88), _mm_shuffle_ps(s01, s23, 0xDD)));
}


static inline __attribute__((always_inline)) void seven(const float *p,int ld,__m256 v[7]) {
    __m256 aa=_mm256_loadu_ps(p),ab=_mm256_loadu_ps(p+128);
    __m256 ac=_mm256_loadu_ps(p+128*ld),ad=_mm256_loadu_ps(p+128*ld+128);
    v[0]=aa;v[1]=ac;v[2]=ad;
    v[4]=_mm256_sub_ps(ab,aa);
    v[5]=_mm256_sub_ps(ad,v[4]);
    v[3]=_mm256_sub_ps(v[5],ac);
    v[6]=_mm256_sub_ps(ad,ab);
}
static __attribute__((noinline)) void pack_seven(const float *b,int ld,float out[7][BP_STRIDE],float eta[7][16]) {
    for(int half=0;half<16;half+=8) {
        __m256 e[7]={0};
        for(int k=0;k<42;++k) {
            __m256 plain[7],lo[7],hi[7];
            seven(b+(84+k)*ld+half,ld,plain);
            seven(b+2*k*ld+half,ld,lo);
            seven(b+(2*k+1)*ld+half,ld,hi);
            #pragma GCC unroll 7
            for(int q=0;q<7;++q) {
                float *p=out[q]+48*k+half;
                _mm256_store_ps(p,plain[q]);_mm256_store_ps(p+16,lo[q]);_mm256_store_ps(p+32,hi[q]);
                e[q]=_mm256_fnmadd_ps(lo[q],hi[q],e[q]);
            }
        }
        for(int k=126;k<128;k++) {
            __m256 v[7];seven(b+k*ld+half,ld,v);
            for(int q=0;q<7;++q) _mm256_store_ps(out[q]+k*16+half,v[q]);
        }
        for(int q=0;q<7;++q) _mm256_store_ps(eta[q]+half,e[q]);
    }
}

static inline void combine_bias(const float *v,int stride,float *out,int step) {
    float s=v[0]+v[5*stride],t=s+v[6*stride];
    out[0]=v[0]+v[stride];
    out[step]=s+v[4*stride]+v[2*stride];
    out[2*step]=t-v[3*stride];
    out[3*step]=t+v[4*stride];
}
static __attribute__((noinline)) void strassen_256(const float *restrict a,int lda,const float *restrict b,int ldb,float *restrict c,int ldc){
 enum {h=128, rs=32, pitch=rs*128+16, pp=rs*16+16};
 static _Thread_local _Alignas(64) float left[7][pitch],rowsum[7][rs],p[7][pp];
 static _Thread_local _Alignas(64) float right[8][7][BP_STRIDE],eta[8][7][16];
 _Alignas(64) float col_adj[8][4][16], row_adj[4][rs];
 for(int base=0;base<128;base+=128){
    for(int jb=0;jb<8;++jb) pack_seven(b+base+jb*16,ldb,right[jb],eta[jb]);
    for(int jb=0;jb<8;++jb) for(int j=0;j<16;++j) combine_bias(&eta[jb][0][j],16,&col_adj[jb][0][j],16);
 for(int ii=0;ii<h;ii+=rs){
    for(int i=0;i<rs;++i) for(int k=0;k<h;k+=8){
        const float *v=a+(ii+i)*lda+k;
        __m256 aa=_mm256_loadu_ps(v),ab=_mm256_loadu_ps(v+h),ac=_mm256_loadu_ps(v+h*lda),ad=_mm256_loadu_ps(v+h*lda+h);
        __m256 s1=_mm256_add_ps(ac,ad),s2=_mm256_sub_ps(s1,aa);
        __m256 vals[7]={aa,ab,_mm256_sub_ps(ab,s2),ad,s1,s2,_mm256_sub_ps(aa,ac)};
        for(int q=0;q<7;++q) _mm256_store_ps(left[q]+i*h+k,vals[q]);
    }
    for(int q=0;q<7;++q) for(int i=0;i<rs;i+=4) xi_4rows_128(left[q]+i*h,rowsum[q]+i);
    for(int i=0;i<rs;++i) combine_bias(&rowsum[0][i],rs,&row_adj[0][i],rs);
    for(int jb=0;jb<8;++jb){
        int j=base+16*jb;
        for(int q=0;q<7;++q)
            multiply_one_panel(left[q],right[jb][q],p[q],16,rowsum[q],eta[jb][q],rs);
        for(int i=0;i<rs;++i) for(int t=0;t<16;t+=8){
            const int z=i*16+t,ij=(ii+i)*ldc+j+t;
            __m256 p0=_mm256_load_ps(p[0]+z),p4=_mm256_load_ps(p[4]+z);
            __m256 u2=_mm256_add_ps(p0,_mm256_load_ps(p[5]+z)),u3=_mm256_add_ps(u2,_mm256_load_ps(p[6]+z));
            _mm256_storeu_ps(c+ij,_mm256_add_ps(_mm256_add_ps(p0,_mm256_load_ps(p[1]+z)),_mm256_sub_ps(_mm256_load_ps(col_adj[jb][0]+t),_mm256_set1_ps(row_adj[0][i]))));
            _mm256_storeu_ps(c+ij+h,_mm256_add_ps(_mm256_add_ps(_mm256_add_ps(u2,p4),_mm256_load_ps(p[2]+z)),_mm256_sub_ps(_mm256_load_ps(col_adj[jb][1]+t),_mm256_set1_ps(row_adj[1][i]))));
            _mm256_storeu_ps(c+ij+h*ldc,_mm256_add_ps(_mm256_sub_ps(u3,_mm256_load_ps(p[3]+z)),_mm256_sub_ps(_mm256_load_ps(col_adj[jb][2]+t),_mm256_set1_ps(row_adj[2][i]))));
            _mm256_storeu_ps(c+ij+h*ldc+h,_mm256_add_ps(_mm256_add_ps(u3,p4),_mm256_sub_ps(_mm256_load_ps(col_adj[jb][3]+t),_mm256_set1_ps(row_adj[3][i]))));
        }
    }
 }
 }
}
static inline void mat_add_256(const float * restrict X, int ldx, const float * restrict Y, int ldy, float * restrict Z, int ldz) {
    for (int i = 0; i < 256; ++i) {
        const float *x = X + (size_t)i * ldx, *y = Y + (size_t)i * ldy;
        float *z = Z + (size_t)i * ldz;
        for (int j = 0; j < 256; j += 16) {
            _mm256_storeu_ps(z + j,     _mm256_add_ps(_mm256_loadu_ps(x + j),     _mm256_loadu_ps(y + j)));
            _mm256_storeu_ps(z + j + 8, _mm256_add_ps(_mm256_loadu_ps(x + j + 8), _mm256_loadu_ps(y + j + 8)));
        }
    }
}

static inline void mat_sub_256(const float * restrict X, int ldx, const float * restrict Y, int ldy, float * restrict Z, int ldz) {
    for (int i = 0; i < 256; ++i) {
        const float *x = X + (size_t)i * ldx, *y = Y + (size_t)i * ldy;
        float *z = Z + (size_t)i * ldz;
        for (int j = 0; j < 256; j += 16) {
            _mm256_storeu_ps(z + j,     _mm256_sub_ps(_mm256_loadu_ps(x + j),     _mm256_loadu_ps(y + j)));
            _mm256_storeu_ps(z + j + 8, _mm256_sub_ps(_mm256_loadu_ps(x + j + 8), _mm256_loadu_ps(y + j + 8)));
        }
    }
}


#endif
void challenge_gemm(const float *restrict a,const float *restrict b,float *restrict c,int m,int n,int k){
#if defined(__AVX2__) && defined(__FMA__)
    if (m==256 && n==256 && k==256){ strassen_256(a,256,b,256,c,256); return; }
#endif
    gemm_fallback(a,b,c,m,n,k);
}
