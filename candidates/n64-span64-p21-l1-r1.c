/* Davis. Couple k with k+21 for the first 21 depth terms, allowing contiguous SIMD dot products for the shared row and column corrections. */
/* Extends kosters, AutoPrize #251, https://autoprize.org/api/submission?id=251. Davis version: striped correction reduction and unrolled packed-panel construction, advance-load paired B vectors during ordinary multiply. */
#include <stddef.h>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>

static float Bp64[64 * 16] __attribute__((aligned(64)));
static float xi64[64] __attribute__((aligned(64)));
static float neg_eta64[16] __attribute__((aligned(64)));

static inline __attribute__((always_inline)) void compute_xi_4rows_k42(
    const float * restrict A, float * restrict out) {
    const __m256 mask=_mm256_castsi256_ps(_mm256_setr_epi32(-1,-1,-1,-1,-1,0,0,0));
    __m256 v0=_mm256_mul_ps(_mm256_loadu_ps(A+0),_mm256_loadu_ps(A+21));
    v0=_mm256_fmadd_ps(_mm256_loadu_ps(A+8),_mm256_loadu_ps(A+29),v0);
    v0=_mm256_fmadd_ps(_mm256_and_ps(mask,_mm256_loadu_ps(A+16)),_mm256_loadu_ps(A+37),v0);
    __m256 v1=_mm256_mul_ps(_mm256_loadu_ps(A+64),_mm256_loadu_ps(A+85));
    v1=_mm256_fmadd_ps(_mm256_loadu_ps(A+72),_mm256_loadu_ps(A+93),v1);
    v1=_mm256_fmadd_ps(_mm256_and_ps(mask,_mm256_loadu_ps(A+80)),_mm256_loadu_ps(A+101),v1);
    __m256 v2=_mm256_mul_ps(_mm256_loadu_ps(A+128),_mm256_loadu_ps(A+149));
    v2=_mm256_fmadd_ps(_mm256_loadu_ps(A+136),_mm256_loadu_ps(A+157),v2);
    v2=_mm256_fmadd_ps(_mm256_and_ps(mask,_mm256_loadu_ps(A+144)),_mm256_loadu_ps(A+165),v2);
    __m256 v3=_mm256_mul_ps(_mm256_loadu_ps(A+192),_mm256_loadu_ps(A+213));
    v3=_mm256_fmadd_ps(_mm256_loadu_ps(A+200),_mm256_loadu_ps(A+221),v3);
    v3=_mm256_fmadd_ps(_mm256_and_ps(mask,_mm256_loadu_ps(A+208)),_mm256_loadu_ps(A+229),v3);
    __m128 t0=_mm_add_ps(_mm256_castps256_ps128(v0),_mm256_extractf128_ps(v0,1));
    __m128 t1=_mm_add_ps(_mm256_castps256_ps128(v1),_mm256_extractf128_ps(v1,1));
    __m128 t2=_mm_add_ps(_mm256_castps256_ps128(v2),_mm256_extractf128_ps(v2,1));
    __m128 t3=_mm_add_ps(_mm256_castps256_ps128(v3),_mm256_extractf128_ps(v3,1));
    _MM_TRANSPOSE4_PS(t0,t1,t2,t3);_mm_store_ps(out,_mm_add_ps(_mm_add_ps(t0,t1),_mm_add_ps(t2,t3)));
}
static __attribute__((noinline)) void pack_b_and_eta_64(const float *b) {
    __m256 e0[4]={0}, e1[4]={0};
    float *out=Bp64;
    for(int t=0;t<16;t+=8) {
      {
          const float *x=b+(t+0)*64,*y=x+1344;
          __m256 a=_mm256_loadu_ps(x),h=_mm256_loadu_ps(x+8);
          __m256 d=_mm256_loadu_ps(y),w=_mm256_loadu_ps(y+8);
          e0[0]=_mm256_fnmadd_ps(a,d,e0[0]); e1[0]=_mm256_fnmadd_ps(h,w,e1[0]);
          __builtin_memcpy(out+0, b+(42+(t+0))*64,64);
          _mm256_store_ps(out+16,a); _mm256_store_ps(out+24,h);
          _mm256_store_ps(out+32,d); _mm256_store_ps(out+40,w);
      }
      {
          const float *x=b+(t+1)*64,*y=x+1344;
          __m256 a=_mm256_loadu_ps(x),h=_mm256_loadu_ps(x+8);
          __m256 d=_mm256_loadu_ps(y),w=_mm256_loadu_ps(y+8);
          e0[1]=_mm256_fnmadd_ps(a,d,e0[1]); e1[1]=_mm256_fnmadd_ps(h,w,e1[1]);
          __builtin_memcpy(out+48, b+(42+(t+1))*64,64);
          _mm256_store_ps(out+64,a); _mm256_store_ps(out+72,h);
          _mm256_store_ps(out+80,d); _mm256_store_ps(out+88,w);
      }
      {
          const float *x=b+(t+2)*64,*y=x+1344;
          __m256 a=_mm256_loadu_ps(x),h=_mm256_loadu_ps(x+8);
          __m256 d=_mm256_loadu_ps(y),w=_mm256_loadu_ps(y+8);
          e0[2]=_mm256_fnmadd_ps(a,d,e0[2]); e1[2]=_mm256_fnmadd_ps(h,w,e1[2]);
          __builtin_memcpy(out+96, b+(42+(t+2))*64,64);
          _mm256_store_ps(out+112,a); _mm256_store_ps(out+120,h);
          _mm256_store_ps(out+128,d); _mm256_store_ps(out+136,w);
      }
      {
          const float *x=b+(t+3)*64,*y=x+1344;
          __m256 a=_mm256_loadu_ps(x),h=_mm256_loadu_ps(x+8);
          __m256 d=_mm256_loadu_ps(y),w=_mm256_loadu_ps(y+8);
          e0[3]=_mm256_fnmadd_ps(a,d,e0[3]); e1[3]=_mm256_fnmadd_ps(h,w,e1[3]);
          __builtin_memcpy(out+144, b+(42+(t+3))*64,64);
          _mm256_store_ps(out+160,a); _mm256_store_ps(out+168,h);
          _mm256_store_ps(out+176,d); _mm256_store_ps(out+184,w);
      }
      {
          const float *x=b+(t+4)*64,*y=x+1344;
          __m256 a=_mm256_loadu_ps(x),h=_mm256_loadu_ps(x+8);
          __m256 d=_mm256_loadu_ps(y),w=_mm256_loadu_ps(y+8);
          e0[0]=_mm256_fnmadd_ps(a,d,e0[0]); e1[0]=_mm256_fnmadd_ps(h,w,e1[0]);
          __builtin_memcpy(out+192, b+(42+(t+4))*64,64);
          _mm256_store_ps(out+208,a); _mm256_store_ps(out+216,h);
          _mm256_store_ps(out+224,d); _mm256_store_ps(out+232,w);
      }
      {
          const float *x=b+(t+5)*64,*y=x+1344;
          __m256 a=_mm256_loadu_ps(x),h=_mm256_loadu_ps(x+8);
          __m256 d=_mm256_loadu_ps(y),w=_mm256_loadu_ps(y+8);
          e0[1]=_mm256_fnmadd_ps(a,d,e0[1]); e1[1]=_mm256_fnmadd_ps(h,w,e1[1]);
          __builtin_memcpy(out+240, b+(42+(t+5))*64,64);
          _mm256_store_ps(out+256,a); _mm256_store_ps(out+264,h);
          _mm256_store_ps(out+272,d); _mm256_store_ps(out+280,w);
      }
      {
          const float *x=b+(t+6)*64,*y=x+1344;
          __m256 a=_mm256_loadu_ps(x),h=_mm256_loadu_ps(x+8);
          __m256 d=_mm256_loadu_ps(y),w=_mm256_loadu_ps(y+8);
          e0[2]=_mm256_fnmadd_ps(a,d,e0[2]); e1[2]=_mm256_fnmadd_ps(h,w,e1[2]);
          __builtin_memcpy(out+288, b+(42+(t+6))*64,64);
          _mm256_store_ps(out+304,a); _mm256_store_ps(out+312,h);
          _mm256_store_ps(out+320,d); _mm256_store_ps(out+328,w);
      }
      {
          const float *x=b+(t+7)*64,*y=x+1344;
          __m256 a=_mm256_loadu_ps(x),h=_mm256_loadu_ps(x+8);
          __m256 d=_mm256_loadu_ps(y),w=_mm256_loadu_ps(y+8);
          e0[3]=_mm256_fnmadd_ps(a,d,e0[3]); e1[3]=_mm256_fnmadd_ps(h,w,e1[3]);
          __builtin_memcpy(out+336, b+(42+(t+7))*64,64);
          _mm256_store_ps(out+352,a); _mm256_store_ps(out+360,h);
          _mm256_store_ps(out+368,d); _mm256_store_ps(out+376,w);
      }
      out+=384;
    }
      {
          const float *x=b+(16)*64,*y=x+1344;
          __m256 a=_mm256_loadu_ps(x),h=_mm256_loadu_ps(x+8);
          __m256 d=_mm256_loadu_ps(y),w=_mm256_loadu_ps(y+8);
          e0[0]=_mm256_fnmadd_ps(a,d,e0[0]); e1[0]=_mm256_fnmadd_ps(h,w,e1[0]);
          __builtin_memcpy(out+0, b+(42+(16))*64,64);
          _mm256_store_ps(out+16,a); _mm256_store_ps(out+24,h);
          _mm256_store_ps(out+32,d); _mm256_store_ps(out+40,w);
      }
      {
          const float *x=b+(17)*64,*y=x+1344;
          __m256 a=_mm256_loadu_ps(x),h=_mm256_loadu_ps(x+8);
          __m256 d=_mm256_loadu_ps(y),w=_mm256_loadu_ps(y+8);
          e0[1]=_mm256_fnmadd_ps(a,d,e0[1]); e1[1]=_mm256_fnmadd_ps(h,w,e1[1]);
          __builtin_memcpy(out+48, b+(42+(17))*64,64);
          _mm256_store_ps(out+64,a); _mm256_store_ps(out+72,h);
          _mm256_store_ps(out+80,d); _mm256_store_ps(out+88,w);
      }
      {
          const float *x=b+(18)*64,*y=x+1344;
          __m256 a=_mm256_loadu_ps(x),h=_mm256_loadu_ps(x+8);
          __m256 d=_mm256_loadu_ps(y),w=_mm256_loadu_ps(y+8);
          e0[2]=_mm256_fnmadd_ps(a,d,e0[2]); e1[2]=_mm256_fnmadd_ps(h,w,e1[2]);
          __builtin_memcpy(out+96, b+(42+(18))*64,64);
          _mm256_store_ps(out+112,a); _mm256_store_ps(out+120,h);
          _mm256_store_ps(out+128,d); _mm256_store_ps(out+136,w);
      }
      {
          const float *x=b+(19)*64,*y=x+1344;
          __m256 a=_mm256_loadu_ps(x),h=_mm256_loadu_ps(x+8);
          __m256 d=_mm256_loadu_ps(y),w=_mm256_loadu_ps(y+8);
          e0[3]=_mm256_fnmadd_ps(a,d,e0[3]); e1[3]=_mm256_fnmadd_ps(h,w,e1[3]);
          __builtin_memcpy(out+144, b+(42+(19))*64,64);
          _mm256_store_ps(out+160,a); _mm256_store_ps(out+168,h);
          _mm256_store_ps(out+176,d); _mm256_store_ps(out+184,w);
      }
      {
          const float *x=b+(20)*64,*y=x+1344;
          __m256 a=_mm256_loadu_ps(x),h=_mm256_loadu_ps(x+8);
          __m256 d=_mm256_loadu_ps(y),w=_mm256_loadu_ps(y+8);
          e0[0]=_mm256_fnmadd_ps(a,d,e0[0]); e1[0]=_mm256_fnmadd_ps(h,w,e1[0]);
          __builtin_memcpy(out+192, b+(42+(20))*64,64);
          _mm256_store_ps(out+208,a); _mm256_store_ps(out+216,h);
          _mm256_store_ps(out+224,d); _mm256_store_ps(out+232,w);
      }
    for(int t=63;t<64;++t) __builtin_memcpy(Bp64+16*t,b+t*64,64);
    _mm256_store_ps(neg_eta64+0,_mm256_add_ps(_mm256_add_ps(_mm256_add_ps(e0[0],e0[1]),e0[2]),e0[3]));
    _mm256_store_ps(neg_eta64+8,_mm256_add_ps(_mm256_add_ps(_mm256_add_ps(e1[0],e1[1]),e1[2]),e1[3]));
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
    "vbroadcastss " #ro "+" #oa "+84(%[at]), %%ymm13\n\t" \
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
        for (int i = 0; i < 64; i += 4) compute_xi_4rows_k42(A + i * 64, xi64 + i);

        #pragma GCC unroll 1
        for (int jc = 0; jc < 64; jc += 16) {
            pack_b_and_eta_64(B + jc);
            const float *at = A, *as = A + 42, *bp = Bp64, *xp = xi64;
            float *cp = C + jc;
            ptrdiff_t icnt = 16, gcnt = 0;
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
                BOTH_64(0,0,0,64) BOTH_64(4,192,4,256)
                BOTH_64(8,384,8,448) BOTH_64(12,576,12,640)
                "addq $16, %[at]\n\t" "addq $16,  %[as]\n\t" "addq $768, %[bp]\n\t"
                "decq %[gcnt]\n\t" "jnz 1b\n\t"
                BOTH_64(0,0,0,64) STD64_K(4, 192)
                "vmovups %%ymm0,   0(%[cp])\n\t" "vmovups %%ymm1,  32(%[cp])\n\t"
                "vmovups %%ymm2, 256(%[cp])\n\t" "vmovups %%ymm3, 288(%[cp])\n\t"
                "vmovups %%ymm4, 512(%[cp])\n\t" "vmovups %%ymm5, 544(%[cp])\n\t"
                "vmovups %%ymm6, 768(%[cp])\n\t" "vmovups %%ymm7, 800(%[cp])\n\t"
                "addq $944, %[at]\n\t" "addq $944, %[as]\n\t" "subq $3840, %[bp]\n\t"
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
