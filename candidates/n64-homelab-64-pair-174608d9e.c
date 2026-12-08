/* Based on Cinna Davis, AutoPrize #332 (https://autoprize.org/api/submission?id=332),
   extending kosters, AutoPrize #251 (https://autoprize.org/api/submission?id=251).
   This derivative pipelines packed B through ordinary and paired updates. */
#include <stddef.h>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>

static float Bp64[64 * 16] __attribute__((aligned(64)));
static float xi64[64] __attribute__((aligned(64)));
static float neg_eta64[16] __attribute__((aligned(64)));

static inline __attribute__((always_inline)) void compute_xi_4rows_k42(
    const float * restrict A, float * restrict out) {
    __m256 a0 = _mm256_loadu_ps(A +   0), a1 = _mm256_loadu_ps(A +  64);
    __m256 a2 = _mm256_loadu_ps(A + 128), a3 = _mm256_loadu_ps(A + 192);
    __m256 p01 = _mm256_mul_ps(_mm256_shuffle_ps(a0, a1, 0x88), _mm256_shuffle_ps(a0, a1, 0xDD));
    __m256 p23 = _mm256_mul_ps(_mm256_shuffle_ps(a2, a3, 0x88), _mm256_shuffle_ps(a2, a3, 0xDD));
    for (int k = 8; k < 40; k += 8) {
        a0 = _mm256_loadu_ps(A +   0 + k); a1 = _mm256_loadu_ps(A +  64 + k);
        a2 = _mm256_loadu_ps(A + 128 + k); a3 = _mm256_loadu_ps(A + 192 + k);
        p01 = _mm256_fmadd_ps(_mm256_shuffle_ps(a0, a1, 0x88), _mm256_shuffle_ps(a0, a1, 0xDD), p01);
        p23 = _mm256_fmadd_ps(_mm256_shuffle_ps(a2, a3, 0x88), _mm256_shuffle_ps(a2, a3, 0xDD), p23);
    }
    __m128 s01 = _mm_add_ps(_mm256_castps256_ps128(p01), _mm256_extractf128_ps(p01, 1));
    __m128 s23 = _mm_add_ps(_mm256_castps256_ps128(p23), _mm256_extractf128_ps(p23, 1));
    __m128 sum40 = _mm_add_ps(_mm_shuffle_ps(s01, s23, 0x88), _mm_shuffle_ps(s01, s23, 0xDD));

    __m128 t0 = _mm_castpd_ps(_mm_loadl_pd(_mm_setzero_pd(), (const double *)(A +  40)));
    t0 = _mm_castpd_ps(_mm_loadh_pd(_mm_castps_pd(t0), (const double *)(A + 104)));
    __m128 t1 = _mm_castpd_ps(_mm_loadl_pd(_mm_setzero_pd(), (const double *)(A + 168)));
    t1 = _mm_castpd_ps(_mm_loadh_pd(_mm_castps_pd(t1), (const double *)(A + 232)));
    __m128 res = _mm_fmadd_ps(_mm_shuffle_ps(t0, t1, 0x88), _mm_shuffle_ps(t0, t1, 0xDD), sum40);
    _mm_store_ps(out, res);
}

static __attribute__((noinline)) void pack_b_and_eta_64(const float *b) {
    __m256 e0[4]={0}, e1[4]={0};
    float *out=Bp64;
    for(int t=0;t<16;t+=8) {
      {
          const float *x=b+(t+0)*128,*y=x+64;
          __m256 a=_mm256_loadu_ps(x),h=_mm256_loadu_ps(x+8);
          __m256 d=_mm256_loadu_ps(y),w=_mm256_loadu_ps(y+8);
          e0[0]=_mm256_fnmadd_ps(a,d,e0[0]); e1[0]=_mm256_fnmadd_ps(h,w,e1[0]);
          __builtin_memcpy(out+0, b+(42+(t+0))*64,64);
          _mm256_store_ps(out+16,a); _mm256_store_ps(out+24,h);
          _mm256_store_ps(out+32,d); _mm256_store_ps(out+40,w);
      }
      {
          const float *x=b+(t+1)*128,*y=x+64;
          __m256 a=_mm256_loadu_ps(x),h=_mm256_loadu_ps(x+8);
          __m256 d=_mm256_loadu_ps(y),w=_mm256_loadu_ps(y+8);
          e0[1]=_mm256_fnmadd_ps(a,d,e0[1]); e1[1]=_mm256_fnmadd_ps(h,w,e1[1]);
          __builtin_memcpy(out+48, b+(42+(t+1))*64,64);
          _mm256_store_ps(out+64,a); _mm256_store_ps(out+72,h);
          _mm256_store_ps(out+80,d); _mm256_store_ps(out+88,w);
      }
      {
          const float *x=b+(t+2)*128,*y=x+64;
          __m256 a=_mm256_loadu_ps(x),h=_mm256_loadu_ps(x+8);
          __m256 d=_mm256_loadu_ps(y),w=_mm256_loadu_ps(y+8);
          e0[2]=_mm256_fnmadd_ps(a,d,e0[2]); e1[2]=_mm256_fnmadd_ps(h,w,e1[2]);
          __builtin_memcpy(out+96, b+(42+(t+2))*64,64);
          _mm256_store_ps(out+112,a); _mm256_store_ps(out+120,h);
          _mm256_store_ps(out+128,d); _mm256_store_ps(out+136,w);
      }
      {
          const float *x=b+(t+3)*128,*y=x+64;
          __m256 a=_mm256_loadu_ps(x),h=_mm256_loadu_ps(x+8);
          __m256 d=_mm256_loadu_ps(y),w=_mm256_loadu_ps(y+8);
          e0[3]=_mm256_fnmadd_ps(a,d,e0[3]); e1[3]=_mm256_fnmadd_ps(h,w,e1[3]);
          __builtin_memcpy(out+144, b+(42+(t+3))*64,64);
          _mm256_store_ps(out+160,a); _mm256_store_ps(out+168,h);
          _mm256_store_ps(out+176,d); _mm256_store_ps(out+184,w);
      }
      {
          const float *x=b+(t+4)*128,*y=x+64;
          __m256 a=_mm256_loadu_ps(x),h=_mm256_loadu_ps(x+8);
          __m256 d=_mm256_loadu_ps(y),w=_mm256_loadu_ps(y+8);
          e0[0]=_mm256_fnmadd_ps(a,d,e0[0]); e1[0]=_mm256_fnmadd_ps(h,w,e1[0]);
          __builtin_memcpy(out+192, b+(42+(t+4))*64,64);
          _mm256_store_ps(out+208,a); _mm256_store_ps(out+216,h);
          _mm256_store_ps(out+224,d); _mm256_store_ps(out+232,w);
      }
      {
          const float *x=b+(t+5)*128,*y=x+64;
          __m256 a=_mm256_loadu_ps(x),h=_mm256_loadu_ps(x+8);
          __m256 d=_mm256_loadu_ps(y),w=_mm256_loadu_ps(y+8);
          e0[1]=_mm256_fnmadd_ps(a,d,e0[1]); e1[1]=_mm256_fnmadd_ps(h,w,e1[1]);
          __builtin_memcpy(out+240, b+(42+(t+5))*64,64);
          _mm256_store_ps(out+256,a); _mm256_store_ps(out+264,h);
          _mm256_store_ps(out+272,d); _mm256_store_ps(out+280,w);
      }
      {
          const float *x=b+(t+6)*128,*y=x+64;
          __m256 a=_mm256_loadu_ps(x),h=_mm256_loadu_ps(x+8);
          __m256 d=_mm256_loadu_ps(y),w=_mm256_loadu_ps(y+8);
          e0[2]=_mm256_fnmadd_ps(a,d,e0[2]); e1[2]=_mm256_fnmadd_ps(h,w,e1[2]);
          __builtin_memcpy(out+288, b+(42+(t+6))*64,64);
          _mm256_store_ps(out+304,a); _mm256_store_ps(out+312,h);
          _mm256_store_ps(out+320,d); _mm256_store_ps(out+328,w);
      }
      {
          const float *x=b+(t+7)*128,*y=x+64;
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
          const float *x=b+(16)*128,*y=x+64;
          __m256 a=_mm256_loadu_ps(x),h=_mm256_loadu_ps(x+8);
          __m256 d=_mm256_loadu_ps(y),w=_mm256_loadu_ps(y+8);
          e0[0]=_mm256_fnmadd_ps(a,d,e0[0]); e1[0]=_mm256_fnmadd_ps(h,w,e1[0]);
          __builtin_memcpy(out+0, b+(42+(16))*64,64);
          _mm256_store_ps(out+16,a); _mm256_store_ps(out+24,h);
          _mm256_store_ps(out+32,d); _mm256_store_ps(out+40,w);
      }
      {
          const float *x=b+(17)*128,*y=x+64;
          __m256 a=_mm256_loadu_ps(x),h=_mm256_loadu_ps(x+8);
          __m256 d=_mm256_loadu_ps(y),w=_mm256_loadu_ps(y+8);
          e0[1]=_mm256_fnmadd_ps(a,d,e0[1]); e1[1]=_mm256_fnmadd_ps(h,w,e1[1]);
          __builtin_memcpy(out+48, b+(42+(17))*64,64);
          _mm256_store_ps(out+64,a); _mm256_store_ps(out+72,h);
          _mm256_store_ps(out+80,d); _mm256_store_ps(out+88,w);
      }
      {
          const float *x=b+(18)*128,*y=x+64;
          __m256 a=_mm256_loadu_ps(x),h=_mm256_loadu_ps(x+8);
          __m256 d=_mm256_loadu_ps(y),w=_mm256_loadu_ps(y+8);
          e0[2]=_mm256_fnmadd_ps(a,d,e0[2]); e1[2]=_mm256_fnmadd_ps(h,w,e1[2]);
          __builtin_memcpy(out+96, b+(42+(18))*64,64);
          _mm256_store_ps(out+112,a); _mm256_store_ps(out+120,h);
          _mm256_store_ps(out+128,d); _mm256_store_ps(out+136,w);
      }
      {
          const float *x=b+(19)*128,*y=x+64;
          __m256 a=_mm256_loadu_ps(x),h=_mm256_loadu_ps(x+8);
          __m256 d=_mm256_loadu_ps(y),w=_mm256_loadu_ps(y+8);
          e0[3]=_mm256_fnmadd_ps(a,d,e0[3]); e1[3]=_mm256_fnmadd_ps(h,w,e1[3]);
          __builtin_memcpy(out+144, b+(42+(19))*64,64);
          _mm256_store_ps(out+160,a); _mm256_store_ps(out+168,h);
          _mm256_store_ps(out+176,d); _mm256_store_ps(out+184,w);
      }
      {
          const float *x=b+(20)*128,*y=x+64;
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

/* ymm0..7 accumulate a 4x16 tile, ymm8/9 carry ordinary B,
   and ymm10..13 receive paired B while the ordinary FMAs issue. */
#define PAIR64(sa, pa, po, next) \
    "vbroadcastss " #sa "+0(%[as]), %%ymm12\n\t" \
    "vbroadcastss " #sa "+256(%[as]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss " #sa "+512(%[as]), %%ymm14\n\t" \
    "vmovaps " #po "+64(%[bp]), %%ymm10\n\t" \
    "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss " #sa "+768(%[as]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t" \
    "vmovaps " #po "+96(%[bp]), %%ymm11\n\t" \
    "vmovaps " #po "(%[bp]), %%ymm12\n\t" \
    "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t" \
    "vmovaps " #po "+32(%[bp]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t" \
    "vbroadcastss 0+" #pa "(%[at]), %%ymm14\n\t" \
    "vbroadcastss 0+" #pa "+4(%[at]), %%ymm15\n\t" \
    "vaddps %%ymm10, %%ymm14, %%ymm8\n\t" \
    "vaddps %%ymm12, %%ymm15, %%ymm9\n\t" \
    "vaddps %%ymm11, %%ymm14, %%ymm14\n\t" \
    "vaddps %%ymm13, %%ymm15, %%ymm15\n\t" \
    "vfmadd231ps %%ymm9, %%ymm8, %%ymm0\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm1\n\t" \
    "vbroadcastss 256+" #pa "(%[at]), %%ymm14\n\t" \
    "vbroadcastss 256+" #pa "+4(%[at]), %%ymm15\n\t" \
    "vaddps %%ymm10, %%ymm14, %%ymm8\n\t" \
    "vaddps %%ymm12, %%ymm15, %%ymm9\n\t" \
    "vaddps %%ymm11, %%ymm14, %%ymm14\n\t" \
    "vaddps %%ymm13, %%ymm15, %%ymm15\n\t" \
    "vfmadd231ps %%ymm9, %%ymm8, %%ymm2\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm3\n\t" \
    "vbroadcastss 512+" #pa "(%[at]), %%ymm14\n\t" \
    "vbroadcastss 512+" #pa "+4(%[at]), %%ymm15\n\t" \
    "vaddps %%ymm10, %%ymm14, %%ymm8\n\t" \
    "vaddps %%ymm12, %%ymm15, %%ymm9\n\t" \
    "vaddps %%ymm11, %%ymm14, %%ymm14\n\t" \
    "vaddps %%ymm13, %%ymm15, %%ymm15\n\t" \
    "vfmadd231ps %%ymm9, %%ymm8, %%ymm4\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm5\n\t" \
    "vbroadcastss 768+" #pa "(%[at]), %%ymm14\n\t" \
    "vbroadcastss 768+" #pa "+4(%[at]), %%ymm15\n\t" \
    "vaddps %%ymm10, %%ymm14, %%ymm10\n\t" \
    "vmovaps " #next "(%[bp]), %%ymm8\n\t" \
    "vaddps %%ymm12, %%ymm15, %%ymm12\n\t" \
    "vaddps %%ymm11, %%ymm14, %%ymm11\n\t" \
    "vmovaps " #next "+32(%[bp]), %%ymm9\n\t" \
    "vaddps %%ymm13, %%ymm15, %%ymm13\n\t" \
    "vfmadd231ps %%ymm12, %%ymm10, %%ymm6\n\t" \
    "vfmadd231ps %%ymm13, %%ymm11, %%ymm7\n\t"

#define PAIR64_TAIL(sa, pa, po, next) \
    "vbroadcastss " #sa "+0(%[as]), %%ymm12\n\t" \
    "vbroadcastss " #sa "+256(%[as]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss " #sa "+512(%[as]), %%ymm14\n\t" \
    "vmovaps " #po "+64(%[bp]), %%ymm10\n\t" \
    "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss " #sa "+768(%[as]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t" \
    "vmovaps " #po "+96(%[bp]), %%ymm11\n\t" \
    "vmovaps " #po "(%[bp]), %%ymm12\n\t" \
    "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t" \
    "vmovaps " #po "+32(%[bp]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t" \
    "vbroadcastss 0+" #pa "(%[at]), %%ymm14\n\t" \
    "vbroadcastss 0+" #pa "+4(%[at]), %%ymm15\n\t" \
    "vaddps %%ymm10, %%ymm14, %%ymm8\n\t" \
    "vaddps %%ymm12, %%ymm15, %%ymm9\n\t" \
    "vaddps %%ymm11, %%ymm14, %%ymm14\n\t" \
    "vaddps %%ymm13, %%ymm15, %%ymm15\n\t" \
    "vfmadd231ps %%ymm9, %%ymm8, %%ymm0\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm1\n\t" \
    "vbroadcastss 256+" #pa "(%[at]), %%ymm14\n\t" \
    "vbroadcastss 256+" #pa "+4(%[at]), %%ymm15\n\t" \
    "vaddps %%ymm10, %%ymm14, %%ymm8\n\t" \
    "vaddps %%ymm12, %%ymm15, %%ymm9\n\t" \
    "vaddps %%ymm11, %%ymm14, %%ymm14\n\t" \
    "vaddps %%ymm13, %%ymm15, %%ymm15\n\t" \
    "vfmadd231ps %%ymm9, %%ymm8, %%ymm2\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm3\n\t" \
    "vbroadcastss 512+" #pa "(%[at]), %%ymm14\n\t" \
    "vbroadcastss 512+" #pa "+4(%[at]), %%ymm15\n\t" \
    "vaddps %%ymm10, %%ymm14, %%ymm8\n\t" \
    "vaddps %%ymm12, %%ymm15, %%ymm9\n\t" \
    "vaddps %%ymm11, %%ymm14, %%ymm14\n\t" \
    "vaddps %%ymm13, %%ymm15, %%ymm15\n\t" \
    "vfmadd231ps %%ymm9, %%ymm8, %%ymm4\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm5\n\t" \
    "vbroadcastss 768+" #pa "(%[at]), %%ymm14\n\t" \
    "vbroadcastss 768+" #pa "+4(%[at]), %%ymm15\n\t" \
    "vaddps %%ymm10, %%ymm14, %%ymm10\n\t" \
    "vaddps %%ymm12, %%ymm15, %%ymm12\n\t" \
    "vaddps %%ymm11, %%ymm14, %%ymm11\n\t" \
    "vaddps %%ymm13, %%ymm15, %%ymm13\n\t" \
    "vfmadd231ps %%ymm12, %%ymm10, %%ymm6\n\t" \
    "vmovaps " #next "(%[bp]), %%ymm10\n\t" \
    "vfmadd231ps %%ymm13, %%ymm11, %%ymm7\n\t" \
    "vmovaps " #next "+32(%[bp]), %%ymm11\n\t"

#define ORDINARY64_TAIL(sa, next) \
    "vbroadcastss " #sa "+0(%[as]), %%ymm12\n\t" \
    "vbroadcastss " #sa "+256(%[as]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm10, %%ymm12, %%ymm0\n\t" \
    "vmovaps " #next "(%[bp]), %%ymm8\n\t" \
    "vbroadcastss " #sa "+512(%[as]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm11, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss " #sa "+768(%[as]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm10, %%ymm13, %%ymm2\n\t" \
    "vmovaps " #next "+32(%[bp]), %%ymm9\n\t" \
    "vfmadd231ps %%ymm11, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"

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
            ptrdiff_t icnt = 16, gcnt;
            __asm__ __volatile__ (
                "vmovaps 0(%[bp]), %%ymm8\n\t"
                "vmovaps 32(%[bp]), %%ymm9\n\t"
                ".p2align 5\n\t" "2:\n\t"
                "vmovaps   0(%[ne]), %%ymm10\n\t"  "vmovaps  32(%[ne]), %%ymm11\n\t"
                "vbroadcastss  0(%[xp]), %%ymm12\n\t" "vbroadcastss  4(%[xp]), %%ymm13\n\t"
                "vsubps %%ymm12, %%ymm10, %%ymm0\n\t" "vsubps %%ymm12, %%ymm11, %%ymm1\n\t"
                "vbroadcastss  8(%[xp]), %%ymm14\n\t"
                "vsubps %%ymm13, %%ymm10, %%ymm2\n\t" "vsubps %%ymm13, %%ymm11, %%ymm3\n\t"
                "vbroadcastss 12(%[xp]), %%ymm15\n\t"
                "vsubps %%ymm14, %%ymm10, %%ymm4\n\t" "vsubps %%ymm14, %%ymm11, %%ymm5\n\t"
                "vsubps %%ymm15, %%ymm10, %%ymm6\n\t" "vsubps %%ymm15, %%ymm11, %%ymm7\n\t"
                "movq $5, %[gcnt]\n\t"
                ".p2align 5\n\t" "1:\n\t"
                PAIR64(0, 0, 64, 192) PAIR64(4, 8, 256, 384)
                PAIR64(8, 16, 448, 576)
                PAIR64(12, 24, 640, 768)
                "addq $32, %[at]\n\t"
                "addq $16, %[as]\n\t"
                "addq $768, %[bp]\n\t"
                "decq %[gcnt]\n\t"
                "jnz 1b\n\t"
                PAIR64_TAIL(0, 0, 64, 192)
                ORDINARY64_TAIL(4, -3840)
                "vmovups %%ymm0,   0(%[cp])\n\t" "vmovups %%ymm1,  32(%[cp])\n\t"
                "vmovups %%ymm2, 256(%[cp])\n\t" "vmovups %%ymm3, 288(%[cp])\n\t"
                "vmovups %%ymm4, 512(%[cp])\n\t" "vmovups %%ymm5, 544(%[cp])\n\t"
                "vmovups %%ymm6, 768(%[cp])\n\t" "vmovups %%ymm7, 800(%[cp])\n\t"
                "addq $864, %[at]\n\t" "addq $944, %[as]\n\t" "subq $3840, %[bp]\n\t"
                "addq $16,  %[xp]\n\t" "addq $1024, %[cp]\n\t"
                "decq %[icnt]\n\t" "jnz 2b\n\t"
                : [at] "+&r"(at), [as] "+&r"(as), [bp] "+&r"(bp), [xp] "+&r"(xp), [cp] "+&r"(cp), [icnt] "+&r"(icnt), [gcnt] "=&r"(gcnt)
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
