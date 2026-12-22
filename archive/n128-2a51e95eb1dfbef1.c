/* Extends rpinho, AutoPrize #155, https://autoprize.org/api/submission?id=155. Davis version: striped correction reduction and unrolled packed-panel construction, advance-load paired B vectors during ordinary multiply, fused row-tile traversal. */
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

static float Bp128[128 * 16] __attribute__((aligned(64)));
static float xi128[128] __attribute__((aligned(64)));
static float neg_eta128[16] __attribute__((aligned(64)));

static inline __attribute__((always_inline)) void compute_xi_4rows_k84(
    const float * restrict A, float * restrict out) {
    __m256 a0 = _mm256_loadu_ps(A +   0), a1 = _mm256_loadu_ps(A + 128);
    __m256 a2 = _mm256_loadu_ps(A + 256), a3 = _mm256_loadu_ps(A + 384);
    __m256 p01 = _mm256_mul_ps(_mm256_shuffle_ps(a0, a1, 0x88), _mm256_shuffle_ps(a0, a1, 0xDD));
    __m256 p23 = _mm256_mul_ps(_mm256_shuffle_ps(a2, a3, 0x88), _mm256_shuffle_ps(a2, a3, 0xDD));

    for (int k = 8; k < 80; k += 8) {
        a0 = _mm256_loadu_ps(A +   0 + k); a1 = _mm256_loadu_ps(A + 128 + k);
        a2 = _mm256_loadu_ps(A + 256 + k); a3 = _mm256_loadu_ps(A + 384 + k);
        p01 = _mm256_fmadd_ps(_mm256_shuffle_ps(a0, a1, 0x88), _mm256_shuffle_ps(a0, a1, 0xDD), p01);
        p23 = _mm256_fmadd_ps(_mm256_shuffle_ps(a2, a3, 0x88), _mm256_shuffle_ps(a2, a3, 0xDD), p23);
    }
    __m128 s01 = _mm_add_ps(_mm256_castps256_ps128(p01), _mm256_extractf128_ps(p01, 1));
    __m128 s23 = _mm_add_ps(_mm256_castps256_ps128(p23), _mm256_extractf128_ps(p23, 1));

    /* Pairs (80,81) and (82,83) */
    __m128 t0 = _mm_loadu_ps(A +   0 + 80), t1 = _mm_loadu_ps(A + 128 + 80);
    __m128 t2 = _mm_loadu_ps(A + 256 + 80), t3 = _mm_loadu_ps(A + 384 + 80);
    s01 = _mm_fmadd_ps(_mm_shuffle_ps(t0, t1, 0x88), _mm_shuffle_ps(t0, t1, 0xDD), s01);
    s23 = _mm_fmadd_ps(_mm_shuffle_ps(t2, t3, 0x88), _mm_shuffle_ps(t2, t3, 0xDD), s23);

    __m128 res = _mm_add_ps(_mm_shuffle_ps(s01, s23, 0x88), _mm_shuffle_ps(s01, s23, 0xDD));
    _mm_store_ps(out, res);
}

static __attribute__((noinline)) void pack_b_and_eta_128(const float *b) {
    __m256 e0[2]={0}, e1[2]={0};
    float *out=Bp128;
    for(int t=0;t<40;t+=4) {
      {
          const float *x=b+(t+0)*256,*y=x+128;
          __m256 a=_mm256_loadu_ps(x),h=_mm256_loadu_ps(x+8);
          __m256 d=_mm256_loadu_ps(y),w=_mm256_loadu_ps(y+8);
          e0[0]=_mm256_fnmadd_ps(a,d,e0[0]); e1[0]=_mm256_fnmadd_ps(h,w,e1[0]);
          __builtin_memcpy(out+0, b+(84+(t+0))*128,64);
          _mm256_store_ps(out+16,a); _mm256_store_ps(out+24,h);
          _mm256_store_ps(out+32,d); _mm256_store_ps(out+40,w);
      }
      {
          const float *x=b+(t+1)*256,*y=x+128;
          __m256 a=_mm256_loadu_ps(x),h=_mm256_loadu_ps(x+8);
          __m256 d=_mm256_loadu_ps(y),w=_mm256_loadu_ps(y+8);
          e0[1]=_mm256_fnmadd_ps(a,d,e0[1]); e1[1]=_mm256_fnmadd_ps(h,w,e1[1]);
          __builtin_memcpy(out+48, b+(84+(t+1))*128,64);
          _mm256_store_ps(out+64,a); _mm256_store_ps(out+72,h);
          _mm256_store_ps(out+80,d); _mm256_store_ps(out+88,w);
      }
      {
          const float *x=b+(t+2)*256,*y=x+128;
          __m256 a=_mm256_loadu_ps(x),h=_mm256_loadu_ps(x+8);
          __m256 d=_mm256_loadu_ps(y),w=_mm256_loadu_ps(y+8);
          e0[0]=_mm256_fnmadd_ps(a,d,e0[0]); e1[0]=_mm256_fnmadd_ps(h,w,e1[0]);
          __builtin_memcpy(out+96, b+(84+(t+2))*128,64);
          _mm256_store_ps(out+112,a); _mm256_store_ps(out+120,h);
          _mm256_store_ps(out+128,d); _mm256_store_ps(out+136,w);
      }
      {
          const float *x=b+(t+3)*256,*y=x+128;
          __m256 a=_mm256_loadu_ps(x),h=_mm256_loadu_ps(x+8);
          __m256 d=_mm256_loadu_ps(y),w=_mm256_loadu_ps(y+8);
          e0[1]=_mm256_fnmadd_ps(a,d,e0[1]); e1[1]=_mm256_fnmadd_ps(h,w,e1[1]);
          __builtin_memcpy(out+144, b+(84+(t+3))*128,64);
          _mm256_store_ps(out+160,a); _mm256_store_ps(out+168,h);
          _mm256_store_ps(out+176,d); _mm256_store_ps(out+184,w);
      }
      out+=192;
    }
      {
          const float *x=b+(40)*256,*y=x+128;
          __m256 a=_mm256_loadu_ps(x),h=_mm256_loadu_ps(x+8);
          __m256 d=_mm256_loadu_ps(y),w=_mm256_loadu_ps(y+8);
          e0[0]=_mm256_fnmadd_ps(a,d,e0[0]); e1[0]=_mm256_fnmadd_ps(h,w,e1[0]);
          __builtin_memcpy(out+0, b+(84+(40))*128,64);
          _mm256_store_ps(out+16,a); _mm256_store_ps(out+24,h);
          _mm256_store_ps(out+32,d); _mm256_store_ps(out+40,w);
      }
      {
          const float *x=b+(41)*256,*y=x+128;
          __m256 a=_mm256_loadu_ps(x),h=_mm256_loadu_ps(x+8);
          __m256 d=_mm256_loadu_ps(y),w=_mm256_loadu_ps(y+8);
          e0[1]=_mm256_fnmadd_ps(a,d,e0[1]); e1[1]=_mm256_fnmadd_ps(h,w,e1[1]);
          __builtin_memcpy(out+48, b+(84+(41))*128,64);
          _mm256_store_ps(out+64,a); _mm256_store_ps(out+72,h);
          _mm256_store_ps(out+80,d); _mm256_store_ps(out+88,w);
      }
    for(int t=126;t<128;++t) __builtin_memcpy(Bp128+16*t,b+t*128,64);
    _mm256_store_ps(neg_eta128+0,_mm256_add_ps(e0[0],e0[1]));
    _mm256_store_ps(neg_eta128+8,_mm256_add_ps(e1[0],e1[1]));
}

#endif

__attribute__((aligned(64)))
void challenge_gemm(const float * restrict A, const float * restrict B, float * restrict C,
                    int M, int N, int K) {
#if defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 128) | (N ^ 128) | (K ^ 128)) == 0, 1)) {
        for (int i = 0; i < 128; i += 4) {
            compute_xi_4rows_k84(A + i * 128, xi128 + i);
        }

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

#define BOTH_128(sa,so,pa,po) \
            "vmovaps " #so "(%[bp]),    %%ymm8\n\t" \
            "vmovaps " #so "+32(%[bp]), %%ymm9\n\t" \
            "vbroadcastss " #sa "(%[as]),      %%ymm12\n\t" \
            "vbroadcastss " #sa "+512(%[as]),  %%ymm13\n\t" \
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
            "vbroadcastss " #sa "+1024(%[as]), %%ymm14\n\t" \
            "vmovaps " #po "+64(%[bp]), %%ymm10\n\t" \
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
            "vbroadcastss " #sa "+1536(%[as]), %%ymm15\n\t" \
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t" \
            "vmovaps " #po "+96(%[bp]), %%ymm11\n\t" \
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t" \
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t" \
            "vmovaps " #po "(%[bp]),    %%ymm8\n\t" \
            "vmovaps " #po "+32(%[bp]), %%ymm9\n\t" \
            TRK128_ROW(   0, pa, "ymm0", "ymm1") \
            TRK128_ROW( 512, pa, "ymm2", "ymm3") \
            TRK128_ROW(1024, pa, "ymm4", "ymm5") \
            TRK128_ROW(1536, pa, "ymm6", "ymm7")


        #pragma GCC unroll 1
        for (int jc = 0; jc < 128; jc += 16) {
            pack_b_and_eta_128(B + jc);
            {
                int i=0;
                const float *at=A;
                const float *as = at + 84;
                const float *bp = Bp128;
                const float *xp = xi128 + i;
                float *cp = C + i * 128 + jc;
                ptrdiff_t gcnt, tile_count=32;

                __asm__ __volatile__ (
                    ".p2align 5\n2:\n\t" "movq $10, %[gcnt]\n\t"
                    "vmovaps   0(%[ne]), %%ymm8\n\t"
                    "vmovaps  32(%[ne]), %%ymm9\n\t"
                    "vbroadcastss  0(%[xp]), %%ymm12\n\t"
                    "vbroadcastss  4(%[xp]), %%ymm13\n\t"
                    "vsubps %%ymm12, %%ymm8, %%ymm0\n\t"
                    "vbroadcastss  8(%[xp]), %%ymm14\n\t"
                    "vsubps %%ymm12, %%ymm9, %%ymm1\n\t"
                    "vbroadcastss 12(%[xp]), %%ymm15\n\t"
                    "vsubps %%ymm13, %%ymm8, %%ymm2\n\t"
                    "vsubps %%ymm13, %%ymm9, %%ymm3\n\t"
                    "vsubps %%ymm14, %%ymm8, %%ymm4\n\t"
                    "vsubps %%ymm14, %%ymm9, %%ymm5\n\t"
                    "vsubps %%ymm15, %%ymm8, %%ymm6\n\t"
                    "vsubps %%ymm15, %%ymm9, %%ymm7\n\t"

                    ".p2align 5\n\t"
                    "1:\n\t"
                    BOTH_128(0,0,0,64)
                    BOTH_128(4,192,8,256)
                    BOTH_128(8,384,16,448)
                    BOTH_128(12,576,24,640)
                    "addq $32,  %[at]\n\t"
                    "addq $16,  %[as]\n\t"
                    "addq $768, %[bp]\n\t"
                    "decq %[gcnt]\n\t"
                    "jnz 1b\n\t"

                    /* Tail: STD 124, TRK (80,81), STD 125, TRK (82,83), STD 126, STD 127 */
                    BOTH_128(0,0,0,64)
                    BOTH_128(4,192,8,256)
                    STD128_K( 8, 384)
                    STD128_K(12, 448)

                    "vmovups %%ymm0,    0(%[cp])\n\t"
                    "vmovups %%ymm1,   32(%[cp])\n\t"
                    "vmovups %%ymm2,  512(%[cp])\n\t"
                    "vmovups %%ymm3,  544(%[cp])\n\t"
                    "vmovups %%ymm4, 1024(%[cp])\n\t"
                    "vmovups %%ymm5, 1056(%[cp])\n\t"
                    "vmovups %%ymm6, 1536(%[cp])\n\t"
                    "vmovups %%ymm7, 1568(%[cp])\n\t"
                    "addq $1728, %[at]\n\t" "addq $1888, %[as]\n\t"
                    "subq $7680, %[bp]\n\t" "addq $16, %[xp]\n\t"
                    "addq $2048, %[cp]\n\t" "decq %[tile_count]\n\t" "jne 2b\n\t"
                    : [tile_count] "+&r"(tile_count),[cp] "+&r"(cp),[xp] "+&r"(xp),[at] "+&r"(at), [as] "+&r"(as), [bp] "+&r"(bp), [gcnt] "=&r"(gcnt)
                    : [ne] "r"(neg_eta128)
                    : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
                      "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
                );
            }
        }
        #undef STD128_K
        #undef TRK128_ROW
        #undef TRK128_PAIR
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}
