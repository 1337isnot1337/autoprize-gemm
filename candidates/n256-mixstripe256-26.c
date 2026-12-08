/* Davis. A four-row stripe interleaves full and paired depth updates, with panel and row-bias reductions matching an eight-depth pattern. */
/* Four contiguous rows share a 8-depth stripe. Fused row packing carries the Winograd sums through both in-place left transforms. */
/* Davis. Based on tcb_dna #456, https://autoprize.org/api/submission?id=456.
   Pack one right panel at a time inside each leaf product. */
#include <stddef.h>
#include <stdint.h>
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
/*
 * N=256 Batch 4 (1-level Strassen 256 -> 7 x 128) + 1-pointer in-order SSP leaf!
 *  - Exact 24-load = 24-FMA balance per 4 k-steps (ZERO tail, 100% disp8 Bp, 1 A pointer = 4 streams!)
 *  - Zero-stall swapped S0->S1->P_odd advance-loading + asmi (icnt=32)
 *  - 1-FMA/4-rows shuffle xi fused into copy_A/add_A/sub_A
 *  - Per-panel L1D-pinned 8 KB Bp / Yb (ZERO 64 KB Bp128 spill!)
 */
#define BP16_STRIDE (128 * 16 + 16)

static struct {
    float Xb[128 * 128];       float p0[16];
    float Acopy[128 * 128];    float p1[16];
    float Yb[8 * BP16_STRIDE]; float p2[16];
    float Bp[128 * 16];        float p3[16];
    float xi[128];             float p4[16];
    float neg_eta[16];
} ws256s4 __attribute__((aligned(64)));

static __attribute__((noinline)) void copy_A_128_xissp(const float *x,int lx,float *out,float *xi){
    for(int i=0;i<128;i+=4){
        __m256 lane[4]={0}; const __m256 mask=_mm256_castsi256_ps(_mm256_setr_epi32(0,0,-1,0,0,0,-1,0));
        for(int k=0;k<128;k+=8){
            __m256 v0=_mm256_loadu_ps(x+(i+0)*lx+k);
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+0*8+(k%8),v0);
            __m256 v1=_mm256_loadu_ps(x+(i+1)*lx+k);
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+1*8+(k%8),v1);
            __m256 v2=_mm256_loadu_ps(x+(i+2)*lx+k);
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+2*8+(k%8),v2);
            __m256 v3=_mm256_loadu_ps(x+(i+3)*lx+k);
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+3*8+(k%8),v3);
            lane[0]=_mm256_fmadd_ps(_mm256_and_ps(mask,v0),_mm256_movehdup_ps(v0),lane[0]);
            lane[1]=_mm256_fmadd_ps(_mm256_and_ps(mask,v1),_mm256_movehdup_ps(v1),lane[1]);
            lane[2]=_mm256_fmadd_ps(_mm256_and_ps(mask,v2),_mm256_movehdup_ps(v2),lane[2]);
            lane[3]=_mm256_fmadd_ps(_mm256_and_ps(mask,v3),_mm256_movehdup_ps(v3),lane[3]);
        }
        __m256 half=_mm256_hadd_ps(_mm256_hadd_ps(lane[0],lane[1]),_mm256_hadd_ps(lane[2],lane[3]));
        _mm_store_ps(xi+i,_mm_add_ps(_mm256_castps256_ps128(half),_mm256_extractf128_ps(half,1)));
    }
}
static __attribute__((noinline)) void sub_A_128_xissp(const float *x,int lx,const float *y,int ly,float *out,float *xi){
    for(int i=0;i<128;i+=4){
        __m256 lane[4]={0}; const __m256 mask=_mm256_castsi256_ps(_mm256_setr_epi32(0,0,-1,0,0,0,-1,0));
        for(int k=0;k<128;k+=8){
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(x+(i+0)*lx+k),_mm256_loadu_ps(y+(i+0)*ly+k));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+0*8+(k%8),v0);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(x+(i+1)*lx+k),_mm256_loadu_ps(y+(i+1)*ly+k));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+1*8+(k%8),v1);
            __m256 v2=_mm256_sub_ps(_mm256_loadu_ps(x+(i+2)*lx+k),_mm256_loadu_ps(y+(i+2)*ly+k));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+2*8+(k%8),v2);
            __m256 v3=_mm256_sub_ps(_mm256_loadu_ps(x+(i+3)*lx+k),_mm256_loadu_ps(y+(i+3)*ly+k));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+3*8+(k%8),v3);
            lane[0]=_mm256_fmadd_ps(_mm256_and_ps(mask,v0),_mm256_movehdup_ps(v0),lane[0]);
            lane[1]=_mm256_fmadd_ps(_mm256_and_ps(mask,v1),_mm256_movehdup_ps(v1),lane[1]);
            lane[2]=_mm256_fmadd_ps(_mm256_and_ps(mask,v2),_mm256_movehdup_ps(v2),lane[2]);
            lane[3]=_mm256_fmadd_ps(_mm256_and_ps(mask,v3),_mm256_movehdup_ps(v3),lane[3]);
        }
        __m256 half=_mm256_hadd_ps(_mm256_hadd_ps(lane[0],lane[1]),_mm256_hadd_ps(lane[2],lane[3]));
        _mm_store_ps(xi+i,_mm_add_ps(_mm256_castps256_ps128(half),_mm256_extractf128_ps(half,1)));
    }
}
static __attribute__((noinline)) void add_A_128_xissp(const float *x,int lx,const float *y,int ly,float *out,float *xi){
    for(int i=0;i<128;i+=4){
        __m256 lane[4]={0}; const __m256 mask=_mm256_castsi256_ps(_mm256_setr_epi32(0,0,-1,0,0,0,-1,0));
        for(int k=0;k<128;k+=8){
            __m256 v0=_mm256_add_ps(_mm256_loadu_ps(x+(i+0)*lx+k),_mm256_loadu_ps(y+(i+0)*ly+k));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+0*8+(k%8),v0);
            __m256 v1=_mm256_add_ps(_mm256_loadu_ps(x+(i+1)*lx+k),_mm256_loadu_ps(y+(i+1)*ly+k));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+1*8+(k%8),v1);
            __m256 v2=_mm256_add_ps(_mm256_loadu_ps(x+(i+2)*lx+k),_mm256_loadu_ps(y+(i+2)*ly+k));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+2*8+(k%8),v2);
            __m256 v3=_mm256_add_ps(_mm256_loadu_ps(x+(i+3)*lx+k),_mm256_loadu_ps(y+(i+3)*ly+k));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+3*8+(k%8),v3);
            lane[0]=_mm256_fmadd_ps(_mm256_and_ps(mask,v0),_mm256_movehdup_ps(v0),lane[0]);
            lane[1]=_mm256_fmadd_ps(_mm256_and_ps(mask,v1),_mm256_movehdup_ps(v1),lane[1]);
            lane[2]=_mm256_fmadd_ps(_mm256_and_ps(mask,v2),_mm256_movehdup_ps(v2),lane[2]);
            lane[3]=_mm256_fmadd_ps(_mm256_and_ps(mask,v3),_mm256_movehdup_ps(v3),lane[3]);
        }
        __m256 half=_mm256_hadd_ps(_mm256_hadd_ps(lane[0],lane[1]),_mm256_hadd_ps(lane[2],lane[3]));
        _mm_store_ps(xi+i,_mm_add_ps(_mm256_castps256_ps128(half),_mm256_extractf128_ps(half,1)));
    }
}
static __attribute__((noinline)) void sub_X_128(const float *x,int lx,const float *y,int ly,float *out,float *xi){
    for(int i=0;i<128;i+=4){
        __m256 lane[4]={0}; const __m256 mask=_mm256_castsi256_ps(_mm256_setr_epi32(0,0,-1,0,0,0,-1,0));
        for(int k=0;k<128;k+=8){
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(x+(i/4)*512+(k/8)*32+0*8+(k%8)),_mm256_loadu_ps(y+(i+0)*ly+k));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+0*8+(k%8),v0);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(x+(i/4)*512+(k/8)*32+1*8+(k%8)),_mm256_loadu_ps(y+(i+1)*ly+k));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+1*8+(k%8),v1);
            __m256 v2=_mm256_sub_ps(_mm256_loadu_ps(x+(i/4)*512+(k/8)*32+2*8+(k%8)),_mm256_loadu_ps(y+(i+2)*ly+k));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+2*8+(k%8),v2);
            __m256 v3=_mm256_sub_ps(_mm256_loadu_ps(x+(i/4)*512+(k/8)*32+3*8+(k%8)),_mm256_loadu_ps(y+(i+3)*ly+k));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+3*8+(k%8),v3);
            lane[0]=_mm256_fmadd_ps(_mm256_and_ps(mask,v0),_mm256_movehdup_ps(v0),lane[0]);
            lane[1]=_mm256_fmadd_ps(_mm256_and_ps(mask,v1),_mm256_movehdup_ps(v1),lane[1]);
            lane[2]=_mm256_fmadd_ps(_mm256_and_ps(mask,v2),_mm256_movehdup_ps(v2),lane[2]);
            lane[3]=_mm256_fmadd_ps(_mm256_and_ps(mask,v3),_mm256_movehdup_ps(v3),lane[3]);
        }
        __m256 half=_mm256_hadd_ps(_mm256_hadd_ps(lane[0],lane[1]),_mm256_hadd_ps(lane[2],lane[3]));
        _mm_store_ps(xi+i,_mm_add_ps(_mm256_castps256_ps128(half),_mm256_extractf128_ps(half,1)));
    }
}
static __attribute__((noinline)) void sub_Y_128(const float *x,int lx,const float *y,int ly,float *out,float *xi){
    for(int i=0;i<128;i+=4){
        __m256 lane[4]={0}; const __m256 mask=_mm256_castsi256_ps(_mm256_setr_epi32(0,0,-1,0,0,0,-1,0));
        for(int k=0;k<128;k+=8){
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(x+(i+0)*lx+k),_mm256_loadu_ps(y+(i/4)*512+(k/8)*32+0*8+(k%8)));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+0*8+(k%8),v0);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(x+(i+1)*lx+k),_mm256_loadu_ps(y+(i/4)*512+(k/8)*32+1*8+(k%8)));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+1*8+(k%8),v1);
            __m256 v2=_mm256_sub_ps(_mm256_loadu_ps(x+(i+2)*lx+k),_mm256_loadu_ps(y+(i/4)*512+(k/8)*32+2*8+(k%8)));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+2*8+(k%8),v2);
            __m256 v3=_mm256_sub_ps(_mm256_loadu_ps(x+(i+3)*lx+k),_mm256_loadu_ps(y+(i/4)*512+(k/8)*32+3*8+(k%8)));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+3*8+(k%8),v3);
            lane[0]=_mm256_fmadd_ps(_mm256_and_ps(mask,v0),_mm256_movehdup_ps(v0),lane[0]);
            lane[1]=_mm256_fmadd_ps(_mm256_and_ps(mask,v1),_mm256_movehdup_ps(v1),lane[1]);
            lane[2]=_mm256_fmadd_ps(_mm256_and_ps(mask,v2),_mm256_movehdup_ps(v2),lane[2]);
            lane[3]=_mm256_fmadd_ps(_mm256_and_ps(mask,v3),_mm256_movehdup_ps(v3),lane[3]);
        }
        __m256 half=_mm256_hadd_ps(_mm256_hadd_ps(lane[0],lane[1]),_mm256_hadd_ps(lane[2],lane[3]));
        _mm_store_ps(xi+i,_mm_add_ps(_mm256_castps256_ps128(half),_mm256_extractf128_ps(half,1)));
    }
}
static __attribute__((noinline)) void pack_panel_ssp(const float *x,int sx,float *z,float *eta){
    __m256 lo=_mm256_setzero_ps(),hi=lo;
    for(int k=0;k<128;k+=8){
        __m256 v0_0=_mm256_loadu_ps(x+(k+0)*sx+0); _mm256_store_ps(z+(k+0)*16+0,v0_0);
        __m256 v0_8=_mm256_loadu_ps(x+(k+0)*sx+8); _mm256_store_ps(z+(k+0)*16+8,v0_8);
        __m256 v1_0=_mm256_loadu_ps(x+(k+1)*sx+0); _mm256_store_ps(z+(k+1)*16+0,v1_0);
        __m256 v1_8=_mm256_loadu_ps(x+(k+1)*sx+8); _mm256_store_ps(z+(k+1)*16+8,v1_8);
        __m256 v2_0=_mm256_loadu_ps(x+(k+2)*sx+0); _mm256_store_ps(z+(k+2)*16+0,v2_0);
        __m256 v2_8=_mm256_loadu_ps(x+(k+2)*sx+8); _mm256_store_ps(z+(k+2)*16+8,v2_8);
        __m256 v3_0=_mm256_loadu_ps(x+(k+3)*sx+0); _mm256_store_ps(z+(k+3)*16+0,v3_0);
        lo=_mm256_fnmadd_ps(v2_0,v3_0,lo);
        __m256 v3_8=_mm256_loadu_ps(x+(k+3)*sx+8); _mm256_store_ps(z+(k+3)*16+8,v3_8);
        hi=_mm256_fnmadd_ps(v2_8,v3_8,hi);
        __m256 v4_0=_mm256_loadu_ps(x+(k+4)*sx+0); _mm256_store_ps(z+(k+4)*16+0,v4_0);
        __m256 v4_8=_mm256_loadu_ps(x+(k+4)*sx+8); _mm256_store_ps(z+(k+4)*16+8,v4_8);
        __m256 v5_0=_mm256_loadu_ps(x+(k+5)*sx+0); _mm256_store_ps(z+(k+5)*16+0,v5_0);
        __m256 v5_8=_mm256_loadu_ps(x+(k+5)*sx+8); _mm256_store_ps(z+(k+5)*16+8,v5_8);
        __m256 v6_0=_mm256_loadu_ps(x+(k+6)*sx+0); _mm256_store_ps(z+(k+6)*16+0,v6_0);
        __m256 v6_8=_mm256_loadu_ps(x+(k+6)*sx+8); _mm256_store_ps(z+(k+6)*16+8,v6_8);
        __m256 v7_0=_mm256_loadu_ps(x+(k+7)*sx+0); _mm256_store_ps(z+(k+7)*16+0,v7_0);
        lo=_mm256_fnmadd_ps(v6_0,v7_0,lo);
        __m256 v7_8=_mm256_loadu_ps(x+(k+7)*sx+8); _mm256_store_ps(z+(k+7)*16+8,v7_8);
        hi=_mm256_fnmadd_ps(v6_8,v7_8,hi);
    }
    _mm256_store_ps(eta,lo);_mm256_store_ps(eta+8,hi);
}
static __attribute__((noinline)) void sub_pack_panel_ssp(const float *x,int sx,const float *y,int sy,float *z,float *eta){
    __m256 lo=_mm256_setzero_ps(),hi=lo;
    for(int k=0;k<128;k+=8){
        __m256 v0_0=_mm256_sub_ps(_mm256_loadu_ps(x+(k+0)*sx+0),_mm256_loadu_ps(y+(k+0)*sy+0)); _mm256_store_ps(z+(k+0)*16+0,v0_0);
        __m256 v0_8=_mm256_sub_ps(_mm256_loadu_ps(x+(k+0)*sx+8),_mm256_loadu_ps(y+(k+0)*sy+8)); _mm256_store_ps(z+(k+0)*16+8,v0_8);
        __m256 v1_0=_mm256_sub_ps(_mm256_loadu_ps(x+(k+1)*sx+0),_mm256_loadu_ps(y+(k+1)*sy+0)); _mm256_store_ps(z+(k+1)*16+0,v1_0);
        __m256 v1_8=_mm256_sub_ps(_mm256_loadu_ps(x+(k+1)*sx+8),_mm256_loadu_ps(y+(k+1)*sy+8)); _mm256_store_ps(z+(k+1)*16+8,v1_8);
        __m256 v2_0=_mm256_sub_ps(_mm256_loadu_ps(x+(k+2)*sx+0),_mm256_loadu_ps(y+(k+2)*sy+0)); _mm256_store_ps(z+(k+2)*16+0,v2_0);
        __m256 v2_8=_mm256_sub_ps(_mm256_loadu_ps(x+(k+2)*sx+8),_mm256_loadu_ps(y+(k+2)*sy+8)); _mm256_store_ps(z+(k+2)*16+8,v2_8);
        __m256 v3_0=_mm256_sub_ps(_mm256_loadu_ps(x+(k+3)*sx+0),_mm256_loadu_ps(y+(k+3)*sy+0)); _mm256_store_ps(z+(k+3)*16+0,v3_0);
        lo=_mm256_fnmadd_ps(v2_0,v3_0,lo);
        __m256 v3_8=_mm256_sub_ps(_mm256_loadu_ps(x+(k+3)*sx+8),_mm256_loadu_ps(y+(k+3)*sy+8)); _mm256_store_ps(z+(k+3)*16+8,v3_8);
        hi=_mm256_fnmadd_ps(v2_8,v3_8,hi);
        __m256 v4_0=_mm256_sub_ps(_mm256_loadu_ps(x+(k+4)*sx+0),_mm256_loadu_ps(y+(k+4)*sy+0)); _mm256_store_ps(z+(k+4)*16+0,v4_0);
        __m256 v4_8=_mm256_sub_ps(_mm256_loadu_ps(x+(k+4)*sx+8),_mm256_loadu_ps(y+(k+4)*sy+8)); _mm256_store_ps(z+(k+4)*16+8,v4_8);
        __m256 v5_0=_mm256_sub_ps(_mm256_loadu_ps(x+(k+5)*sx+0),_mm256_loadu_ps(y+(k+5)*sy+0)); _mm256_store_ps(z+(k+5)*16+0,v5_0);
        __m256 v5_8=_mm256_sub_ps(_mm256_loadu_ps(x+(k+5)*sx+8),_mm256_loadu_ps(y+(k+5)*sy+8)); _mm256_store_ps(z+(k+5)*16+8,v5_8);
        __m256 v6_0=_mm256_sub_ps(_mm256_loadu_ps(x+(k+6)*sx+0),_mm256_loadu_ps(y+(k+6)*sy+0)); _mm256_store_ps(z+(k+6)*16+0,v6_0);
        __m256 v6_8=_mm256_sub_ps(_mm256_loadu_ps(x+(k+6)*sx+8),_mm256_loadu_ps(y+(k+6)*sy+8)); _mm256_store_ps(z+(k+6)*16+8,v6_8);
        __m256 v7_0=_mm256_sub_ps(_mm256_loadu_ps(x+(k+7)*sx+0),_mm256_loadu_ps(y+(k+7)*sy+0)); _mm256_store_ps(z+(k+7)*16+0,v7_0);
        lo=_mm256_fnmadd_ps(v6_0,v7_0,lo);
        __m256 v7_8=_mm256_sub_ps(_mm256_loadu_ps(x+(k+7)*sx+8),_mm256_loadu_ps(y+(k+7)*sy+8)); _mm256_store_ps(z+(k+7)*16+8,v7_8);
        hi=_mm256_fnmadd_ps(v6_8,v7_8,hi);
    }
    _mm256_store_ps(eta,lo);_mm256_store_ps(eta+8,hi);
}
static __attribute__((noinline)) void sub_row_minus_packed_ssp(const float *x,int sx,float *z,float *eta){
    __m256 lo=_mm256_setzero_ps(),hi=lo;
    for(int k=0;k<128;k+=8){
        __m256 v0_0=_mm256_sub_ps(_mm256_loadu_ps(x+(k+0)*sx+0),_mm256_load_ps(z+(k+0)*16+0)); _mm256_store_ps(z+(k+0)*16+0,v0_0);
        __m256 v0_8=_mm256_sub_ps(_mm256_loadu_ps(x+(k+0)*sx+8),_mm256_load_ps(z+(k+0)*16+8)); _mm256_store_ps(z+(k+0)*16+8,v0_8);
        __m256 v1_0=_mm256_sub_ps(_mm256_loadu_ps(x+(k+1)*sx+0),_mm256_load_ps(z+(k+1)*16+0)); _mm256_store_ps(z+(k+1)*16+0,v1_0);
        __m256 v1_8=_mm256_sub_ps(_mm256_loadu_ps(x+(k+1)*sx+8),_mm256_load_ps(z+(k+1)*16+8)); _mm256_store_ps(z+(k+1)*16+8,v1_8);
        __m256 v2_0=_mm256_sub_ps(_mm256_loadu_ps(x+(k+2)*sx+0),_mm256_load_ps(z+(k+2)*16+0)); _mm256_store_ps(z+(k+2)*16+0,v2_0);
        __m256 v2_8=_mm256_sub_ps(_mm256_loadu_ps(x+(k+2)*sx+8),_mm256_load_ps(z+(k+2)*16+8)); _mm256_store_ps(z+(k+2)*16+8,v2_8);
        __m256 v3_0=_mm256_sub_ps(_mm256_loadu_ps(x+(k+3)*sx+0),_mm256_load_ps(z+(k+3)*16+0)); _mm256_store_ps(z+(k+3)*16+0,v3_0);
        lo=_mm256_fnmadd_ps(v2_0,v3_0,lo);
        __m256 v3_8=_mm256_sub_ps(_mm256_loadu_ps(x+(k+3)*sx+8),_mm256_load_ps(z+(k+3)*16+8)); _mm256_store_ps(z+(k+3)*16+8,v3_8);
        hi=_mm256_fnmadd_ps(v2_8,v3_8,hi);
        __m256 v4_0=_mm256_sub_ps(_mm256_loadu_ps(x+(k+4)*sx+0),_mm256_load_ps(z+(k+4)*16+0)); _mm256_store_ps(z+(k+4)*16+0,v4_0);
        __m256 v4_8=_mm256_sub_ps(_mm256_loadu_ps(x+(k+4)*sx+8),_mm256_load_ps(z+(k+4)*16+8)); _mm256_store_ps(z+(k+4)*16+8,v4_8);
        __m256 v5_0=_mm256_sub_ps(_mm256_loadu_ps(x+(k+5)*sx+0),_mm256_load_ps(z+(k+5)*16+0)); _mm256_store_ps(z+(k+5)*16+0,v5_0);
        __m256 v5_8=_mm256_sub_ps(_mm256_loadu_ps(x+(k+5)*sx+8),_mm256_load_ps(z+(k+5)*16+8)); _mm256_store_ps(z+(k+5)*16+8,v5_8);
        __m256 v6_0=_mm256_sub_ps(_mm256_loadu_ps(x+(k+6)*sx+0),_mm256_load_ps(z+(k+6)*16+0)); _mm256_store_ps(z+(k+6)*16+0,v6_0);
        __m256 v6_8=_mm256_sub_ps(_mm256_loadu_ps(x+(k+6)*sx+8),_mm256_load_ps(z+(k+6)*16+8)); _mm256_store_ps(z+(k+6)*16+8,v6_8);
        __m256 v7_0=_mm256_sub_ps(_mm256_loadu_ps(x+(k+7)*sx+0),_mm256_load_ps(z+(k+7)*16+0)); _mm256_store_ps(z+(k+7)*16+0,v7_0);
        lo=_mm256_fnmadd_ps(v6_0,v7_0,lo);
        __m256 v7_8=_mm256_sub_ps(_mm256_loadu_ps(x+(k+7)*sx+8),_mm256_load_ps(z+(k+7)*16+8)); _mm256_store_ps(z+(k+7)*16+8,v7_8);
        hi=_mm256_fnmadd_ps(v6_8,v7_8,hi);
    }
    _mm256_store_ps(eta,lo);_mm256_store_ps(eta+8,hi);
}
static __attribute__((noinline)) void sub_packed_minus_row_ssp(float *z,const float *y,int sy,float *eta){
    __m256 lo=_mm256_setzero_ps(),hi=lo;
    for(int k=0;k<128;k+=8){
        __m256 v0_0=_mm256_sub_ps(_mm256_load_ps(z+(k+0)*16+0),_mm256_loadu_ps(y+(k+0)*sy+0)); _mm256_store_ps(z+(k+0)*16+0,v0_0);
        __m256 v0_8=_mm256_sub_ps(_mm256_load_ps(z+(k+0)*16+8),_mm256_loadu_ps(y+(k+0)*sy+8)); _mm256_store_ps(z+(k+0)*16+8,v0_8);
        __m256 v1_0=_mm256_sub_ps(_mm256_load_ps(z+(k+1)*16+0),_mm256_loadu_ps(y+(k+1)*sy+0)); _mm256_store_ps(z+(k+1)*16+0,v1_0);
        __m256 v1_8=_mm256_sub_ps(_mm256_load_ps(z+(k+1)*16+8),_mm256_loadu_ps(y+(k+1)*sy+8)); _mm256_store_ps(z+(k+1)*16+8,v1_8);
        __m256 v2_0=_mm256_sub_ps(_mm256_load_ps(z+(k+2)*16+0),_mm256_loadu_ps(y+(k+2)*sy+0)); _mm256_store_ps(z+(k+2)*16+0,v2_0);
        __m256 v2_8=_mm256_sub_ps(_mm256_load_ps(z+(k+2)*16+8),_mm256_loadu_ps(y+(k+2)*sy+8)); _mm256_store_ps(z+(k+2)*16+8,v2_8);
        __m256 v3_0=_mm256_sub_ps(_mm256_load_ps(z+(k+3)*16+0),_mm256_loadu_ps(y+(k+3)*sy+0)); _mm256_store_ps(z+(k+3)*16+0,v3_0);
        lo=_mm256_fnmadd_ps(v2_0,v3_0,lo);
        __m256 v3_8=_mm256_sub_ps(_mm256_load_ps(z+(k+3)*16+8),_mm256_loadu_ps(y+(k+3)*sy+8)); _mm256_store_ps(z+(k+3)*16+8,v3_8);
        hi=_mm256_fnmadd_ps(v2_8,v3_8,hi);
        __m256 v4_0=_mm256_sub_ps(_mm256_load_ps(z+(k+4)*16+0),_mm256_loadu_ps(y+(k+4)*sy+0)); _mm256_store_ps(z+(k+4)*16+0,v4_0);
        __m256 v4_8=_mm256_sub_ps(_mm256_load_ps(z+(k+4)*16+8),_mm256_loadu_ps(y+(k+4)*sy+8)); _mm256_store_ps(z+(k+4)*16+8,v4_8);
        __m256 v5_0=_mm256_sub_ps(_mm256_load_ps(z+(k+5)*16+0),_mm256_loadu_ps(y+(k+5)*sy+0)); _mm256_store_ps(z+(k+5)*16+0,v5_0);
        __m256 v5_8=_mm256_sub_ps(_mm256_load_ps(z+(k+5)*16+8),_mm256_loadu_ps(y+(k+5)*sy+8)); _mm256_store_ps(z+(k+5)*16+8,v5_8);
        __m256 v6_0=_mm256_sub_ps(_mm256_load_ps(z+(k+6)*16+0),_mm256_loadu_ps(y+(k+6)*sy+0)); _mm256_store_ps(z+(k+6)*16+0,v6_0);
        __m256 v6_8=_mm256_sub_ps(_mm256_load_ps(z+(k+6)*16+8),_mm256_loadu_ps(y+(k+6)*sy+8)); _mm256_store_ps(z+(k+6)*16+8,v6_8);
        __m256 v7_0=_mm256_sub_ps(_mm256_load_ps(z+(k+7)*16+0),_mm256_loadu_ps(y+(k+7)*sy+0)); _mm256_store_ps(z+(k+7)*16+0,v7_0);
        lo=_mm256_fnmadd_ps(v6_0,v7_0,lo);
        __m256 v7_8=_mm256_sub_ps(_mm256_load_ps(z+(k+7)*16+8),_mm256_loadu_ps(y+(k+7)*sy+8)); _mm256_store_ps(z+(k+7)*16+8,v7_8);
        hi=_mm256_fnmadd_ps(v6_8,v7_8,hi);
    }
    _mm256_store_ps(eta,lo);_mm256_store_ps(eta+8,hi);
}
#define TRK128_SWAP_ROW(ro, oa, c0, c1) \
    "vbroadcastss " #ro "+" #oa "(%[a]),   %%ymm12\n\t" \
    "vbroadcastss " #ro "+" #oa "+4(%[a]), %%ymm13\n\t" \
    "vaddps %%ymm8,  %%ymm12, %%ymm14\n\t" \
    "vaddps %%ymm9,  %%ymm12, %%ymm12\n\t" \
    "vaddps %%ymm10, %%ymm13, %%ymm15\n\t" \
    "vaddps %%ymm11, %%ymm13, %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%" c0 "\n\t" \
    "vfmadd231ps %%ymm13, %%ymm12, %%" c1 "\n\t"

#define SSP128_STEP(oa) \
    "vmovaps -128(%[bp]), %%ymm8\n\t" \
    "vmovaps  -96(%[bp]), %%ymm9\n\t" \
    "vbroadcastss    -64+" #oa "(%[a]), %%ymm12\n\t" \
    "vbroadcastss  -32+" #oa "(%[a]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss 0+" #oa "(%[a]), %%ymm14\n\t" \
    "vmovaps  -64(%[bp]), %%ymm10\n\t" \
    "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss 32+" #oa "(%[a]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t" \
    "vmovaps  -32(%[bp]), %%ymm11\n\t" \
    "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t" \
    "vbroadcastss    -60+" #oa "(%[a]), %%ymm12\n\t" \
    "vbroadcastss  -28+" #oa "(%[a]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm10, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss 4+" #oa "(%[a]), %%ymm14\n\t" \
    "vmovaps   64(%[bp]), %%ymm8\n\t" \
    "vfmadd231ps %%ymm11, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss 36+" #oa "(%[a]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm10, %%ymm13, %%ymm2\n\t" \
    "vmovaps   96(%[bp]), %%ymm9\n\t" \
    "vfmadd231ps %%ymm11, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t" \
    "vmovaps    0(%[bp]), %%ymm10\n\t" \
    "vmovaps   32(%[bp]), %%ymm11\n\t" \
    TRK128_SWAP_ROW(-64, oa + 8, "ymm0", "ymm1") \
    TRK128_SWAP_ROW(-32, oa + 8, "ymm2", "ymm3") \
    TRK128_SWAP_ROW(0, oa + 8, "ymm4", "ymm5") \
    TRK128_SWAP_ROW(32, oa + 8, "ymm6", "ymm7") \
    "addq $256, %[bp]\n\t"

#define SSP128_CORE \
    "vmovaps   0(%[ne]), %%ymm8\n\t" "vmovaps  32(%[ne]), %%ymm9\n\t" \
    "vbroadcastss  0(%[xp]), %%ymm12\n\t" "vbroadcastss  4(%[xp]), %%ymm13\n\t" \
    "vsubps %%ymm12, %%ymm8, %%ymm0\n\t" "vbroadcastss  8(%[xp]), %%ymm14\n\t" \
    "vsubps %%ymm12, %%ymm9, %%ymm1\n\t" "vbroadcastss 12(%[xp]), %%ymm15\n\t" \
    "vsubps %%ymm13, %%ymm8, %%ymm2\n\t" "vsubps %%ymm13, %%ymm9, %%ymm3\n\t" \
    "vsubps %%ymm14, %%ymm8, %%ymm4\n\t" "vsubps %%ymm14, %%ymm9, %%ymm5\n\t" \
    "vsubps %%ymm15, %%ymm8, %%ymm6\n\t" "vsubps %%ymm15, %%ymm9, %%ymm7\n\t" \
    "movq $16, %[gcnt]\n\t" ".p2align 5\n\t" "1:\n\t" \
    "vmovaps -128(%[bp]), %%ymm8\n\t" \
    "vmovaps -96(%[bp]), %%ymm9\n\t" \
    "vbroadcastss -64(%[a]), %%ymm12\n\t" \
    "vbroadcastss -32(%[a]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss 0(%[a]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss 32(%[a]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t" \
    "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t" \
    "vmovaps -64(%[bp]), %%ymm8\n\t" \
    "vmovaps -32(%[bp]), %%ymm9\n\t" \
    "vbroadcastss -60(%[a]), %%ymm12\n\t" \
    "vbroadcastss -28(%[a]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss 4(%[a]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss 36(%[a]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t" \
    "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t" \
    "vmovaps 64(%[bp]), %%ymm8\n\t" \
    "vmovaps 96(%[bp]), %%ymm9\n\t" \
    "vmovaps 0(%[bp]), %%ymm10\n\t" \
    "vmovaps 32(%[bp]), %%ymm11\n\t" \
    "vbroadcastss -56(%[a]), %%ymm12\n\t" \
    "vbroadcastss -52(%[a]), %%ymm13\n\t" \
    "vaddps %%ymm8, %%ymm12, %%ymm14\n\t" \
    "vaddps %%ymm9, %%ymm12, %%ymm12\n\t" \
    "vaddps %%ymm10, %%ymm13, %%ymm15\n\t" \
    "vaddps %%ymm11, %%ymm13, %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t" \
    "vfmadd231ps %%ymm13, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss -24(%[a]), %%ymm12\n\t" \
    "vbroadcastss -20(%[a]), %%ymm13\n\t" \
    "vaddps %%ymm8, %%ymm12, %%ymm14\n\t" \
    "vaddps %%ymm9, %%ymm12, %%ymm12\n\t" \
    "vaddps %%ymm10, %%ymm13, %%ymm15\n\t" \
    "vaddps %%ymm11, %%ymm13, %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t" \
    "vfmadd231ps %%ymm13, %%ymm12, %%ymm3\n\t" \
    "vbroadcastss 8(%[a]), %%ymm12\n\t" \
    "vbroadcastss 12(%[a]), %%ymm13\n\t" \
    "vaddps %%ymm8, %%ymm12, %%ymm14\n\t" \
    "vaddps %%ymm9, %%ymm12, %%ymm12\n\t" \
    "vaddps %%ymm10, %%ymm13, %%ymm15\n\t" \
    "vaddps %%ymm11, %%ymm13, %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm13, %%ymm12, %%ymm5\n\t" \
    "vbroadcastss 40(%[a]), %%ymm12\n\t" \
    "vbroadcastss 44(%[a]), %%ymm13\n\t" \
    "vaddps %%ymm8, %%ymm12, %%ymm14\n\t" \
    "vaddps %%ymm9, %%ymm12, %%ymm12\n\t" \
    "vaddps %%ymm10, %%ymm13, %%ymm15\n\t" \
    "vaddps %%ymm11, %%ymm13, %%ymm13\n\t" \
    "vmovaps 128(%[bp]), %%ymm8\n\t" \
    "vmovaps 160(%[bp]), %%ymm9\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t" \
    "vfmadd231ps %%ymm13, %%ymm12, %%ymm7\n\t" \
    "addq $256, %[bp]\n\t" \
    "vbroadcastss -48(%[a]), %%ymm12\n\t" \
    "vbroadcastss -16(%[a]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss 16(%[a]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss 48(%[a]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t" \
    "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t" \
    "vmovaps -64(%[bp]), %%ymm8\n\t" \
    "vmovaps -32(%[bp]), %%ymm9\n\t" \
    "vbroadcastss -44(%[a]), %%ymm12\n\t" \
    "vbroadcastss -12(%[a]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss 20(%[a]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss 52(%[a]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t" \
    "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t" \
    "vmovaps 64(%[bp]), %%ymm8\n\t" \
    "vmovaps 96(%[bp]), %%ymm9\n\t" \
    "vmovaps 0(%[bp]), %%ymm10\n\t" \
    "vmovaps 32(%[bp]), %%ymm11\n\t" \
    "vbroadcastss -40(%[a]), %%ymm12\n\t" \
    "vbroadcastss -36(%[a]), %%ymm13\n\t" \
    "vaddps %%ymm8, %%ymm12, %%ymm14\n\t" \
    "vaddps %%ymm9, %%ymm12, %%ymm12\n\t" \
    "vaddps %%ymm10, %%ymm13, %%ymm15\n\t" \
    "vaddps %%ymm11, %%ymm13, %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t" \
    "vfmadd231ps %%ymm13, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss -8(%[a]), %%ymm12\n\t" \
    "vbroadcastss -4(%[a]), %%ymm13\n\t" \
    "vaddps %%ymm8, %%ymm12, %%ymm14\n\t" \
    "vaddps %%ymm9, %%ymm12, %%ymm12\n\t" \
    "vaddps %%ymm10, %%ymm13, %%ymm15\n\t" \
    "vaddps %%ymm11, %%ymm13, %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t" \
    "vfmadd231ps %%ymm13, %%ymm12, %%ymm3\n\t" \
    "vbroadcastss 24(%[a]), %%ymm12\n\t" \
    "vbroadcastss 28(%[a]), %%ymm13\n\t" \
    "vaddps %%ymm8, %%ymm12, %%ymm14\n\t" \
    "vaddps %%ymm9, %%ymm12, %%ymm12\n\t" \
    "vaddps %%ymm10, %%ymm13, %%ymm15\n\t" \
    "vaddps %%ymm11, %%ymm13, %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm13, %%ymm12, %%ymm5\n\t" \
    "vbroadcastss 56(%[a]), %%ymm12\n\t" \
    "vbroadcastss 60(%[a]), %%ymm13\n\t" \
    "vaddps %%ymm8, %%ymm12, %%ymm14\n\t" \
    "vaddps %%ymm9, %%ymm12, %%ymm12\n\t" \
    "vaddps %%ymm10, %%ymm13, %%ymm15\n\t" \
    "vaddps %%ymm11, %%ymm13, %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t" \
    "vfmadd231ps %%ymm13, %%ymm12, %%ymm7\n\t" \
    "addq $256, %[bp]\n\t" \
    "addq $128, %[a]\n\t" \
    "decq %[gcnt]\n\t" \
    "jnz 1b\n\t"

static __attribute__((noinline)) void run_panel_store(const float * restrict A128, const float * restrict Bp, float * restrict Ccol, int ldc, const float * restrict xi, const float * restrict ne) {
    long ldc_b = (long)ldc * 4;
    const float *a = A128+16, *bp = Bp + 32, *xp = xi;
    float *cp = Ccol;
    ptrdiff_t icnt = 32, gcnt = 0;
    __asm__ __volatile__ (
        ".p2align 5\n\t" "2:\n\t"
        SSP128_CORE
        "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "subq $8192, %[bp]\n\t" "addq $16, %[xp]\n\t"
        "decq %[icnt]\n\t" "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
        : [ldc] "r"(ldc_b), [ne] "r"(ne)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
    );
}

static __attribute__((noinline)) void run_panel_sub(const float * restrict A128, const float * restrict Bp, float * restrict Ccol, int ldc, const float * restrict xi, const float * restrict ne) {
    long ldc_b = (long)ldc * 4;
    const float *a = A128+16, *bp = Bp + 32, *xp = xi;
    float *cp = Ccol;
    ptrdiff_t icnt = 32, gcnt = 0;
    __asm__ __volatile__ (
        ".p2align 5\n\t" "2:\n\t"
        SSP128_CORE
        "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t" "vsubps %%ymm0, %%ymm8, %%ymm0\n\t" "vsubps %%ymm1, %%ymm9, %%ymm1\n\t"
        "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t" "vsubps %%ymm2, %%ymm8, %%ymm2\n\t" "vsubps %%ymm3, %%ymm9, %%ymm3\n\t"
        "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t" "vsubps %%ymm4, %%ymm8, %%ymm4\n\t" "vsubps %%ymm5, %%ymm9, %%ymm5\n\t"
        "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t" "vsubps %%ymm6, %%ymm8, %%ymm6\n\t" "vsubps %%ymm7, %%ymm9, %%ymm7\n\t"
        "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "subq $8192, %[bp]\n\t" "addq $16, %[xp]\n\t"
        "decq %[icnt]\n\t" "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
        : [ldc] "r"(ldc_b), [ne] "r"(ne)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
    );
}

static __attribute__((noinline)) void run_panel_addx(const float * restrict A128, const float * restrict Bp, float * restrict Ccol, int ldc, const float * restrict xi, const float * restrict ne, const float * restrict Xcol) {
    long ldc_b = (long)ldc * 4;
    const float *a = A128+16, *bp = Bp + 32, *xp = xi, *xsrc = Xcol;
    float *cp = Ccol;
    ptrdiff_t icnt = 32, gcnt = 0;
    __asm__ __volatile__ (
        ".p2align 5\n\t" "2:\n\t"
        SSP128_CORE
        "vaddps    0(%[x]), %%ymm0, %%ymm0\n\t" "vaddps   32(%[x]), %%ymm1, %%ymm1\n\t"
        "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vaddps  512(%[x]), %%ymm2, %%ymm2\n\t" "vaddps  544(%[x]), %%ymm3, %%ymm3\n\t"
        "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vaddps 1024(%[x]), %%ymm4, %%ymm4\n\t" "vaddps 1056(%[x]), %%ymm5, %%ymm5\n\t"
        "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vaddps 1536(%[x]), %%ymm6, %%ymm6\n\t" "vaddps 1568(%[x]), %%ymm7, %%ymm7\n\t"
        "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "addq $2048, %[x]\n\t" "subq $8192, %[bp]\n\t" "addq $16, %[xp]\n\t"
        "decq %[icnt]\n\t" "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [x] "+&r"(xsrc), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
        : [ldc] "r"(ldc_b), [ne] "r"(ne)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
    );
}

static __attribute__((noinline)) void strassen_256(const float *A,int lda,const float *B,int ldb,float *C,int ldc){
        const float *A11 = A, *A12 = A + 128, *A21 = A + 128 * lda, *A22 = A21 + 128;
        const float *B11 = B, *B12 = B + 128, *B21 = B + 128 * ldb, *B22 = B21 + 128;
        float *C11 = C, *C12 = C + 128, *C21 = C + 128 * ldc, *C22 = C21 + 128;

        sub_A_128_xissp(A11, lda, A21, lda, ws256s4.Xb, ws256s4.xi);
        for (int jb = 0; jb < 8; ++jb) {
            sub_pack_panel_ssp(B22 + jb * 16, ldb, B12 + jb * 16, ldb, ws256s4.Bp, ws256s4.neg_eta);
            run_panel_store(ws256s4.Xb, ws256s4.Bp, C21 + jb * 16, ldc, ws256s4.xi, ws256s4.neg_eta);
        }

        add_A_128_xissp(A21, lda, A22, lda, ws256s4.Xb, ws256s4.xi);
        for (int jb = 0; jb < 8; ++jb) {
            float *yp = ws256s4.Yb + jb * BP16_STRIDE;
            sub_pack_panel_ssp(B12 + jb * 16, ldb, B11 + jb * 16, ldb, yp, ws256s4.neg_eta);
            run_panel_store(ws256s4.Xb, yp, C22 + jb * 16, ldc, ws256s4.xi, ws256s4.neg_eta);
        }

        sub_X_128(ws256s4.Xb, 128, A11, lda, ws256s4.Xb, ws256s4.xi);
        for (int jb = 0; jb < 8; ++jb) {
            float *yp = ws256s4.Yb + jb * BP16_STRIDE;
            sub_row_minus_packed_ssp(B22 + jb * 16, ldb, yp, ws256s4.neg_eta);
            run_panel_store(ws256s4.Xb, yp, C12 + jb * 16, ldc, ws256s4.xi, ws256s4.neg_eta);
        }

        sub_Y_128(A12, lda, ws256s4.Xb, 128, ws256s4.Xb, ws256s4.xi);
        for (int jb = 0; jb < 8; ++jb) {
            pack_panel_ssp(B22 + jb * 16, ldb, ws256s4.Bp, ws256s4.neg_eta);
            run_panel_store(ws256s4.Xb, ws256s4.Bp, C11 + jb * 16, ldc, ws256s4.xi, ws256s4.neg_eta);
        }

        copy_A_128_xissp(A11, lda, ws256s4.Acopy, ws256s4.xi);
        for (int jb = 0; jb < 8; ++jb) {
            pack_panel_ssp(B11 + jb * 16, ldb, ws256s4.Bp, ws256s4.neg_eta);
            run_panel_store(ws256s4.Acopy, ws256s4.Bp, ws256s4.Xb + jb * 16, 128, ws256s4.xi, ws256s4.neg_eta);
        }

        for (int i = 0; i < 128; ++i) {
            const float *x = ws256s4.Xb + (size_t)i * 128;
            float *c11 = C11 + (size_t)i * ldc, *c12 = C12 + (size_t)i * ldc;
            float *c21 = C21 + (size_t)i * ldc, *c22 = C22 + (size_t)i * ldc;
            for (int j = 0; j < 128; j += 16) {
                __m256 u2a = _mm256_add_ps(_mm256_load_ps(x + j),     _mm256_loadu_ps(c12 + j));
                __m256 u2b = _mm256_add_ps(_mm256_load_ps(x + j + 8), _mm256_loadu_ps(c12 + j + 8));
                __m256 u3a = _mm256_add_ps(u2a, _mm256_loadu_ps(c21 + j));
                __m256 u3b = _mm256_add_ps(u2b, _mm256_loadu_ps(c21 + j + 8));
                __m256 p5a = _mm256_loadu_ps(c22 + j);
                __m256 p5b = _mm256_loadu_ps(c22 + j + 8);
                _mm256_storeu_ps(c21 + j,     u3a);
                _mm256_storeu_ps(c21 + j + 8, u3b);
                _mm256_storeu_ps(c22 + j,     _mm256_add_ps(u3a, p5a));
                _mm256_storeu_ps(c22 + j + 8, _mm256_add_ps(u3b, p5b));
                _mm256_storeu_ps(c12 + j,     _mm256_add_ps(_mm256_add_ps(u2a, p5a), _mm256_loadu_ps(c11 + j)));
                _mm256_storeu_ps(c12 + j + 8, _mm256_add_ps(_mm256_add_ps(u2b, p5b), _mm256_loadu_ps(c11 + j + 8)));
            }
        }

        copy_A_128_xissp(A22, lda, ws256s4.Acopy, ws256s4.xi);
        for (int jb = 0; jb < 8; ++jb) {
            float *yp = ws256s4.Yb + jb * BP16_STRIDE;
            sub_packed_minus_row_ssp(yp, B21 + jb * 16, ldb, ws256s4.neg_eta);
            run_panel_sub(ws256s4.Acopy, yp, C21 + jb * 16, ldc, ws256s4.xi, ws256s4.neg_eta);
        }

        copy_A_128_xissp(A12, lda, ws256s4.Acopy, ws256s4.xi);
        for (int jb = 0; jb < 8; ++jb) {
            pack_panel_ssp(B21 + jb * 16, ldb, ws256s4.Bp, ws256s4.neg_eta);
            run_panel_addx(ws256s4.Acopy, ws256s4.Bp, C11 + jb * 16, ldc, ws256s4.xi, ws256s4.neg_eta, ws256s4.Xb + jb * 16);
        }
}
#endif
void challenge_gemm(const float *A,const float *B,float *C,int M,int N,int K){
#if defined(__AVX2__) && defined(__FMA__)
    if(M==256 && N==256 && K==256){strassen_256(A,256,B,256,C,256);return;}
#endif
    gemm_fallback(A,B,C,M,N,K);
}
