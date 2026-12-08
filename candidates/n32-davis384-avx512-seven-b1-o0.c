/* 1337isnot1337. The AVX-512 variant of our #384 seven-product scheme
 * (https://autoprize.org/api/submission?id=384) keeps 4x7 output row vectors alive
 * through depth 16. The fallback is our #410 adaptation of rpinho #381
 * (https://autoprize.org/api/submission?id=410). */
/* Derived from rpinho, AutoPrize #381 (https://autoprize.org/api/submission?id=381).
 * Expand the original four-row pipeline to exactly cover 32 rows with wider tiles.
 * Two spare vectors accumulate a fifth row. Six-row tiles also recycle a B register
 * pair by loading each successor after the current depth's final multiply. */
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

#define TILE5_ODD(K) \
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss -128+4*" #K "(%[ap2]), %%ymm14\n\t"\
        "vmovups 0+128*" #K "(%[bp]), %%ymm8\n\t"\
        "vmovups 32+128*" #K "(%[bp]), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 0+4*" #K "(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 0+4*" #K "(%[ax]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm12\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm13\n\t"\
        "vbroadcastss 4+4*" #K "(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss -124+4*" #K "(%[ap]), %%ymm15\n\t"
#define TILE5_EVEN(K) \
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss -128+4*" #K "(%[ap2]), %%ymm14\n\t"\
        "vmovups 0+128*" #K "(%[bp]), %%ymm10\n\t"\
        "vmovups 32+128*" #K "(%[bp]), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 0+4*" #K "(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 0+4*" #K "(%[ax]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm12\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm13\n\t"\
        "vbroadcastss 4+4*" #K "(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss -124+4*" #K "(%[ap]), %%ymm15\n\t"
static inline __attribute__((always_inline)) void rows5(const float*a,const float*b,float*c) {
    __asm__ volatile(
        "vmovups -128(%[bp]), %%ymm8\n\t"
        "vmovups  -96(%[bp]), %%ymm9\n\t"
        "vbroadcastss    0(%[ap2]), %%ymm14\n\t"
        "vbroadcastss -128(%[ap]),  %%ymm15\n\t"
        "vmulps %%ymm8, %%ymm14, %%ymm6\n\t"
        "vmulps %%ymm9, %%ymm14, %%ymm7\n\t"
        "vbroadcastss -128(%[ap2]), %%ymm14\n\t"
        "vmovups    0(%[bp]), %%ymm10\n\t"
        "vmovups   32(%[bp]), %%ymm11\n\t"
        "vmulps %%ymm8, %%ymm15, %%ymm0\n\t"
        "vmulps %%ymm9, %%ymm15, %%ymm1\n\t"
        "vbroadcastss    0(%[ap]),  %%ymm15\n\t"
        "vmulps %%ymm8, %%ymm14, %%ymm4\n\t"
        "vmulps %%ymm9, %%ymm14, %%ymm5\n\t"
        "vbroadcastss 0(%[ax]), %%ymm14\n\t"
        "vmulps %%ymm8, %%ymm14, %%ymm12\n\t"
        "vmulps %%ymm9, %%ymm14, %%ymm13\n\t"
        "vbroadcastss    4(%[ap2]), %%ymm14\n\t"
        "vmulps %%ymm8, %%ymm15, %%ymm2\n\t"
        "vmulps %%ymm9, %%ymm15, %%ymm3\n\t"
        "vbroadcastss -124(%[ap]),  %%ymm15\n\t"
        TILE5_ODD(1)
        TILE5_EVEN(2)
        TILE5_ODD(3)
        TILE5_EVEN(4)
        TILE5_ODD(5)
        TILE5_EVEN(6)
        TILE5_ODD(7)
        TILE5_EVEN(8)
        TILE5_ODD(9)
        TILE5_EVEN(10)
        TILE5_ODD(11)
        TILE5_EVEN(12)
        TILE5_ODD(13)
        TILE5_EVEN(14)
        TILE5_ODD(15)
        TILE5_EVEN(16)
        TILE5_ODD(17)
        TILE5_EVEN(18)
        TILE5_ODD(19)
        TILE5_EVEN(20)
        TILE5_ODD(21)
        TILE5_EVEN(22)
        TILE5_ODD(23)
        TILE5_EVEN(24)
        TILE5_ODD(25)
        TILE5_EVEN(26)
        TILE5_ODD(27)
        TILE5_EVEN(28)
        TILE5_ODD(29)
        TILE5_EVEN(30)
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"
        "vbroadcastss -128+124(%[ap2]), %%ymm14\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"
        "vbroadcastss    0+124(%[ap]),  %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
        "vbroadcastss 124(%[ax]), %%ymm14\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm12\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm13\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
        "vmovups %%ymm6, 384(%[cp])\n\t"
        "vmovups %%ymm7, 416(%[cp])\n\t"
        "vmovups %%ymm12, 512(%[cp])\n\t"
        "vmovups %%ymm13, 544(%[cp])\n\t"
        "vmovups %%ymm0,   0(%[cp])\n\t"
        "vmovups %%ymm1,  32(%[cp])\n\t"
        "vmovups %%ymm4, 256(%[cp])\n\t"
        "vmovups %%ymm5, 288(%[cp])\n\t"
        "vmovups %%ymm2, 128(%[cp])\n\t"
        "vmovups %%ymm3, 160(%[cp])\n\t"
        : : [ap] "r"(a+32), [ap2] "r"(a+96), [ax] "r"(a+128), [bp] "r"(b+32), [cp] "r"(c)
        : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "memory");
}
#define TILE4_ODD(K) \
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss -128+4*" #K "(%[ap2]), %%ymm14\n\t"\
        "vmovups 0+128*" #K "(%[bp]), %%ymm8\n\t"\
        "vmovups 32+128*" #K "(%[bp]), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 0+4*" #K "(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 4+4*" #K "(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss -124+4*" #K "(%[ap]), %%ymm15\n\t"
#define TILE4_EVEN(K) \
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss -128+4*" #K "(%[ap2]), %%ymm14\n\t"\
        "vmovups 0+128*" #K "(%[bp]), %%ymm10\n\t"\
        "vmovups 32+128*" #K "(%[bp]), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 0+4*" #K "(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 4+4*" #K "(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss -124+4*" #K "(%[ap]), %%ymm15\n\t"
static inline __attribute__((always_inline)) void rows4(const float*a,const float*b,float*c) {
    __asm__ volatile(
        "vmovups -128(%[bp]), %%ymm8\n\t"
        "vmovups  -96(%[bp]), %%ymm9\n\t"
        "vbroadcastss    0(%[ap2]), %%ymm14\n\t"
        "vbroadcastss -128(%[ap]),  %%ymm15\n\t"
        "vmulps %%ymm8, %%ymm14, %%ymm6\n\t"
        "vmulps %%ymm9, %%ymm14, %%ymm7\n\t"
        "vbroadcastss -128(%[ap2]), %%ymm14\n\t"
        "vmovups    0(%[bp]), %%ymm10\n\t"
        "vmovups   32(%[bp]), %%ymm11\n\t"
        "vmulps %%ymm8, %%ymm15, %%ymm0\n\t"
        "vmulps %%ymm9, %%ymm15, %%ymm1\n\t"
        "vbroadcastss    0(%[ap]),  %%ymm15\n\t"
        "vmulps %%ymm8, %%ymm14, %%ymm4\n\t"
        "vmulps %%ymm9, %%ymm14, %%ymm5\n\t"
        "vbroadcastss    4(%[ap2]), %%ymm14\n\t"
        "vmulps %%ymm8, %%ymm15, %%ymm2\n\t"
        "vmulps %%ymm9, %%ymm15, %%ymm3\n\t"
        "vbroadcastss -124(%[ap]),  %%ymm15\n\t"
        TILE4_ODD(1)
        TILE4_EVEN(2)
        TILE4_ODD(3)
        TILE4_EVEN(4)
        TILE4_ODD(5)
        TILE4_EVEN(6)
        TILE4_ODD(7)
        TILE4_EVEN(8)
        TILE4_ODD(9)
        TILE4_EVEN(10)
        TILE4_ODD(11)
        TILE4_EVEN(12)
        TILE4_ODD(13)
        TILE4_EVEN(14)
        TILE4_ODD(15)
        TILE4_EVEN(16)
        TILE4_ODD(17)
        TILE4_EVEN(18)
        TILE4_ODD(19)
        TILE4_EVEN(20)
        TILE4_ODD(21)
        TILE4_EVEN(22)
        TILE4_ODD(23)
        TILE4_EVEN(24)
        TILE4_ODD(25)
        TILE4_EVEN(26)
        TILE4_ODD(27)
        TILE4_EVEN(28)
        TILE4_ODD(29)
        TILE4_EVEN(30)
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"
        "vbroadcastss -128+124(%[ap2]), %%ymm14\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"
        "vbroadcastss    0+124(%[ap]),  %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
        "vmovups %%ymm6, 384(%[cp])\n\t"
        "vmovups %%ymm7, 416(%[cp])\n\t"
        "vmovups %%ymm0,   0(%[cp])\n\t"
        "vmovups %%ymm1,  32(%[cp])\n\t"
        "vmovups %%ymm4, 256(%[cp])\n\t"
        "vmovups %%ymm5, 288(%[cp])\n\t"
        "vmovups %%ymm2, 128(%[cp])\n\t"
        "vmovups %%ymm3, 160(%[cp])\n\t"
        : : [ap] "r"(a+32), [ap2] "r"(a+96), [ax] "r"(a+0), [bp] "r"(b+32), [cp] "r"(c)
        : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "memory");
}
static void __attribute__((aligned(64))) portable32(const float *restrict a,const float *restrict b,float *restrict c,int m,int n,int k) {
    if(__builtin_expect((m^32)|(n^32)|(k^32),0)){rectangular(a,b,c,m,n,k);return;}
    for(int panel=0;panel<32;panel+=16) { int i=0;
        #pragma GCC unroll 2
        for(int group=0;group<4;++group,i+=5) rows5(a+i*32,b+panel,c+i*32+panel);
        #pragma GCC unroll 2
        for(int group=0;group<3;++group,i+=4) rows4(a+i*32,b+panel,c+i*32+panel);
    }
}

#define DOT7_SEED(K) \
            "vmovups 0+128*" #K "(%[b]), %%zmm28\n\t"\
            "vmulps 0+4*" #K "(%[a])%{1to16%}, %%zmm28, %%zmm0\n\t"\
            "vmulps 128+4*" #K "(%[a])%{1to16%}, %%zmm28, %%zmm1\n\t"\
            "vmulps 256+4*" #K "(%[a])%{1to16%}, %%zmm28, %%zmm2\n\t"\
            "vmulps 384+4*" #K "(%[a])%{1to16%}, %%zmm28, %%zmm3\n\t"\
            "vmovups 2048+128*" #K "(%[b]), %%zmm29\n\t"\
            "vmulps 64+4*" #K "(%[a])%{1to16%}, %%zmm29, %%zmm4\n\t"\
            "vmulps 192+4*" #K "(%[a])%{1to16%}, %%zmm29, %%zmm5\n\t"\
            "vmulps 320+4*" #K "(%[a])%{1to16%}, %%zmm29, %%zmm6\n\t"\
            "vmulps 448+4*" #K "(%[a])%{1to16%}, %%zmm29, %%zmm7\n\t"\
            "vmovups 0+64*" #K "(%[y]), %%zmm30\n\t"\
            "vmulps 0+4*" #K "(%[x])%{1to16%}, %%zmm30, %%zmm8\n\t"\
            "vmulps 64+4*" #K "(%[x])%{1to16%}, %%zmm30, %%zmm9\n\t"\
            "vmulps 128+4*" #K "(%[x])%{1to16%}, %%zmm30, %%zmm10\n\t"\
            "vmulps 192+4*" #K "(%[x])%{1to16%}, %%zmm30, %%zmm11\n\t"\
            "vmovups 1024+64*" #K "(%[y]), %%zmm31\n\t"\
            "vmulps 256+4*" #K "(%[x])%{1to16%}, %%zmm31, %%zmm12\n\t"\
            "vmulps 320+4*" #K "(%[x])%{1to16%}, %%zmm31, %%zmm13\n\t"\
            "vmulps 384+4*" #K "(%[x])%{1to16%}, %%zmm31, %%zmm14\n\t"\
            "vmulps 448+4*" #K "(%[x])%{1to16%}, %%zmm31, %%zmm15\n\t"\
            "vmovups 2048+64*" #K "(%[y]), %%zmm28\n\t"\
            "vmulps 512+4*" #K "(%[x])%{1to16%}, %%zmm28, %%zmm16\n\t"\
            "vmulps 576+4*" #K "(%[x])%{1to16%}, %%zmm28, %%zmm17\n\t"\
            "vmulps 640+4*" #K "(%[x])%{1to16%}, %%zmm28, %%zmm18\n\t"\
            "vmulps 704+4*" #K "(%[x])%{1to16%}, %%zmm28, %%zmm19\n\t"\
            "vmovups 2112+128*" #K "(%[b]), %%zmm29\n\t"\
            "vmulps 768+4*" #K "(%[x])%{1to16%}, %%zmm29, %%zmm20\n\t"\
            "vmulps 832+4*" #K "(%[x])%{1to16%}, %%zmm29, %%zmm21\n\t"\
            "vmulps 896+4*" #K "(%[x])%{1to16%}, %%zmm29, %%zmm22\n\t"\
            "vmulps 960+4*" #K "(%[x])%{1to16%}, %%zmm29, %%zmm23\n\t"\
            "vmovups 3072+64*" #K "(%[y]), %%zmm30\n\t"\
            "vmulps 2112+4*" #K "(%[a])%{1to16%}, %%zmm30, %%zmm24\n\t"\
            "vmulps 2240+4*" #K "(%[a])%{1to16%}, %%zmm30, %%zmm25\n\t"\
            "vmulps 2368+4*" #K "(%[a])%{1to16%}, %%zmm30, %%zmm26\n\t"\
            "vmulps 2496+4*" #K "(%[a])%{1to16%}, %%zmm30, %%zmm27\n\t"
#define DOT7_FMA(K) \
            "vmovups 0+128*" #K "(%[b]), %%zmm28\n\t"\
            "vfmadd231ps 0+4*" #K "(%[a])%{1to16%}, %%zmm28, %%zmm0\n\t"\
            "vfmadd231ps 128+4*" #K "(%[a])%{1to16%}, %%zmm28, %%zmm1\n\t"\
            "vfmadd231ps 256+4*" #K "(%[a])%{1to16%}, %%zmm28, %%zmm2\n\t"\
            "vfmadd231ps 384+4*" #K "(%[a])%{1to16%}, %%zmm28, %%zmm3\n\t"\
            "vmovups 2048+128*" #K "(%[b]), %%zmm29\n\t"\
            "vfmadd231ps 64+4*" #K "(%[a])%{1to16%}, %%zmm29, %%zmm4\n\t"\
            "vfmadd231ps 192+4*" #K "(%[a])%{1to16%}, %%zmm29, %%zmm5\n\t"\
            "vfmadd231ps 320+4*" #K "(%[a])%{1to16%}, %%zmm29, %%zmm6\n\t"\
            "vfmadd231ps 448+4*" #K "(%[a])%{1to16%}, %%zmm29, %%zmm7\n\t"\
            "vmovups 0+64*" #K "(%[y]), %%zmm30\n\t"\
            "vfmadd231ps 0+4*" #K "(%[x])%{1to16%}, %%zmm30, %%zmm8\n\t"\
            "vfmadd231ps 64+4*" #K "(%[x])%{1to16%}, %%zmm30, %%zmm9\n\t"\
            "vfmadd231ps 128+4*" #K "(%[x])%{1to16%}, %%zmm30, %%zmm10\n\t"\
            "vfmadd231ps 192+4*" #K "(%[x])%{1to16%}, %%zmm30, %%zmm11\n\t"\
            "vmovups 1024+64*" #K "(%[y]), %%zmm31\n\t"\
            "vfmadd231ps 256+4*" #K "(%[x])%{1to16%}, %%zmm31, %%zmm12\n\t"\
            "vfmadd231ps 320+4*" #K "(%[x])%{1to16%}, %%zmm31, %%zmm13\n\t"\
            "vfmadd231ps 384+4*" #K "(%[x])%{1to16%}, %%zmm31, %%zmm14\n\t"\
            "vfmadd231ps 448+4*" #K "(%[x])%{1to16%}, %%zmm31, %%zmm15\n\t"\
            "vmovups 2048+64*" #K "(%[y]), %%zmm28\n\t"\
            "vfmadd231ps 512+4*" #K "(%[x])%{1to16%}, %%zmm28, %%zmm16\n\t"\
            "vfmadd231ps 576+4*" #K "(%[x])%{1to16%}, %%zmm28, %%zmm17\n\t"\
            "vfmadd231ps 640+4*" #K "(%[x])%{1to16%}, %%zmm28, %%zmm18\n\t"\
            "vfmadd231ps 704+4*" #K "(%[x])%{1to16%}, %%zmm28, %%zmm19\n\t"\
            "vmovups 2112+128*" #K "(%[b]), %%zmm29\n\t"\
            "vfmadd231ps 768+4*" #K "(%[x])%{1to16%}, %%zmm29, %%zmm20\n\t"\
            "vfmadd231ps 832+4*" #K "(%[x])%{1to16%}, %%zmm29, %%zmm21\n\t"\
            "vfmadd231ps 896+4*" #K "(%[x])%{1to16%}, %%zmm29, %%zmm22\n\t"\
            "vfmadd231ps 960+4*" #K "(%[x])%{1to16%}, %%zmm29, %%zmm23\n\t"\
            "vmovups 3072+64*" #K "(%[y]), %%zmm30\n\t"\
            "vfmadd231ps 2112+4*" #K "(%[a])%{1to16%}, %%zmm30, %%zmm24\n\t"\
            "vfmadd231ps 2240+4*" #K "(%[a])%{1to16%}, %%zmm30, %%zmm25\n\t"\
            "vfmadd231ps 2368+4*" #K "(%[a])%{1to16%}, %%zmm30, %%zmm26\n\t"\
            "vfmadd231ps 2496+4*" #K "(%[a])%{1to16%}, %%zmm30, %%zmm27\n\t"
static __attribute__((target("avx512f"),noinline,aligned(64))) void all_seven(const float *a,const float *b,float*c) {
    _Alignas(64) float x[4][64];
    _Alignas(64) float y[4][256];
    for(int k=0;k<16;++k) {
        __m512 b11=_mm512_loadu_ps(b+k*32),b12=_mm512_loadu_ps(b+k*32+16);
        __m512 b21=_mm512_loadu_ps(b+k*32+512),b22=_mm512_loadu_ps(b+k*32+528);
        __m512 t1=_mm512_sub_ps(b12,b11),t2=_mm512_sub_ps(b22,t1);
        _mm512_store_ps(y[0]+k*16,t1);_mm512_store_ps(y[1]+k*16,t2);
        _mm512_store_ps(y[2]+k*16,_mm512_sub_ps(b22,b12));_mm512_store_ps(y[3]+k*16,_mm512_sub_ps(t2,b21));
    }
    for(int i=0;i<16;i+=4) {
        for(int r=0;r<4;++r) {
            const float*q=a+(i+r)*32;
            __m512 a11=_mm512_loadu_ps(q),a12=_mm512_loadu_ps(q+16),a21=_mm512_loadu_ps(q+512),a22=_mm512_loadu_ps(q+528);
            __m512 s1=_mm512_add_ps(a21,a22),s2=_mm512_sub_ps(s1,a11);
            _mm512_store_ps(x[0]+r*16,s1);_mm512_store_ps(x[1]+r*16,s2);
            _mm512_store_ps(x[2]+r*16,_mm512_sub_ps(a11,a21));_mm512_store_ps(x[3]+r*16,_mm512_sub_ps(a12,s2));
        }
        __asm__ volatile(
            DOT7_SEED(0)
            DOT7_FMA(1)
            DOT7_FMA(2)
            DOT7_FMA(3)
            DOT7_FMA(4)
            DOT7_FMA(5)
            DOT7_FMA(6)
            DOT7_FMA(7)
            DOT7_FMA(8)
            DOT7_FMA(9)
            DOT7_FMA(10)
            DOT7_FMA(11)
            DOT7_FMA(12)
            DOT7_FMA(13)
            DOT7_FMA(14)
            DOT7_FMA(15)
            "vaddps %%zmm4, %%zmm0, %%zmm28\n\t"
            "vaddps %%zmm12, %%zmm0, %%zmm29\n\t"
            "vaddps %%zmm8, %%zmm29, %%zmm30\n\t"
            "vmovups %%zmm28, 0(%[c])\n\t"
            "vaddps %%zmm20, %%zmm30, %%zmm28\n\t"
            "vmovups %%zmm28, 64(%[c])\n\t"
            "vaddps %%zmm16, %%zmm30, %%zmm30\n\t"
            "vmovups %%zmm30, 2112(%[c])\n\t"
            "vaddps %%zmm16, %%zmm29, %%zmm29\n\t"
            "vsubps %%zmm24, %%zmm29, %%zmm29\n\t"
            "vmovups %%zmm29, 2048(%[c])\n\t"
            "vaddps %%zmm5, %%zmm1, %%zmm28\n\t"
            "vaddps %%zmm13, %%zmm1, %%zmm29\n\t"
            "vaddps %%zmm9, %%zmm29, %%zmm30\n\t"
            "vmovups %%zmm28, 128(%[c])\n\t"
            "vaddps %%zmm21, %%zmm30, %%zmm28\n\t"
            "vmovups %%zmm28, 192(%[c])\n\t"
            "vaddps %%zmm17, %%zmm30, %%zmm30\n\t"
            "vmovups %%zmm30, 2240(%[c])\n\t"
            "vaddps %%zmm17, %%zmm29, %%zmm29\n\t"
            "vsubps %%zmm25, %%zmm29, %%zmm29\n\t"
            "vmovups %%zmm29, 2176(%[c])\n\t"
            "vaddps %%zmm6, %%zmm2, %%zmm28\n\t"
            "vaddps %%zmm14, %%zmm2, %%zmm29\n\t"
            "vaddps %%zmm10, %%zmm29, %%zmm30\n\t"
            "vmovups %%zmm28, 256(%[c])\n\t"
            "vaddps %%zmm22, %%zmm30, %%zmm28\n\t"
            "vmovups %%zmm28, 320(%[c])\n\t"
            "vaddps %%zmm18, %%zmm30, %%zmm30\n\t"
            "vmovups %%zmm30, 2368(%[c])\n\t"
            "vaddps %%zmm18, %%zmm29, %%zmm29\n\t"
            "vsubps %%zmm26, %%zmm29, %%zmm29\n\t"
            "vmovups %%zmm29, 2304(%[c])\n\t"
            "vaddps %%zmm7, %%zmm3, %%zmm28\n\t"
            "vaddps %%zmm15, %%zmm3, %%zmm29\n\t"
            "vaddps %%zmm11, %%zmm29, %%zmm30\n\t"
            "vmovups %%zmm28, 384(%[c])\n\t"
            "vaddps %%zmm23, %%zmm30, %%zmm28\n\t"
            "vmovups %%zmm28, 448(%[c])\n\t"
            "vaddps %%zmm19, %%zmm30, %%zmm30\n\t"
            "vmovups %%zmm30, 2496(%[c])\n\t"
            "vaddps %%zmm19, %%zmm29, %%zmm29\n\t"
            "vsubps %%zmm27, %%zmm29, %%zmm29\n\t"
            "vmovups %%zmm29, 2432(%[c])\n\t"
            : : [a] "r"(a+i*32), [b] "r"(b), [x] "r"(x), [c] "r"(c+i*32), [y] "r"(y)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm23", "zmm24", "zmm25", "zmm26", "zmm27", "zmm28", "zmm29", "zmm30", "zmm31", "memory");
    }
}
#undef DOT7_FMA
#undef DOT7_SEED
void __attribute__((aligned(64))) challenge_gemm(const float *a,const float *b,float*c,int m,int n,int k) {
    if(__builtin_expect(((m^32)|(n^32)|(k^32))==0,1) && __builtin_cpu_supports("avx512f")) {all_seven(a,b,c);return;}
    portable32(a,b,c,m,n,k);
}
