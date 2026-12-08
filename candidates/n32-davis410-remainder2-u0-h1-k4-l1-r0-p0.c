/* 1337isnot1337, derived from our #410 extension to rpinho #381.
 * https://autoprize.org/api/submission?id=410
 * https://autoprize.org/api/submission?id=381
 * Cover 30 rows with 6x16 tiles. The remaining two rows form a full-width 2x32 outer product, packing both B panels from the live vectors during that traversal. */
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
#define KSTEP6 \
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss -64(%[ap],%[stride],2), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 64(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss -64(%[ap],%[stride],4), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm12\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm13\n\t"\
        "vbroadcastss 64(%[ap],%[stride],4), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm10\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm11\n\t"\
        "vbroadcastss 68(%[ap],%[stride],2), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
        "vmovups 64(%[bp]), %%ymm8\n\t"\
        "vmovups 96(%[bp]), %%ymm9\n\t"\
        "vbroadcastss -60(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss -60(%[ap],%[stride],2), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 68(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss -60(%[ap],%[stride],4), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm12\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm13\n\t"\
        "vbroadcastss 68(%[ap],%[stride],4), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm10\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm11\n\t"\
        "vbroadcastss 72(%[ap],%[stride],2), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
        "vmovups 0(%[bp],%[stride],1), %%ymm8\n\t"\
        "vmovups 32(%[bp],%[stride],1), %%ymm9\n\t"\
        "vbroadcastss -56(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss -56(%[ap],%[stride],2), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 72(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss -56(%[ap],%[stride],4), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm12\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm13\n\t"\
        "vbroadcastss 72(%[ap],%[stride],4), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm10\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm11\n\t"\
        "vbroadcastss 76(%[ap],%[stride],2), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
        "vmovups 64(%[bp],%[stride],1), %%ymm8\n\t"\
        "vmovups 96(%[bp],%[stride],1), %%ymm9\n\t"\
        "vbroadcastss -52(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss -52(%[ap],%[stride],2), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 76(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss -52(%[ap],%[stride],4), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm12\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm13\n\t"\
        "vbroadcastss 76(%[ap],%[stride],4), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm10\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm11\n\t"\
        "vbroadcastss 80(%[ap],%[stride],2), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
        "vmovups 0(%[bp],%[stride],2), %%ymm8\n\t"\
        "vmovups 32(%[bp],%[stride],2), %%ymm9\n\t"\
        "vbroadcastss -48(%[ap]), %%ymm15\n\t"\
        "add $16, %[ap]\n\t"\
        "add $256, %[bp]\n\t"
static __attribute__((always_inline)) inline void tile6(const float *a,const float *b,float*c) {
    size_t ap=(size_t)a+64,bp=(size_t)b,cp=(size_t)c+64;
    unsigned count=7;
    __asm__ volatile(
        "vxorps %%ymm0, %%ymm0, %%ymm0\n\t"
        "vxorps %%ymm1, %%ymm1, %%ymm1\n\t"
        "vxorps %%ymm2, %%ymm2, %%ymm2\n\t"
        "vxorps %%ymm3, %%ymm3, %%ymm3\n\t"
        "vxorps %%ymm4, %%ymm4, %%ymm4\n\t"
        "vxorps %%ymm5, %%ymm5, %%ymm5\n\t"
        "vxorps %%ymm6, %%ymm6, %%ymm6\n\t"
        "vxorps %%ymm7, %%ymm7, %%ymm7\n\t"
        "vxorps %%ymm12, %%ymm12, %%ymm12\n\t"
        "vxorps %%ymm13, %%ymm13, %%ymm13\n\t"
        "vxorps %%ymm10, %%ymm10, %%ymm10\n\t"
        "vxorps %%ymm11, %%ymm11, %%ymm11\n\t"
        "vmovups 0(%[bp]), %%ymm8\n\t"
        "vmovups 32(%[bp]), %%ymm9\n\t"
        "vbroadcastss 64(%[ap],%[stride],2), %%ymm14\n\t"
        "vbroadcastss -64(%[ap]),  %%ymm15\n\t"
        ".p2align 5\n\t"
        "1:\n\t"
        KSTEP6
        "dec %k[count]\n\t"
        "jnz 1b\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
        "vbroadcastss -64(%[ap],%[stride],2), %%ymm14\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
        "vbroadcastss 64(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
        "vbroadcastss -64(%[ap],%[stride],4), %%ymm14\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm12\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm13\n\t"
        "vbroadcastss 64(%[ap],%[stride],4), %%ymm14\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm10\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm11\n\t"
        "vbroadcastss 68(%[ap],%[stride],2), %%ymm14\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
        "vmovups 64(%[bp]), %%ymm8\n\t"
        "vmovups 96(%[bp]), %%ymm9\n\t"
        "vbroadcastss -60(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
        "vbroadcastss -60(%[ap],%[stride],2), %%ymm14\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
        "vbroadcastss 68(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
        "vbroadcastss -60(%[ap],%[stride],4), %%ymm14\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm12\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm13\n\t"
        "vbroadcastss 68(%[ap],%[stride],4), %%ymm14\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm10\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm11\n\t"
        "vbroadcastss 72(%[ap],%[stride],2), %%ymm14\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
        "vmovups 0(%[bp],%[stride],1), %%ymm8\n\t"
        "vmovups 32(%[bp],%[stride],1), %%ymm9\n\t"
        "vbroadcastss -56(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
        "vbroadcastss -56(%[ap],%[stride],2), %%ymm14\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
        "vbroadcastss 72(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
        "vbroadcastss -56(%[ap],%[stride],4), %%ymm14\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm12\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm13\n\t"
        "vbroadcastss 72(%[ap],%[stride],4), %%ymm14\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm10\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm11\n\t"
        "vbroadcastss 76(%[ap],%[stride],2), %%ymm14\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
        "vmovups 64(%[bp],%[stride],1), %%ymm8\n\t"
        "vmovups 96(%[bp],%[stride],1), %%ymm9\n\t"
        "vbroadcastss -52(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
        "vbroadcastss -52(%[ap],%[stride],2), %%ymm14\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
        "vbroadcastss 76(%[ap]),  %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
        "vbroadcastss -52(%[ap],%[stride],4), %%ymm14\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm12\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm13\n\t"
        "vbroadcastss 76(%[ap],%[stride],4), %%ymm14\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm10\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm11\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
        "vmovups %%ymm6, 64(%[cp],%[stride],2)\n\t"
        "vmovups %%ymm7, 96(%[cp],%[stride],2)\n\t"
        "vmovups %%ymm12, -64(%[cp],%[stride],4)\n\t"
        "vmovups %%ymm13, -32(%[cp],%[stride],4)\n\t"
        "vmovups %%ymm10, 64(%[cp],%[stride],4)\n\t"
        "vmovups %%ymm11, 96(%[cp],%[stride],4)\n\t"
        "vmovups %%ymm0, -64(%[cp])\n\t"
        "vmovups %%ymm1, -32(%[cp])\n\t"
        "vmovups %%ymm4, -64(%[cp],%[stride],2)\n\t"
        "vmovups %%ymm5, -32(%[cp],%[stride],2)\n\t"
        "vmovups %%ymm2, 64(%[cp])\n\t"
        "vmovups %%ymm3, 96(%[cp])\n\t"
        : [ap] "+&r"(ap), [bp] "+&r"(bp), [count] "+&r"(count)
        : [stride] "r"((size_t)128), [cp] "r"(cp)
        : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory");
}
#undef KSTEP6
#define PACK0(K) \
        "vbroadcastss 0(%[a]), %%ymm12\n\t"\
        "vbroadcastss 128(%[a]), %%ymm13\n\t"\
        "vmovups 0+128*" #K "(%[b]), %%ymm8\n\t"\
        "vmovups 32+128*" #K "(%[b]), %%ymm9\n\t"\
        "vmovups 64+128*" #K "(%[b]), %%ymm10\n\t"\
        "vmovups 96+128*" #K "(%[b]), %%ymm11\n\t"\
        "vmulps %%ymm8, %%ymm12, %%ymm0\n\t"\
        "vmovaps %%ymm8, 0+64*" #K "(%[p0])\n\t"\
        "vmulps %%ymm8, %%ymm13, %%ymm4\n\t"\
        "vbroadcastss 4+4*" #K "(%[a]), %%ymm14\n\t"\
        "vmulps %%ymm9, %%ymm12, %%ymm1\n\t"\
        "vmovaps %%ymm9, 32+64*" #K "(%[p0])\n\t"\
        "vmulps %%ymm9, %%ymm13, %%ymm5\n\t"\
        "vbroadcastss 132+4*" #K "(%[a]), %%ymm15\n\t"\
        "vmulps %%ymm10, %%ymm12, %%ymm2\n\t"\
        "vmovaps %%ymm10, 0+64*" #K "(%[p1])\n\t"\
        "vmulps %%ymm10, %%ymm13, %%ymm6\n\t"\
        "vmulps %%ymm11, %%ymm12, %%ymm3\n\t"\
        "vmovaps %%ymm11, 32+64*" #K "(%[p1])\n\t"\
        "vmulps %%ymm11, %%ymm13, %%ymm7\n\t"
#define PACK1(K) \
        "vmovups 0+128*" #K "(%[b]), %%ymm8\n\t"\
        "vmovups 32+128*" #K "(%[b]), %%ymm9\n\t"\
        "vmovups 64+128*" #K "(%[b]), %%ymm10\n\t"\
        "vmovups 96+128*" #K "(%[b]), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm0\n\t"\
        "vmovaps %%ymm8, 0+64*" #K "(%[p0])\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm4\n\t"\
        "vbroadcastss 4+4*" #K "(%[a]), %%ymm12\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm1\n\t"\
        "vmovaps %%ymm9, 32+64*" #K "(%[p0])\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm5\n\t"\
        "vbroadcastss 132+4*" #K "(%[a]), %%ymm13\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm2\n\t"\
        "vmovaps %%ymm10, 0+64*" #K "(%[p1])\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm3\n\t"\
        "vmovaps %%ymm11, 32+64*" #K "(%[p1])\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"
#define PACK2(K) \
        "vmovups 0+128*" #K "(%[b]), %%ymm8\n\t"\
        "vmovups 32+128*" #K "(%[b]), %%ymm9\n\t"\
        "vmovups 64+128*" #K "(%[b]), %%ymm10\n\t"\
        "vmovups 96+128*" #K "(%[b]), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"\
        "vmovaps %%ymm8, 0+64*" #K "(%[p0])\n\t"\
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm4\n\t"\
        "vbroadcastss 4+4*" #K "(%[a]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"\
        "vmovaps %%ymm9, 32+64*" #K "(%[p0])\n\t"\
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm5\n\t"\
        "vbroadcastss 132+4*" #K "(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm12, %%ymm2\n\t"\
        "vmovaps %%ymm10, 0+64*" #K "(%[p1])\n\t"\
        "vfmadd231ps %%ymm10, %%ymm13, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm12, %%ymm3\n\t"\
        "vmovaps %%ymm11, 32+64*" #K "(%[p1])\n\t"\
        "vfmadd231ps %%ymm11, %%ymm13, %%ymm7\n\t"
#define PACK3(K) \
        "vmovups 0+128*" #K "(%[b]), %%ymm8\n\t"\
        "vmovups 32+128*" #K "(%[b]), %%ymm9\n\t"\
        "vmovups 64+128*" #K "(%[b]), %%ymm10\n\t"\
        "vmovups 96+128*" #K "(%[b]), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm0\n\t"\
        "vmovaps %%ymm8, 0+64*" #K "(%[p0])\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm1\n\t"\
        "vmovaps %%ymm9, 32+64*" #K "(%[p0])\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm5\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm2\n\t"\
        "vmovaps %%ymm10, 0+64*" #K "(%[p1])\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm3\n\t"\
        "vmovaps %%ymm11, 32+64*" #K "(%[p1])\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"
static inline __attribute__((always_inline)) void pack_remainder(const float *a,const float *b,float*c,float*p0,float*p1) {
    __asm__ volatile(
        PACK0(0)
        PACK1(1)
        PACK2(2)
        PACK1(3)
        PACK2(4)
        PACK1(5)
        PACK2(6)
        PACK1(7)
        PACK2(8)
        PACK1(9)
        PACK2(10)
        PACK1(11)
        PACK2(12)
        PACK1(13)
        PACK2(14)
        PACK1(15)
        PACK2(16)
        PACK1(17)
        PACK2(18)
        PACK1(19)
        PACK2(20)
        PACK1(21)
        PACK2(22)
        PACK1(23)
        PACK2(24)
        PACK1(25)
        PACK2(26)
        PACK1(27)
        PACK2(28)
        PACK1(29)
        PACK2(30)
        PACK3(31)
        "vmovups %%ymm0, 0(%[c])\n\t"
        "vmovups %%ymm1, 32(%[c])\n\t"
        "vmovups %%ymm2, 64(%[c])\n\t"
        "vmovups %%ymm3, 96(%[c])\n\t"
        "vmovups %%ymm4, 128(%[c])\n\t"
        "vmovups %%ymm5, 160(%[c])\n\t"
        "vmovups %%ymm6, 192(%[c])\n\t"
        "vmovups %%ymm7, 224(%[c])\n\t"
        : : [a] "r"(a),[b] "r"(b),[c] "r"(c),[p0] "r"(p0),[p1] "r"(p1)
        : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "memory");
}
void __attribute__((aligned(64))) challenge_gemm(const float*a,const float*b,float*c,int m,int n,int k) {
    if(__builtin_expect((m^32)|(n^32)|(k^32),0)) {rectangular(a,b,c,m,n,k);return;}
    _Alignas(64) float panel[2][16*32];
    pack_remainder(a+0,b,c+0,panel[0],panel[1]);
    for(int j=0;j<2;++j) {
        #pragma GCC unroll 1
        for(int i=2;i<32;i+=6) tile6(a+i*32,panel[j],c+i*32+16*j);
    }
}
