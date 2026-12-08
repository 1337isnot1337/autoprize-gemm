/* Packs a cache-sized band in depth, with four-way lane broadcasts constructed from contiguous row loads. */
/* Splits each AVX vector between two output rows and broadcasts four-column B vectors to both halves while packing. */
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
static __attribute__((always_inline)) inline void tile6x4(const float *a,const float *b,float *c) {
    __UINTPTR_TYPE__ ap=(__UINTPTR_TYPE__)a+128,bp=(__UINTPTR_TYPE__)b+128;int count=64;
    __asm__ volatile(
        "vxorps %%ymm0, %%ymm0, %%ymm0\n\t"
        "vxorps %%ymm1, %%ymm1, %%ymm1\n\t"
        "vxorps %%ymm2, %%ymm2, %%ymm2\n\t"
        "vxorps %%ymm3, %%ymm3, %%ymm3\n\t"
        "vxorps %%ymm4, %%ymm4, %%ymm4\n\t"
        "vxorps %%ymm5, %%ymm5, %%ymm5\n\t"
        "vxorps %%ymm6, %%ymm6, %%ymm6\n\t"
        "vxorps %%ymm7, %%ymm7, %%ymm7\n\t"
        "vxorps %%ymm8, %%ymm8, %%ymm8\n\t"
        "vxorps %%ymm9, %%ymm9, %%ymm9\n\t"
        "vxorps %%ymm10, %%ymm10, %%ymm10\n\t"
        "vxorps %%ymm11, %%ymm11, %%ymm11\n\t"
        ".p2align 5\n\t"
        "1:\n\t"
        "vmovaps -128(%[a]), %%ymm12\n\t"
        "vmovaps -96(%[a]), %%ymm13\n\t"
        "vmovaps -64(%[a]), %%ymm14\n\t"
        "vmovaps -128(%[b]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm0\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm4\n\t"
        "vfmadd231ps %%ymm14, %%ymm15, %%ymm8\n\t"
        "vmovaps -96(%[b]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm1\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm5\n\t"
        "vfmadd231ps %%ymm14, %%ymm15, %%ymm9\n\t"
        "vmovaps -64(%[b]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm14, %%ymm15, %%ymm10\n\t"
        "vmovaps -32(%[b]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm3\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm7\n\t"
        "vfmadd231ps %%ymm14, %%ymm15, %%ymm11\n\t"
        "vmovaps -32(%[a]), %%ymm12\n\t"
        "vmovaps 0(%[a]), %%ymm13\n\t"
        "vmovaps 32(%[a]), %%ymm14\n\t"
        "vmovaps 0(%[b]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm0\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm4\n\t"
        "vfmadd231ps %%ymm14, %%ymm15, %%ymm8\n\t"
        "vmovaps 32(%[b]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm1\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm5\n\t"
        "vfmadd231ps %%ymm14, %%ymm15, %%ymm9\n\t"
        "vmovaps 64(%[b]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm14, %%ymm15, %%ymm10\n\t"
        "vmovaps 96(%[b]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm3\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm7\n\t"
        "vfmadd231ps %%ymm14, %%ymm15, %%ymm11\n\t"
        "addq $192, %[a]\n\t"
        "addq $256, %[b]\n\t"
        "decl %k[g]\n\t"
        "jnz 1b\n\t"
        "vmovups %%xmm0, 0(%[c])\n\t"
        "vextractf128 $1, %%ymm0, 1024(%[c])\n\t"
        "vmovups %%xmm1, 16(%[c])\n\t"
        "vextractf128 $1, %%ymm1, 1040(%[c])\n\t"
        "vmovups %%xmm2, 32(%[c])\n\t"
        "vextractf128 $1, %%ymm2, 1056(%[c])\n\t"
        "vmovups %%xmm3, 48(%[c])\n\t"
        "vextractf128 $1, %%ymm3, 1072(%[c])\n\t"
        "vmovups %%xmm4, 2048(%[c])\n\t"
        "vextractf128 $1, %%ymm4, 3072(%[c])\n\t"
        "vmovups %%xmm5, 2064(%[c])\n\t"
        "vextractf128 $1, %%ymm5, 3088(%[c])\n\t"
        "vmovups %%xmm6, 2080(%[c])\n\t"
        "vextractf128 $1, %%ymm6, 3104(%[c])\n\t"
        "vmovups %%xmm7, 2096(%[c])\n\t"
        "vextractf128 $1, %%ymm7, 3120(%[c])\n\t"
        "vmovups %%xmm8, 4096(%[c])\n\t"
        "vextractf128 $1, %%ymm8, 5120(%[c])\n\t"
        "vmovups %%xmm9, 4112(%[c])\n\t"
        "vextractf128 $1, %%ymm9, 5136(%[c])\n\t"
        "vmovups %%xmm10, 4128(%[c])\n\t"
        "vextractf128 $1, %%ymm10, 5152(%[c])\n\t"
        "vmovups %%xmm11, 4144(%[c])\n\t"
        "vextractf128 $1, %%ymm11, 5168(%[c])\n\t"
        : [a] "+&r"(ap),[b] "+&r"(bp),[g] "+&r"(count) : [c] "r"(c)
        : "cc","memory","ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15");
}
static __attribute__((always_inline)) inline void add6x4(const float *a,const float *b,float *c) {
    __UINTPTR_TYPE__ ap=(__UINTPTR_TYPE__)a+128,bp=(__UINTPTR_TYPE__)b+128;int count=64;
    __asm__ volatile(
        "vmovups 0(%[c]), %%xmm0\n\t"
        "vinsertf128 $1,1024(%[c]), %%ymm0, %%ymm0\n\t"
        "vmovups 16(%[c]), %%xmm1\n\t"
        "vinsertf128 $1,1040(%[c]), %%ymm1, %%ymm1\n\t"
        "vmovups 32(%[c]), %%xmm2\n\t"
        "vinsertf128 $1,1056(%[c]), %%ymm2, %%ymm2\n\t"
        "vmovups 48(%[c]), %%xmm3\n\t"
        "vinsertf128 $1,1072(%[c]), %%ymm3, %%ymm3\n\t"
        "vmovups 2048(%[c]), %%xmm4\n\t"
        "vinsertf128 $1,3072(%[c]), %%ymm4, %%ymm4\n\t"
        "vmovups 2064(%[c]), %%xmm5\n\t"
        "vinsertf128 $1,3088(%[c]), %%ymm5, %%ymm5\n\t"
        "vmovups 2080(%[c]), %%xmm6\n\t"
        "vinsertf128 $1,3104(%[c]), %%ymm6, %%ymm6\n\t"
        "vmovups 2096(%[c]), %%xmm7\n\t"
        "vinsertf128 $1,3120(%[c]), %%ymm7, %%ymm7\n\t"
        "vmovups 4096(%[c]), %%xmm8\n\t"
        "vinsertf128 $1,5120(%[c]), %%ymm8, %%ymm8\n\t"
        "vmovups 4112(%[c]), %%xmm9\n\t"
        "vinsertf128 $1,5136(%[c]), %%ymm9, %%ymm9\n\t"
        "vmovups 4128(%[c]), %%xmm10\n\t"
        "vinsertf128 $1,5152(%[c]), %%ymm10, %%ymm10\n\t"
        "vmovups 4144(%[c]), %%xmm11\n\t"
        "vinsertf128 $1,5168(%[c]), %%ymm11, %%ymm11\n\t"
        ".p2align 5\n\t"
        "1:\n\t"
        "vmovaps -128(%[a]), %%ymm12\n\t"
        "vmovaps -96(%[a]), %%ymm13\n\t"
        "vmovaps -64(%[a]), %%ymm14\n\t"
        "vmovaps -128(%[b]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm0\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm4\n\t"
        "vfmadd231ps %%ymm14, %%ymm15, %%ymm8\n\t"
        "vmovaps -96(%[b]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm1\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm5\n\t"
        "vfmadd231ps %%ymm14, %%ymm15, %%ymm9\n\t"
        "vmovaps -64(%[b]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm14, %%ymm15, %%ymm10\n\t"
        "vmovaps -32(%[b]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm3\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm7\n\t"
        "vfmadd231ps %%ymm14, %%ymm15, %%ymm11\n\t"
        "vmovaps -32(%[a]), %%ymm12\n\t"
        "vmovaps 0(%[a]), %%ymm13\n\t"
        "vmovaps 32(%[a]), %%ymm14\n\t"
        "vmovaps 0(%[b]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm0\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm4\n\t"
        "vfmadd231ps %%ymm14, %%ymm15, %%ymm8\n\t"
        "vmovaps 32(%[b]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm1\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm5\n\t"
        "vfmadd231ps %%ymm14, %%ymm15, %%ymm9\n\t"
        "vmovaps 64(%[b]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm14, %%ymm15, %%ymm10\n\t"
        "vmovaps 96(%[b]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm3\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm7\n\t"
        "vfmadd231ps %%ymm14, %%ymm15, %%ymm11\n\t"
        "addq $192, %[a]\n\t"
        "addq $256, %[b]\n\t"
        "decl %k[g]\n\t"
        "jnz 1b\n\t"
        "vmovups %%xmm0, 0(%[c])\n\t"
        "vextractf128 $1, %%ymm0, 1024(%[c])\n\t"
        "vmovups %%xmm1, 16(%[c])\n\t"
        "vextractf128 $1, %%ymm1, 1040(%[c])\n\t"
        "vmovups %%xmm2, 32(%[c])\n\t"
        "vextractf128 $1, %%ymm2, 1056(%[c])\n\t"
        "vmovups %%xmm3, 48(%[c])\n\t"
        "vextractf128 $1, %%ymm3, 1072(%[c])\n\t"
        "vmovups %%xmm4, 2048(%[c])\n\t"
        "vextractf128 $1, %%ymm4, 3072(%[c])\n\t"
        "vmovups %%xmm5, 2064(%[c])\n\t"
        "vextractf128 $1, %%ymm5, 3088(%[c])\n\t"
        "vmovups %%xmm6, 2080(%[c])\n\t"
        "vextractf128 $1, %%ymm6, 3104(%[c])\n\t"
        "vmovups %%xmm7, 2096(%[c])\n\t"
        "vextractf128 $1, %%ymm7, 3120(%[c])\n\t"
        "vmovups %%xmm8, 4096(%[c])\n\t"
        "vextractf128 $1, %%ymm8, 5120(%[c])\n\t"
        "vmovups %%xmm9, 4112(%[c])\n\t"
        "vextractf128 $1, %%ymm9, 5136(%[c])\n\t"
        "vmovups %%xmm10, 4128(%[c])\n\t"
        "vextractf128 $1, %%ymm10, 5152(%[c])\n\t"
        "vmovups %%xmm11, 4144(%[c])\n\t"
        "vextractf128 $1, %%ymm11, 5168(%[c])\n\t"
        : [a] "+&r"(ap),[b] "+&r"(bp),[g] "+&r"(count) : [c] "r"(c)
        : "cc","memory","ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15");
}
static __attribute__((always_inline)) inline void tile4x4(const float *a,const float *b,float *c) {
    __UINTPTR_TYPE__ ap=(__UINTPTR_TYPE__)a+128,bp=(__UINTPTR_TYPE__)b+128;int count=64;
    __asm__ volatile(
        "vxorps %%ymm0, %%ymm0, %%ymm0\n\t"
        "vxorps %%ymm1, %%ymm1, %%ymm1\n\t"
        "vxorps %%ymm2, %%ymm2, %%ymm2\n\t"
        "vxorps %%ymm3, %%ymm3, %%ymm3\n\t"
        "vxorps %%ymm4, %%ymm4, %%ymm4\n\t"
        "vxorps %%ymm5, %%ymm5, %%ymm5\n\t"
        "vxorps %%ymm6, %%ymm6, %%ymm6\n\t"
        "vxorps %%ymm7, %%ymm7, %%ymm7\n\t"
        ".p2align 5\n\t"
        "1:\n\t"
        "vmovaps -128(%[a]), %%ymm8\n\t"
        "vmovaps -96(%[a]), %%ymm9\n\t"
        "vmovaps -128(%[b]), %%ymm10\n\t"
        "vfmadd231ps %%ymm8, %%ymm10, %%ymm0\n\t"
        "vfmadd231ps %%ymm9, %%ymm10, %%ymm4\n\t"
        "vmovaps -96(%[b]), %%ymm10\n\t"
        "vfmadd231ps %%ymm8, %%ymm10, %%ymm1\n\t"
        "vfmadd231ps %%ymm9, %%ymm10, %%ymm5\n\t"
        "vmovaps -64(%[b]), %%ymm10\n\t"
        "vfmadd231ps %%ymm8, %%ymm10, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm10, %%ymm6\n\t"
        "vmovaps -32(%[b]), %%ymm10\n\t"
        "vfmadd231ps %%ymm8, %%ymm10, %%ymm3\n\t"
        "vfmadd231ps %%ymm9, %%ymm10, %%ymm7\n\t"
        "vmovaps -64(%[a]), %%ymm8\n\t"
        "vmovaps -32(%[a]), %%ymm9\n\t"
        "vmovaps 0(%[b]), %%ymm10\n\t"
        "vfmadd231ps %%ymm8, %%ymm10, %%ymm0\n\t"
        "vfmadd231ps %%ymm9, %%ymm10, %%ymm4\n\t"
        "vmovaps 32(%[b]), %%ymm10\n\t"
        "vfmadd231ps %%ymm8, %%ymm10, %%ymm1\n\t"
        "vfmadd231ps %%ymm9, %%ymm10, %%ymm5\n\t"
        "vmovaps 64(%[b]), %%ymm10\n\t"
        "vfmadd231ps %%ymm8, %%ymm10, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm10, %%ymm6\n\t"
        "vmovaps 96(%[b]), %%ymm10\n\t"
        "vfmadd231ps %%ymm8, %%ymm10, %%ymm3\n\t"
        "vfmadd231ps %%ymm9, %%ymm10, %%ymm7\n\t"
        "addq $128, %[a]\n\t"
        "addq $256, %[b]\n\t"
        "decl %k[g]\n\t"
        "jnz 1b\n\t"
        "vmovups %%xmm0, 0(%[c])\n\t"
        "vextractf128 $1, %%ymm0, 1024(%[c])\n\t"
        "vmovups %%xmm1, 16(%[c])\n\t"
        "vextractf128 $1, %%ymm1, 1040(%[c])\n\t"
        "vmovups %%xmm2, 32(%[c])\n\t"
        "vextractf128 $1, %%ymm2, 1056(%[c])\n\t"
        "vmovups %%xmm3, 48(%[c])\n\t"
        "vextractf128 $1, %%ymm3, 1072(%[c])\n\t"
        "vmovups %%xmm4, 2048(%[c])\n\t"
        "vextractf128 $1, %%ymm4, 3072(%[c])\n\t"
        "vmovups %%xmm5, 2064(%[c])\n\t"
        "vextractf128 $1, %%ymm5, 3088(%[c])\n\t"
        "vmovups %%xmm6, 2080(%[c])\n\t"
        "vextractf128 $1, %%ymm6, 3104(%[c])\n\t"
        "vmovups %%xmm7, 2096(%[c])\n\t"
        "vextractf128 $1, %%ymm7, 3120(%[c])\n\t"
        : [a] "+&r"(ap),[b] "+&r"(bp),[g] "+&r"(count) : [c] "r"(c)
        : "cc","memory","ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15");
}
static __attribute__((always_inline)) inline void add4x4(const float *a,const float *b,float *c) {
    __UINTPTR_TYPE__ ap=(__UINTPTR_TYPE__)a+128,bp=(__UINTPTR_TYPE__)b+128;int count=64;
    __asm__ volatile(
        "vmovups 0(%[c]), %%xmm0\n\t"
        "vinsertf128 $1,1024(%[c]), %%ymm0, %%ymm0\n\t"
        "vmovups 16(%[c]), %%xmm1\n\t"
        "vinsertf128 $1,1040(%[c]), %%ymm1, %%ymm1\n\t"
        "vmovups 32(%[c]), %%xmm2\n\t"
        "vinsertf128 $1,1056(%[c]), %%ymm2, %%ymm2\n\t"
        "vmovups 48(%[c]), %%xmm3\n\t"
        "vinsertf128 $1,1072(%[c]), %%ymm3, %%ymm3\n\t"
        "vmovups 2048(%[c]), %%xmm4\n\t"
        "vinsertf128 $1,3072(%[c]), %%ymm4, %%ymm4\n\t"
        "vmovups 2064(%[c]), %%xmm5\n\t"
        "vinsertf128 $1,3088(%[c]), %%ymm5, %%ymm5\n\t"
        "vmovups 2080(%[c]), %%xmm6\n\t"
        "vinsertf128 $1,3104(%[c]), %%ymm6, %%ymm6\n\t"
        "vmovups 2096(%[c]), %%xmm7\n\t"
        "vinsertf128 $1,3120(%[c]), %%ymm7, %%ymm7\n\t"
        ".p2align 5\n\t"
        "1:\n\t"
        "vmovaps -128(%[a]), %%ymm8\n\t"
        "vmovaps -96(%[a]), %%ymm9\n\t"
        "vmovaps -128(%[b]), %%ymm10\n\t"
        "vfmadd231ps %%ymm8, %%ymm10, %%ymm0\n\t"
        "vfmadd231ps %%ymm9, %%ymm10, %%ymm4\n\t"
        "vmovaps -96(%[b]), %%ymm10\n\t"
        "vfmadd231ps %%ymm8, %%ymm10, %%ymm1\n\t"
        "vfmadd231ps %%ymm9, %%ymm10, %%ymm5\n\t"
        "vmovaps -64(%[b]), %%ymm10\n\t"
        "vfmadd231ps %%ymm8, %%ymm10, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm10, %%ymm6\n\t"
        "vmovaps -32(%[b]), %%ymm10\n\t"
        "vfmadd231ps %%ymm8, %%ymm10, %%ymm3\n\t"
        "vfmadd231ps %%ymm9, %%ymm10, %%ymm7\n\t"
        "vmovaps -64(%[a]), %%ymm8\n\t"
        "vmovaps -32(%[a]), %%ymm9\n\t"
        "vmovaps 0(%[b]), %%ymm10\n\t"
        "vfmadd231ps %%ymm8, %%ymm10, %%ymm0\n\t"
        "vfmadd231ps %%ymm9, %%ymm10, %%ymm4\n\t"
        "vmovaps 32(%[b]), %%ymm10\n\t"
        "vfmadd231ps %%ymm8, %%ymm10, %%ymm1\n\t"
        "vfmadd231ps %%ymm9, %%ymm10, %%ymm5\n\t"
        "vmovaps 64(%[b]), %%ymm10\n\t"
        "vfmadd231ps %%ymm8, %%ymm10, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm10, %%ymm6\n\t"
        "vmovaps 96(%[b]), %%ymm10\n\t"
        "vfmadd231ps %%ymm8, %%ymm10, %%ymm3\n\t"
        "vfmadd231ps %%ymm9, %%ymm10, %%ymm7\n\t"
        "addq $128, %[a]\n\t"
        "addq $256, %[b]\n\t"
        "decl %k[g]\n\t"
        "jnz 1b\n\t"
        "vmovups %%xmm0, 0(%[c])\n\t"
        "vextractf128 $1, %%ymm0, 1024(%[c])\n\t"
        "vmovups %%xmm1, 16(%[c])\n\t"
        "vextractf128 $1, %%ymm1, 1040(%[c])\n\t"
        "vmovups %%xmm2, 32(%[c])\n\t"
        "vextractf128 $1, %%ymm2, 1056(%[c])\n\t"
        "vmovups %%xmm3, 48(%[c])\n\t"
        "vextractf128 $1, %%ymm3, 1072(%[c])\n\t"
        "vmovups %%xmm4, 2048(%[c])\n\t"
        "vextractf128 $1, %%ymm4, 3072(%[c])\n\t"
        "vmovups %%xmm5, 2064(%[c])\n\t"
        "vextractf128 $1, %%ymm5, 3088(%[c])\n\t"
        "vmovups %%xmm6, 2080(%[c])\n\t"
        "vextractf128 $1, %%ymm6, 3104(%[c])\n\t"
        "vmovups %%xmm7, 2096(%[c])\n\t"
        "vextractf128 $1, %%ymm7, 3120(%[c])\n\t"
        : [a] "+&r"(ap),[b] "+&r"(bp),[g] "+&r"(count) : [c] "r"(c)
        : "cc","memory","ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15");
}
void challenge_gemm(const float *restrict a,const float *restrict b,float *restrict c,int m,int z,int k) {
    if(m!=256||z!=256||k!=256){rectangular(a,b,c,m,z,k);return;}
    static _Thread_local _Alignas(64) float bp[65536+32];
    _Alignas(64) float ap[3072];
    for(int kb=0;kb<256;kb+=128) {
        for(int j=0;j<256;j+=16) for(int t=0;t<128;++t) for(int v=0;v<4;++v) {
            __m128 x=_mm_loadu_ps(b+(kb+t)*256+j+4*v);_mm256_store_ps(bp+j*256+(t*4+v)*8,_mm256_insertf128_ps(_mm256_castps128_ps256(x),x,1));
        }
        for(int i=0;i<252;i+=6) {
            for(int t=0;t<128;t+=4)for(int p=0;p<3;++p){
                const float *ar=a+(i+2*p)*256+kb+t;
                __m256 v=_mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(ar)),_mm_loadu_ps(ar+256),1);
                _mm256_store_ps(ap+((t+0)*3+p)*8,_mm256_permute_ps(v,0));
                _mm256_store_ps(ap+((t+1)*3+p)*8,_mm256_permute_ps(v,85));
                _mm256_store_ps(ap+((t+2)*3+p)*8,_mm256_permute_ps(v,170));
                _mm256_store_ps(ap+((t+3)*3+p)*8,_mm256_permute_ps(v,255));
            }
            if(kb==0) for(int j=0;j<256;j+=16)tile6x4(ap,bp+j*256,c+i*256+j);
            else for(int j=0;j<256;j+=16)add6x4(ap,bp+j*256,c+i*256+j);
        }
        for(int i=252;i<256;i+=4) {
            for(int t=0;t<128;t+=4)for(int p=0;p<2;++p){
                const float *ar=a+(i+2*p)*256+kb+t;
                __m256 v=_mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(ar)),_mm_loadu_ps(ar+256),1);
                _mm256_store_ps(ap+((t+0)*2+p)*8,_mm256_permute_ps(v,0));
                _mm256_store_ps(ap+((t+1)*2+p)*8,_mm256_permute_ps(v,85));
                _mm256_store_ps(ap+((t+2)*2+p)*8,_mm256_permute_ps(v,170));
                _mm256_store_ps(ap+((t+3)*2+p)*8,_mm256_permute_ps(v,255));
            }
            if(kb==0) for(int j=0;j<256;j+=16)tile4x4(ap,bp+j*256,c+i*256+j);
            else for(int j=0;j<256;j+=16)add4x4(ap,bp+j*256,c+i*256+j);
        }
    }
}
