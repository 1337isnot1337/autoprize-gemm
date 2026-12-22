/* Power-of-two input balancing and compensated FP32 recovery by Davis. */
/* Share P0-P5+P7, P2-P10+P13, and P5+P10 across output pairs. Each finished common sum is stored to both targets from the same register. */
/* Single-level rank-15 algorithm. Two packed B panels preserve shared sums
   used by the later block products. The main tile accumulates 6 x 16. */
/*
Copyright (c) 2014, Sandia Corporation.
All rights reserved.

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/
/*
 * Single-thread FP32 GEMM for 128, using the known <3,3,2> rank-15
 * Hopcroft-Kerr tensor (15 block products in place of 18).
 *
 * Algorithm: J. Hopcroft and L. Kerr, "On minimizing the number of
 * multiplications necessary for matrix multiplication", SIAM J. Appl.
 * Math. 20(1), 1971, https://doi.org/10.1137/0120004.
 * Exact table: A. Benson and G. Ballard, "A framework for practical parallel
 * fast matrix multiplication", PPoPP 2015, codegen/algorithms/hk332-15-94
 * in https://github.com/arbenson/fast-matmul. Sandia BSD notice above.
 * Packing lineage: Claude's hk332_256_v1.c and tools/gen332.py, adapted
 * from tcb_dna #456, https://autoprize.org/api/submission?id=456,
 * with lineage from rpinho #451, https://autoprize.org/api/submission?id=451,
 * and kosters #231 / #251, https://autoprize.org/api/submission?id=231
 * and https://autoprize.org/api/submission?id=251.
 * The four-row, eight-depth A layout follows Davis #525,
 * https://autoprize.org/api/submission?id=525.
 * This implementation evaluates each leaf with ordinary FP32 FMA. Each
 * invocation reads fresh input and overwrites C. Scratch is thread-private.
 */
#include <stddef.h>
#include <string.h>

static void gemm_fallback(const float *restrict A, const float *restrict B,
                          float *restrict C, int M, int N, int K) {
    for (int i = 0; i < M; ++i) {
        float *ci = C + (size_t)i * N;
        const float *ai = A + (size_t)i * K;
        for (int j = 0; j < N; ++j) ci[j] = 0.0f;
        for (int k = 0; k < K; ++k) {
            float a = ai[k];
            const float *bk = B + (size_t)k * N;
            for (int j = 0; j < N; ++j) ci[j] += a * bk[j];
        }
    }
}

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>

#define PLAIN_DEPTH(ka, kb) \
        "vmovaps " #kb "(%[bp]), %%ymm8\n\t" \
        "vbroadcastss -64+" #ka "(%[a]), %%ymm12\n\t" \
        "vmovaps 32+" #kb "(%[bp]), %%ymm9\n\t" \
        "vbroadcastss -32+" #ka "(%[a]), %%ymm13\n\t" \
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
        "vbroadcastss 0+" #ka "(%[a]), %%ymm14\n\t" \
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t" \
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t" \
        "vbroadcastss 32+" #ka "(%[a]), %%ymm15\n\t" \
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"
#define SIX(ka,kb) \
        "vmovaps " #kb "(%[bp]), %%ymm12\n\t" \
        "vmovaps 32+" #kb "(%[bp]), %%ymm13\n\t" \
        "vbroadcastss -96+" #ka "(%[a]), %%ymm14\n\t" \
        "vbroadcastss -64+" #ka "(%[a]), %%ymm15\n\t" \
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm0\n\t" \
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm1\n\t" \
        "vbroadcastss -32+" #ka "(%[a]), %%ymm14\n\t" \
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm2\n\t" \
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm3\n\t" \
        "vbroadcastss 0+" #ka "(%[a]), %%ymm15\n\t" \
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm4\n\t" \
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm5\n\t" \
        "vbroadcastss 32+" #ka "(%[a]), %%ymm14\n\t" \
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm6\n\t" \
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm7\n\t" \
        "vbroadcastss 64+" #ka "(%[a]), %%ymm15\n\t" \
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm8\n\t" \
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm9\n\t" \
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm10\n\t" \
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm11\n\t"
/* Shared register-to-output schedules for the four- and six-row tiles. */
#define TILE_CLOBBERS "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory"
#define TILE6_STORE(dst) \
 "vmovups %%ymm0,0(%[" #dst "])\n\t" \
 "vmovups %%ymm1,32(%[" #dst "])\n\t" \
 "vmovups %%ymm2,512(%[" #dst "])\n\t" \
 "vmovups %%ymm3,544(%[" #dst "])\n\t" \
 "vmovups %%ymm4,1024(%[" #dst "])\n\t" \
 "vmovups %%ymm5,1056(%[" #dst "])\n\t" \
 "vmovups %%ymm6,1536(%[" #dst "])\n\t" \
 "vmovups %%ymm7,1568(%[" #dst "])\n\t" \
 "vmovups %%ymm8,2048(%[" #dst "])\n\t" \
 "vmovups %%ymm9,2080(%[" #dst "])\n\t" \
 "vmovups %%ymm10,2560(%[" #dst "])\n\t" \
 "vmovups %%ymm11,2592(%[" #dst "])\n\t" \
 "addq $3072,%[" #dst "]\n\t"
#define TILE4_STORE(dst) \
 "vmovups %%ymm0,0(%[" #dst "])\n\t" \
 "vmovups %%ymm1,32(%[" #dst "])\n\t" \
 "vmovups %%ymm2,512(%[" #dst "])\n\t" \
 "vmovups %%ymm3,544(%[" #dst "])\n\t" \
 "vmovups %%ymm4,1024(%[" #dst "])\n\t" \
 "vmovups %%ymm5,1056(%[" #dst "])\n\t" \
 "vmovups %%ymm6,1536(%[" #dst "])\n\t" \
 "vmovups %%ymm7,1568(%[" #dst "])\n\t" \
 "addq $2048,%[" #dst "]\n\t"
#define TILE6_SUB(dst) \
 "vmovups 0(%[" #dst "]),%%ymm12\n\t" \
 "vsubps %%ymm0,%%ymm12,%%ymm12\n\t" \
 "vmovups %%ymm12,0(%[" #dst "])\n\t" \
 "vmovups 32(%[" #dst "]),%%ymm12\n\t" \
 "vsubps %%ymm1,%%ymm12,%%ymm12\n\t" \
 "vmovups %%ymm12,32(%[" #dst "])\n\t" \
 "vmovups 512(%[" #dst "]),%%ymm12\n\t" \
 "vsubps %%ymm2,%%ymm12,%%ymm12\n\t" \
 "vmovups %%ymm12,512(%[" #dst "])\n\t" \
 "vmovups 544(%[" #dst "]),%%ymm12\n\t" \
 "vsubps %%ymm3,%%ymm12,%%ymm12\n\t" \
 "vmovups %%ymm12,544(%[" #dst "])\n\t" \
 "vmovups 1024(%[" #dst "]),%%ymm12\n\t" \
 "vsubps %%ymm4,%%ymm12,%%ymm12\n\t" \
 "vmovups %%ymm12,1024(%[" #dst "])\n\t" \
 "vmovups 1056(%[" #dst "]),%%ymm12\n\t" \
 "vsubps %%ymm5,%%ymm12,%%ymm12\n\t" \
 "vmovups %%ymm12,1056(%[" #dst "])\n\t" \
 "vmovups 1536(%[" #dst "]),%%ymm12\n\t" \
 "vsubps %%ymm6,%%ymm12,%%ymm12\n\t" \
 "vmovups %%ymm12,1536(%[" #dst "])\n\t" \
 "vmovups 1568(%[" #dst "]),%%ymm12\n\t" \
 "vsubps %%ymm7,%%ymm12,%%ymm12\n\t" \
 "vmovups %%ymm12,1568(%[" #dst "])\n\t" \
 "vmovups 2048(%[" #dst "]),%%ymm12\n\t" \
 "vsubps %%ymm8,%%ymm12,%%ymm12\n\t" \
 "vmovups %%ymm12,2048(%[" #dst "])\n\t" \
 "vmovups 2080(%[" #dst "]),%%ymm12\n\t" \
 "vsubps %%ymm9,%%ymm12,%%ymm12\n\t" \
 "vmovups %%ymm12,2080(%[" #dst "])\n\t" \
 "vmovups 2560(%[" #dst "]),%%ymm12\n\t" \
 "vsubps %%ymm10,%%ymm12,%%ymm12\n\t" \
 "vmovups %%ymm12,2560(%[" #dst "])\n\t" \
 "vmovups 2592(%[" #dst "]),%%ymm12\n\t" \
 "vsubps %%ymm11,%%ymm12,%%ymm12\n\t" \
 "vmovups %%ymm12,2592(%[" #dst "])\n\t" \
 "addq $3072,%[" #dst "]\n\t"
#define TILE4_SUB(dst) \
 "vmovups 0(%[" #dst "]),%%ymm8\n\t" \
 "vsubps %%ymm0,%%ymm8,%%ymm8\n\t" \
 "vmovups %%ymm8,0(%[" #dst "])\n\t" \
 "vmovups 32(%[" #dst "]),%%ymm8\n\t" \
 "vsubps %%ymm1,%%ymm8,%%ymm8\n\t" \
 "vmovups %%ymm8,32(%[" #dst "])\n\t" \
 "vmovups 512(%[" #dst "]),%%ymm8\n\t" \
 "vsubps %%ymm2,%%ymm8,%%ymm8\n\t" \
 "vmovups %%ymm8,512(%[" #dst "])\n\t" \
 "vmovups 544(%[" #dst "]),%%ymm8\n\t" \
 "vsubps %%ymm3,%%ymm8,%%ymm8\n\t" \
 "vmovups %%ymm8,544(%[" #dst "])\n\t" \
 "vmovups 1024(%[" #dst "]),%%ymm8\n\t" \
 "vsubps %%ymm4,%%ymm8,%%ymm8\n\t" \
 "vmovups %%ymm8,1024(%[" #dst "])\n\t" \
 "vmovups 1056(%[" #dst "]),%%ymm8\n\t" \
 "vsubps %%ymm5,%%ymm8,%%ymm8\n\t" \
 "vmovups %%ymm8,1056(%[" #dst "])\n\t" \
 "vmovups 1536(%[" #dst "]),%%ymm8\n\t" \
 "vsubps %%ymm6,%%ymm8,%%ymm8\n\t" \
 "vmovups %%ymm8,1536(%[" #dst "])\n\t" \
 "vmovups 1568(%[" #dst "]),%%ymm8\n\t" \
 "vsubps %%ymm7,%%ymm8,%%ymm8\n\t" \
 "vmovups %%ymm8,1568(%[" #dst "])\n\t" \
 "addq $2048,%[" #dst "]\n\t"
#define TILE6_FORK(dst, clone) \
 "vaddps 0(%[" #dst "]),%%ymm0,%%ymm12\n\t" \
 "vmovups %%ymm12,0(%[" #dst "])\n\t" \
 "vmovups %%ymm12,0(%[" #clone "])\n\t" \
 "vaddps 32(%[" #dst "]),%%ymm1,%%ymm12\n\t" \
 "vmovups %%ymm12,32(%[" #dst "])\n\t" \
 "vmovups %%ymm12,32(%[" #clone "])\n\t" \
 "vaddps 512(%[" #dst "]),%%ymm2,%%ymm12\n\t" \
 "vmovups %%ymm12,512(%[" #dst "])\n\t" \
 "vmovups %%ymm12,512(%[" #clone "])\n\t" \
 "vaddps 544(%[" #dst "]),%%ymm3,%%ymm12\n\t" \
 "vmovups %%ymm12,544(%[" #dst "])\n\t" \
 "vmovups %%ymm12,544(%[" #clone "])\n\t" \
 "vaddps 1024(%[" #dst "]),%%ymm4,%%ymm12\n\t" \
 "vmovups %%ymm12,1024(%[" #dst "])\n\t" \
 "vmovups %%ymm12,1024(%[" #clone "])\n\t" \
 "vaddps 1056(%[" #dst "]),%%ymm5,%%ymm12\n\t" \
 "vmovups %%ymm12,1056(%[" #dst "])\n\t" \
 "vmovups %%ymm12,1056(%[" #clone "])\n\t" \
 "vaddps 1536(%[" #dst "]),%%ymm6,%%ymm12\n\t" \
 "vmovups %%ymm12,1536(%[" #dst "])\n\t" \
 "vmovups %%ymm12,1536(%[" #clone "])\n\t" \
 "vaddps 1568(%[" #dst "]),%%ymm7,%%ymm12\n\t" \
 "vmovups %%ymm12,1568(%[" #dst "])\n\t" \
 "vmovups %%ymm12,1568(%[" #clone "])\n\t" \
 "vaddps 2048(%[" #dst "]),%%ymm8,%%ymm12\n\t" \
 "vmovups %%ymm12,2048(%[" #dst "])\n\t" \
 "vmovups %%ymm12,2048(%[" #clone "])\n\t" \
 "vaddps 2080(%[" #dst "]),%%ymm9,%%ymm12\n\t" \
 "vmovups %%ymm12,2080(%[" #dst "])\n\t" \
 "vmovups %%ymm12,2080(%[" #clone "])\n\t" \
 "vaddps 2560(%[" #dst "]),%%ymm10,%%ymm12\n\t" \
 "vmovups %%ymm12,2560(%[" #dst "])\n\t" \
 "vmovups %%ymm12,2560(%[" #clone "])\n\t" \
 "vaddps 2592(%[" #dst "]),%%ymm11,%%ymm12\n\t" \
 "vmovups %%ymm12,2592(%[" #dst "])\n\t" \
 "vmovups %%ymm12,2592(%[" #clone "])\n\t" \
 "addq $3072,%[" #dst "]\n\t" \
 "addq $3072,%[" #clone "]\n\t"
#define TILE4_FORK(dst, clone) \
 "vaddps 0(%[" #dst "]),%%ymm0,%%ymm8\n\t" \
 "vmovups %%ymm8,0(%[" #dst "])\n\t" \
 "vmovups %%ymm8,0(%[" #clone "])\n\t" \
 "vaddps 32(%[" #dst "]),%%ymm1,%%ymm8\n\t" \
 "vmovups %%ymm8,32(%[" #dst "])\n\t" \
 "vmovups %%ymm8,32(%[" #clone "])\n\t" \
 "vaddps 512(%[" #dst "]),%%ymm2,%%ymm8\n\t" \
 "vmovups %%ymm8,512(%[" #dst "])\n\t" \
 "vmovups %%ymm8,512(%[" #clone "])\n\t" \
 "vaddps 544(%[" #dst "]),%%ymm3,%%ymm8\n\t" \
 "vmovups %%ymm8,544(%[" #dst "])\n\t" \
 "vmovups %%ymm8,544(%[" #clone "])\n\t" \
 "vaddps 1024(%[" #dst "]),%%ymm4,%%ymm8\n\t" \
 "vmovups %%ymm8,1024(%[" #dst "])\n\t" \
 "vmovups %%ymm8,1024(%[" #clone "])\n\t" \
 "vaddps 1056(%[" #dst "]),%%ymm5,%%ymm8\n\t" \
 "vmovups %%ymm8,1056(%[" #dst "])\n\t" \
 "vmovups %%ymm8,1056(%[" #clone "])\n\t" \
 "vaddps 1536(%[" #dst "]),%%ymm6,%%ymm8\n\t" \
 "vmovups %%ymm8,1536(%[" #dst "])\n\t" \
 "vmovups %%ymm8,1536(%[" #clone "])\n\t" \
 "vaddps 1568(%[" #dst "]),%%ymm7,%%ymm8\n\t" \
 "vmovups %%ymm8,1568(%[" #dst "])\n\t" \
 "vmovups %%ymm8,1568(%[" #clone "])\n\t" \
 "addq $2048,%[" #dst "]\n\t" \
 "addq $2048,%[" #clone "]\n\t"
#define TILE6_ADD(dst) \
 "vaddps 0(%[" #dst "]),%%ymm0,%%ymm12\n\t" \
 "vmovups %%ymm12,0(%[" #dst "])\n\t" \
 "vaddps 32(%[" #dst "]),%%ymm1,%%ymm12\n\t" \
 "vmovups %%ymm12,32(%[" #dst "])\n\t" \
 "vaddps 512(%[" #dst "]),%%ymm2,%%ymm12\n\t" \
 "vmovups %%ymm12,512(%[" #dst "])\n\t" \
 "vaddps 544(%[" #dst "]),%%ymm3,%%ymm12\n\t" \
 "vmovups %%ymm12,544(%[" #dst "])\n\t" \
 "vaddps 1024(%[" #dst "]),%%ymm4,%%ymm12\n\t" \
 "vmovups %%ymm12,1024(%[" #dst "])\n\t" \
 "vaddps 1056(%[" #dst "]),%%ymm5,%%ymm12\n\t" \
 "vmovups %%ymm12,1056(%[" #dst "])\n\t" \
 "vaddps 1536(%[" #dst "]),%%ymm6,%%ymm12\n\t" \
 "vmovups %%ymm12,1536(%[" #dst "])\n\t" \
 "vaddps 1568(%[" #dst "]),%%ymm7,%%ymm12\n\t" \
 "vmovups %%ymm12,1568(%[" #dst "])\n\t" \
 "vaddps 2048(%[" #dst "]),%%ymm8,%%ymm12\n\t" \
 "vmovups %%ymm12,2048(%[" #dst "])\n\t" \
 "vaddps 2080(%[" #dst "]),%%ymm9,%%ymm12\n\t" \
 "vmovups %%ymm12,2080(%[" #dst "])\n\t" \
 "vaddps 2560(%[" #dst "]),%%ymm10,%%ymm12\n\t" \
 "vmovups %%ymm12,2560(%[" #dst "])\n\t" \
 "vaddps 2592(%[" #dst "]),%%ymm11,%%ymm12\n\t" \
 "vmovups %%ymm12,2592(%[" #dst "])\n\t" \
 "addq $3072,%[" #dst "]\n\t"
#define TILE4_ADD(dst) \
 "vaddps 0(%[" #dst "]),%%ymm0,%%ymm8\n\t" \
 "vmovups %%ymm8,0(%[" #dst "])\n\t" \
 "vaddps 32(%[" #dst "]),%%ymm1,%%ymm8\n\t" \
 "vmovups %%ymm8,32(%[" #dst "])\n\t" \
 "vaddps 512(%[" #dst "]),%%ymm2,%%ymm8\n\t" \
 "vmovups %%ymm8,512(%[" #dst "])\n\t" \
 "vaddps 544(%[" #dst "]),%%ymm3,%%ymm8\n\t" \
 "vmovups %%ymm8,544(%[" #dst "])\n\t" \
 "vaddps 1024(%[" #dst "]),%%ymm4,%%ymm8\n\t" \
 "vmovups %%ymm8,1024(%[" #dst "])\n\t" \
 "vaddps 1056(%[" #dst "]),%%ymm5,%%ymm8\n\t" \
 "vmovups %%ymm8,1056(%[" #dst "])\n\t" \
 "vaddps 1536(%[" #dst "]),%%ymm6,%%ymm8\n\t" \
 "vmovups %%ymm8,1536(%[" #dst "])\n\t" \
 "vaddps 1568(%[" #dst "]),%%ymm7,%%ymm8\n\t" \
 "vmovups %%ymm8,1568(%[" #dst "])\n\t" \
 "addq $2048,%[" #dst "]\n\t"
#define DOT_6_40 \
".p2align 5\n\t" \
"2:\n\t" \
"vxorps %%ymm0, %%ymm0, %%ymm0\n\t" \
"vxorps %%ymm1, %%ymm1, %%ymm1\n\t" \
"vxorps %%ymm2, %%ymm2, %%ymm2\n\t" \
"vxorps %%ymm3, %%ymm3, %%ymm3\n\t" \
"vxorps %%ymm4, %%ymm4, %%ymm4\n\t" \
"vxorps %%ymm5, %%ymm5, %%ymm5\n\t" \
"vxorps %%ymm6, %%ymm6, %%ymm6\n\t" \
"vxorps %%ymm7, %%ymm7, %%ymm7\n\t" \
"vxorps %%ymm8, %%ymm8, %%ymm8\n\t" \
"vxorps %%ymm9, %%ymm9, %%ymm9\n\t" \
"vxorps %%ymm10, %%ymm10, %%ymm10\n\t" \
"vxorps %%ymm11, %%ymm11, %%ymm11\n\t" \
"movq $5,%[g]\n\t" \
".p2align 5\n\t" \
"1:\n\t" \
SIX(0,-128) \
SIX(4,-64) \
SIX(8,0) \
SIX(12,64) \
"addq $256,%[bp]\n\t" \
SIX(16,-128) \
SIX(20,-64) \
SIX(24,0) \
SIX(28,64) \
"addq $256,%[bp]\n\t" \
"addq $192,%[a]\n\t" \
"decq %[g]\n\t" \
"jnz 1b\n\t"
#define DOT_4_40 \
".p2align 5\n\t" \
"2:\n\t" \
"vxorps %%ymm0, %%ymm0, %%ymm0\n\t" \
"vxorps %%ymm1, %%ymm1, %%ymm1\n\t" \
"vxorps %%ymm2, %%ymm2, %%ymm2\n\t" \
"vxorps %%ymm3, %%ymm3, %%ymm3\n\t" \
"vxorps %%ymm4, %%ymm4, %%ymm4\n\t" \
"vxorps %%ymm5, %%ymm5, %%ymm5\n\t" \
"vxorps %%ymm6, %%ymm6, %%ymm6\n\t" \
"vxorps %%ymm7, %%ymm7, %%ymm7\n\t" \
"movq $5, %[gcnt]\n\t" \
".p2align 5\n\t" \
"1:\n\t" \
PLAIN_DEPTH(0, -128) \
PLAIN_DEPTH(4, -64) \
PLAIN_DEPTH(8, 0) \
PLAIN_DEPTH(12, 64) \
"addq $256, %[bp]\n\t" \
PLAIN_DEPTH(16, -128) \
PLAIN_DEPTH(20, -64) \
PLAIN_DEPTH(24, 0) \
PLAIN_DEPTH(28, 64) \
"addq $256, %[bp]\n\t" \
"addq $128, %[a]\n\t" \
"decq %[gcnt]\n\t" \
"jnz 1b\n\t"
#define DOT_6_44 \
".p2align 5\n\t" \
"2:\n\t" \
"vxorps %%ymm0, %%ymm0, %%ymm0\n\t" \
"vxorps %%ymm1, %%ymm1, %%ymm1\n\t" \
"vxorps %%ymm2, %%ymm2, %%ymm2\n\t" \
"vxorps %%ymm3, %%ymm3, %%ymm3\n\t" \
"vxorps %%ymm4, %%ymm4, %%ymm4\n\t" \
"vxorps %%ymm5, %%ymm5, %%ymm5\n\t" \
"vxorps %%ymm6, %%ymm6, %%ymm6\n\t" \
"vxorps %%ymm7, %%ymm7, %%ymm7\n\t" \
"vxorps %%ymm8, %%ymm8, %%ymm8\n\t" \
"vxorps %%ymm9, %%ymm9, %%ymm9\n\t" \
"vxorps %%ymm10, %%ymm10, %%ymm10\n\t" \
"vxorps %%ymm11, %%ymm11, %%ymm11\n\t" \
"movq $5,%[g]\n\t" \
".p2align 5\n\t" \
"1:\n\t" \
SIX(0,-128) \
SIX(4,-64) \
SIX(8,0) \
SIX(12,64) \
"addq $256,%[bp]\n\t" \
SIX(16,-128) \
SIX(20,-64) \
SIX(24,0) \
SIX(28,64) \
"addq $256,%[bp]\n\t" \
"addq $192,%[a]\n\t" \
"decq %[g]\n\t" \
"jnz 1b\n\t" \
SIX(0,-128) \
SIX(4,-64) \
SIX(8,0) \
SIX(12,64) \
"addq $256,%[bp]\n\t"
#define DOT_4_44 \
".p2align 5\n\t" \
"2:\n\t" \
"vxorps %%ymm0, %%ymm0, %%ymm0\n\t" \
"vxorps %%ymm1, %%ymm1, %%ymm1\n\t" \
"vxorps %%ymm2, %%ymm2, %%ymm2\n\t" \
"vxorps %%ymm3, %%ymm3, %%ymm3\n\t" \
"vxorps %%ymm4, %%ymm4, %%ymm4\n\t" \
"vxorps %%ymm5, %%ymm5, %%ymm5\n\t" \
"vxorps %%ymm6, %%ymm6, %%ymm6\n\t" \
"vxorps %%ymm7, %%ymm7, %%ymm7\n\t" \
"movq $5, %[gcnt]\n\t" \
".p2align 5\n\t" \
"1:\n\t" \
PLAIN_DEPTH(0, -128) \
PLAIN_DEPTH(4, -64) \
PLAIN_DEPTH(8, 0) \
PLAIN_DEPTH(12, 64) \
"addq $256, %[bp]\n\t" \
PLAIN_DEPTH(16, -128) \
PLAIN_DEPTH(20, -64) \
PLAIN_DEPTH(24, 0) \
PLAIN_DEPTH(28, 64) \
"addq $256, %[bp]\n\t" \
"addq $128, %[a]\n\t" \
"decq %[gcnt]\n\t" \
"jnz 1b\n\t" \
PLAIN_DEPTH(0, -128) \
PLAIN_DEPTH(4, -64) \
PLAIN_DEPTH(8, 0) \
PLAIN_DEPTH(12, 64) \
"addq $256, %[bp]\n\t"
static __attribute__((noinline)) void leaf6_40_store(const float *a,const float *bp,long icnt,float *c0){long g; __asm__ volatile(
        DOT_6_40
        TILE6_STORE(c0)
        "addq $192,%[a]\n\t"
        "subq $2560,%[bp]\n\t"
        "decq %[icnt]\n\t"
        "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [icnt] "+&r"(icnt), [c0] "+&r"(c0), [g] "=&r"(g)
        : 
        : TILE_CLOBBERS);
}
static __attribute__((noinline)) void leaf4_40_store(const float *a, const float *bp,
    long icnt, float *restrict c0) {
    long gcnt;
    __asm__ __volatile__ (
        DOT_4_40
        TILE4_STORE(c0)
        "addq $128, %[a]\n\t"
        "subq $2560, %[bp]\n\t"
        "decq %[icnt]\n\t"
        "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [icnt] "+&r"(icnt), [c0] "+&r"(c0), [gcnt] "=&r"(gcnt)
        : 
        : TILE_CLOBBERS);
}
static __attribute__((noinline)) void leaf6_44_store(const float *a,const float *bp,long icnt,float *c0){long g; __asm__ volatile(
        DOT_6_44
        TILE6_STORE(c0)
        "addq $192,%[a]\n\t"
        "subq $2816,%[bp]\n\t"
        "decq %[icnt]\n\t"
        "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [icnt] "+&r"(icnt), [c0] "+&r"(c0), [g] "=&r"(g)
        : 
        : TILE_CLOBBERS);
}
static __attribute__((noinline)) void leaf4_44_store(const float *a, const float *bp,
    long icnt, float *restrict c0) {
    long gcnt;
    __asm__ __volatile__ (
        DOT_4_44
        TILE4_STORE(c0)
        "addq $128, %[a]\n\t"
        "subq $2816, %[bp]\n\t"
        "decq %[icnt]\n\t"
        "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [icnt] "+&r"(icnt), [c0] "+&r"(c0), [gcnt] "=&r"(gcnt)
        : 
        : TILE_CLOBBERS);
}
static __attribute__((noinline)) void leaf6_40_sub_store(const float *a,const float *bp,long icnt,float *c0,float *c1){long g; __asm__ volatile(
        DOT_6_40
        TILE6_SUB(c0)
        TILE6_STORE(c1)
        "addq $192,%[a]\n\t"
        "subq $2560,%[bp]\n\t"
        "decq %[icnt]\n\t"
        "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [icnt] "+&r"(icnt), [c0] "+&r"(c0), [c1] "+&r"(c1), [g] "=&r"(g)
        : 
        : TILE_CLOBBERS);
}
static __attribute__((noinline)) void leaf4_40_sub_store(const float *a, const float *bp,
    long icnt, float *restrict c0, float *restrict c1) {
    long gcnt;
    __asm__ __volatile__ (
        DOT_4_40
        TILE4_SUB(c0)
        TILE4_STORE(c1)
        "addq $128, %[a]\n\t"
        "subq $2560, %[bp]\n\t"
        "decq %[icnt]\n\t"
        "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [icnt] "+&r"(icnt), [c0] "+&r"(c0), [c1] "+&r"(c1), [gcnt] "=&r"(gcnt)
        : 
        : TILE_CLOBBERS);
}
static __attribute__((noinline)) void leaf6_44_sub_fork_clone(const float *a,const float *bp,long icnt,float *c0,float *c1,float *c2){long g; __asm__ volatile(
        DOT_6_44
        TILE6_SUB(c0)
        TILE6_FORK(c1, c2)
        "addq $192,%[a]\n\t"
        "subq $2816,%[bp]\n\t"
        "decq %[icnt]\n\t"
        "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [icnt] "+&r"(icnt), [c0] "+&r"(c0), [c1] "+&r"(c1), [c2] "+&r"(c2), [g] "=&r"(g)
        : 
        : TILE_CLOBBERS);
}
static __attribute__((noinline)) void leaf4_44_sub_fork_clone(const float *a, const float *bp,
    long icnt, float *restrict c0, float *restrict c1, float *restrict c2) {
    long gcnt;
    __asm__ __volatile__ (
        DOT_4_44
        TILE4_SUB(c0)
        TILE4_FORK(c1, c2)
        "addq $128, %[a]\n\t"
        "subq $2816, %[bp]\n\t"
        "decq %[icnt]\n\t"
        "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [icnt] "+&r"(icnt), [c0] "+&r"(c0), [c1] "+&r"(c1), [c2] "+&r"(c2), [gcnt] "=&r"(gcnt)
        : 
        : TILE_CLOBBERS);
}
static __attribute__((noinline)) void leaf6_44_fork_clone_sub(const float *a,const float *bp,long icnt,float *c0,float *c1,float *c2){long g; __asm__ volatile(
        DOT_6_44
        TILE6_FORK(c0, c1)
        TILE6_SUB(c2)
        "addq $192,%[a]\n\t"
        "subq $2816,%[bp]\n\t"
        "decq %[icnt]\n\t"
        "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [icnt] "+&r"(icnt), [c0] "+&r"(c0), [c1] "+&r"(c1), [c2] "+&r"(c2), [g] "=&r"(g)
        : 
        : TILE_CLOBBERS);
}
static __attribute__((noinline)) void leaf4_44_fork_clone_sub(const float *a, const float *bp,
    long icnt, float *restrict c0, float *restrict c1, float *restrict c2) {
    long gcnt;
    __asm__ __volatile__ (
        DOT_4_44
        TILE4_FORK(c0, c1)
        TILE4_SUB(c2)
        "addq $128, %[a]\n\t"
        "subq $2816, %[bp]\n\t"
        "decq %[icnt]\n\t"
        "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [icnt] "+&r"(icnt), [c0] "+&r"(c0), [c1] "+&r"(c1), [c2] "+&r"(c2), [gcnt] "=&r"(gcnt)
        : 
        : TILE_CLOBBERS);
}
static __attribute__((noinline)) void leaf4_44_sub(const float *a, const float *bp,
    long icnt, float *restrict c0) {
    long gcnt;
    __asm__ __volatile__ (
        DOT_4_44
        TILE4_SUB(c0)
        "addq $128, %[a]\n\t"
        "subq $2816, %[bp]\n\t"
        "decq %[icnt]\n\t"
        "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [icnt] "+&r"(icnt), [c0] "+&r"(c0), [gcnt] "=&r"(gcnt)
        : 
        : TILE_CLOBBERS);
}
static __attribute__((noinline)) void leaf6_40_add(const float *a,const float *bp,long icnt,float *c0){long g; __asm__ volatile(
        DOT_6_40
        TILE6_ADD(c0)
        "addq $192,%[a]\n\t"
        "subq $2560,%[bp]\n\t"
        "decq %[icnt]\n\t"
        "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [icnt] "+&r"(icnt), [c0] "+&r"(c0), [g] "=&r"(g)
        : 
        : TILE_CLOBBERS);
}
static __attribute__((noinline)) void leaf4_40_add(const float *a, const float *bp,
    long icnt, float *restrict c0) {
    long gcnt;
    __asm__ __volatile__ (
        DOT_4_40
        TILE4_ADD(c0)
        "addq $128, %[a]\n\t"
        "subq $2560, %[bp]\n\t"
        "decq %[icnt]\n\t"
        "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [icnt] "+&r"(icnt), [c0] "+&r"(c0), [gcnt] "=&r"(gcnt)
        : 
        : TILE_CLOBBERS);
}
static __attribute__((noinline)) void leaf6_40_add_add(const float *a,const float *bp,long icnt,float *c0,float *c1){long g; __asm__ volatile(
        DOT_6_40
        TILE6_ADD(c0)
        TILE6_ADD(c1)
        "addq $192,%[a]\n\t"
        "subq $2560,%[bp]\n\t"
        "decq %[icnt]\n\t"
        "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [icnt] "+&r"(icnt), [c0] "+&r"(c0), [c1] "+&r"(c1), [g] "=&r"(g)
        : 
        : TILE_CLOBBERS);
}
static __attribute__((noinline)) void leaf4_40_add_add(const float *a, const float *bp,
    long icnt, float *restrict c0, float *restrict c1) {
    long gcnt;
    __asm__ __volatile__ (
        DOT_4_40
        TILE4_ADD(c0)
        TILE4_ADD(c1)
        "addq $128, %[a]\n\t"
        "subq $2560, %[bp]\n\t"
        "decq %[icnt]\n\t"
        "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [icnt] "+&r"(icnt), [c0] "+&r"(c0), [c1] "+&r"(c1), [gcnt] "=&r"(gcnt)
        : 
        : TILE_CLOBBERS);
}
static __attribute__((noinline)) void leaf6_44_add_sub(const float *a,const float *bp,long icnt,float *c0,float *c1){long g; __asm__ volatile(
        DOT_6_44
        TILE6_ADD(c0)
        TILE6_SUB(c1)
        "addq $192,%[a]\n\t"
        "subq $2816,%[bp]\n\t"
        "decq %[icnt]\n\t"
        "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [icnt] "+&r"(icnt), [c0] "+&r"(c0), [c1] "+&r"(c1), [g] "=&r"(g)
        : 
        : TILE_CLOBBERS);
}
static __attribute__((noinline)) void leaf4_44_add_sub(const float *a, const float *bp,
    long icnt, float *restrict c0, float *restrict c1) {
    long gcnt;
    __asm__ __volatile__ (
        DOT_4_44
        TILE4_ADD(c0)
        TILE4_SUB(c1)
        "addq $128, %[a]\n\t"
        "subq $2816, %[bp]\n\t"
        "decq %[icnt]\n\t"
        "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [icnt] "+&r"(icnt), [c0] "+&r"(c0), [c1] "+&r"(c1), [gcnt] "=&r"(gcnt)
        : 
        : TILE_CLOBBERS);
}
static __attribute__((noinline)) void leaf6_44_add(const float *a,const float *bp,long icnt,float *c0){long g; __asm__ volatile(
        DOT_6_44
        TILE6_ADD(c0)
        "addq $192,%[a]\n\t"
        "subq $2816,%[bp]\n\t"
        "decq %[icnt]\n\t"
        "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [icnt] "+&r"(icnt), [c0] "+&r"(c0), [g] "=&r"(g)
        : 
        : TILE_CLOBBERS);
}
static __attribute__((noinline)) void leaf4_44_add(const float *a, const float *bp,
    long icnt, float *restrict c0) {
    long gcnt;
    __asm__ __volatile__ (
        DOT_4_44
        TILE4_ADD(c0)
        "addq $128, %[a]\n\t"
        "subq $2816, %[bp]\n\t"
        "decq %[icnt]\n\t"
        "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [icnt] "+&r"(icnt), [c0] "+&r"(c0), [gcnt] "=&r"(gcnt)
        : 
        : TILE_CLOBBERS);
}
static __attribute__((noinline)) void leaf6_44_add_add(const float *a,const float *bp,long icnt,float *c0,float *c1){long g; __asm__ volatile(
        DOT_6_44
        TILE6_ADD(c0)
        TILE6_ADD(c1)
        "addq $192,%[a]\n\t"
        "subq $2816,%[bp]\n\t"
        "decq %[icnt]\n\t"
        "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [icnt] "+&r"(icnt), [c0] "+&r"(c0), [c1] "+&r"(c1), [g] "=&r"(g)
        : 
        : TILE_CLOBBERS);
}
static __attribute__((noinline)) void leaf4_44_add_add(const float *a, const float *bp,
    long icnt, float *restrict c0, float *restrict c1) {
    long gcnt;
    __asm__ __volatile__ (
        DOT_4_44
        TILE4_ADD(c0)
        TILE4_ADD(c1)
        "addq $128, %[a]\n\t"
        "subq $2816, %[bp]\n\t"
        "decq %[icnt]\n\t"
        "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [icnt] "+&r"(icnt), [c0] "+&r"(c0), [c1] "+&r"(c1), [gcnt] "=&r"(gcnt)
        : 
        : TILE_CLOBBERS);
}
static __attribute__((noinline)) void leaf6_44_sub_add(const float *a,const float *bp,long icnt,float *c0,float *c1){long g; __asm__ volatile(
        DOT_6_44
        TILE6_SUB(c0)
        TILE6_ADD(c1)
        "addq $192,%[a]\n\t"
        "subq $2816,%[bp]\n\t"
        "decq %[icnt]\n\t"
        "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [icnt] "+&r"(icnt), [c0] "+&r"(c0), [c1] "+&r"(c1), [g] "=&r"(g)
        : 
        : TILE_CLOBBERS);
}
static __attribute__((noinline)) void leaf4_44_sub_add(const float *a, const float *bp,
    long icnt, float *restrict c0, float *restrict c1) {
    long gcnt;
    __asm__ __volatile__ (
        DOT_4_44
        TILE4_SUB(c0)
        TILE4_ADD(c1)
        "addq $128, %[a]\n\t"
        "subq $2816, %[bp]\n\t"
        "decq %[icnt]\n\t"
        "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [icnt] "+&r"(icnt), [c0] "+&r"(c0), [c1] "+&r"(c1), [gcnt] "=&r"(gcnt)
        : 
        : TILE_CLOBBERS);
}
/* Each packing expression reads source row r and writes one eight-float vector. */
#define PACK4(base, depth, vector) \
    _Pragma("GCC unroll 4") \
    for (int r = 0; r < 4; ++r) \
        _mm256_store_ps((base) + (depth) * 4 + r * 8, (vector))
#define PACK6(base, depth, vector) \
    _Pragma("GCC unroll 6") \
    for (int r = 0; r < 6; ++r) \
        _mm256_store_ps((base) + (depth) * 6 + r * 8, (vector))
static __attribute__((noinline)) void left0(const float *restrict a,long ld,float *restrict d){

    for(int i=0;i<36;i+=6){
        const float *s0=a+(i+0)*ld+0;
        const float *s1=a+(i+84)*ld+0;
        const float *s2=a+(i+0)*ld+40;
        for(int k=0;k<40;k+=8){
            PACK6(d+i*48, k, _mm256_sub_ps(_mm256_add_ps(_mm256_loadu_ps(s0+r*ld+k), _mm256_loadu_ps(s1+r*ld+k)), _mm256_loadu_ps(s2+r*ld+k)));
        }
    }
    for(int i=36;i<40;i+=4){
        const float *s0=a+(i+0)*ld+0;
        const float *s1=a+(i+84)*ld+0;
        const float *s2=a+(i+0)*ld+40;
        for(int k=0;k<40;k+=8){
            PACK4(d+i*48, k, _mm256_sub_ps(_mm256_add_ps(_mm256_loadu_ps(s0+r*ld+k), _mm256_loadu_ps(s1+r*ld+k)), _mm256_loadu_ps(s2+r*ld+k)));
        }
    }
}
static __attribute__((noinline)) void right0(const float *restrict b,long ld,long j,float *dst){
    const float *v0=b+0*ld+64+j;
    for(int k=0;k<40;++k){
        #pragma GCC unroll 2
        for(int x=0;x<16;x+=8){
            _mm256_store_ps(dst+k*16+x,_mm256_loadu_ps(v0+k*ld+x));
        }
    }
}
static __attribute__((noinline)) void left2(const float *restrict a,long ld,float *restrict d){
    const __m256i first_four=_mm256_setr_epi32(-1,-1,-1,-1,0,0,0,0);
    for(int i=0;i<36;i+=6){
        const float *s0=a+(i+40)*ld+40;
        const float *s1=a+(i+84)*ld+40;
        const float *s2=a+(i+40)*ld+0;
        for(int k=0;k<40;k+=8){
            PACK6(d+i*48, k, _mm256_sub_ps(_mm256_add_ps(_mm256_loadu_ps(s0+r*ld+k), _mm256_loadu_ps(s1+r*ld+k)), _mm256_loadu_ps(s2+r*ld+k)));
        }
        {
            PACK6(d+i*48, 40, _mm256_add_ps(_mm256_maskload_ps(s0+r*ld+40,first_four), _mm256_maskload_ps(s1+r*ld+40,first_four)));
        }
    }
    for(int i=36;i<44;i+=4){
        const float *s0=a+(i+40)*ld+40;
        const float *s1=a+(i+84)*ld+40;
        const float *s2=a+(i+40)*ld+0;
        for(int k=0;k<40;k+=8){
            PACK4(d+i*48, k, _mm256_sub_ps(_mm256_add_ps(_mm256_loadu_ps(s0+r*ld+k), _mm256_loadu_ps(s1+r*ld+k)), _mm256_loadu_ps(s2+r*ld+k)));
        }
        {
            PACK4(d+i*48, 40, _mm256_add_ps(_mm256_maskload_ps(s0+r*ld+40,first_four), _mm256_maskload_ps(s1+r*ld+40,first_four)));
        }
    }
}
static __attribute__((noinline)) void right2(const float *restrict b,long ld,long j,float *dst){
    const float *v0=b+40*ld+0+j;
    for(int k=0;k<44;++k){
        #pragma GCC unroll 2
        for(int x=0;x<16;x+=8){
            _mm256_store_ps(dst+k*16+x,_mm256_loadu_ps(v0+k*ld+x));
        }
    }
}
static __attribute__((noinline)) void left5(const float *restrict a,long ld,float *restrict d){

    for(int i=0;i<36;i+=6){
        const float *s0=a+(i+84)*ld+0;
        for(int k=0;k<40;k+=8){
            PACK6(d+i*48, k, _mm256_loadu_ps(s0+r*ld+k));
        }
    }
    for(int i=36;i<40;i+=4){
        const float *s0=a+(i+84)*ld+0;
        for(int k=0;k<40;k+=8){
            PACK4(d+i*48, k, _mm256_loadu_ps(s0+r*ld+k));
        }
    }
    for(int i=40;i<44;i+=4){
        const float *s0=a+(i+84)*ld+0;
        for(int k=0;k<40;k+=8){
            PACK4(d+i*48, k, _mm256_loadu_ps(s0+r*ld+k));
        }
    }
}
static __attribute__((noinline)) void right5(const float *restrict b,long ld,long j,float *dst){
    const float *v0=b+0*ld+0+j;
    const float *v1=b+84*ld+0+j;
    for(int k=0;k<40;++k){
        #pragma GCC unroll 2
        for(int x=0;x<16;x+=8){
            _mm256_store_ps(dst+k*16+x,_mm256_sub_ps(_mm256_loadu_ps(v0+k*ld+x), _mm256_loadu_ps(v1+k*ld+x)));
        }
    }
    for(int k=40;k<44;++k){
        #pragma GCC unroll 2
        for(int x=0;x<16;x+=8){
            _mm256_store_ps(dst+k*16+x,_mm256_sub_ps(_mm256_setzero_ps(), _mm256_loadu_ps(v1+k*ld+x)));
        }
    }
}
static __attribute__((noinline)) void left10(const float *restrict a,long ld,float *restrict d){
    const __m256i first_four=_mm256_setr_epi32(-1,-1,-1,-1,0,0,0,0);
    for(int i=0;i<36;i+=6){
        const float *s0=a+(i+84)*ld+40;
        for(int k=0;k<40;k+=8){
            PACK6(d+i*48, k, _mm256_loadu_ps(s0+r*ld+k));
        }
        {
            PACK6(d+i*48, 40, _mm256_maskload_ps(s0+r*ld+40,first_four));
        }
    }
    for(int i=36;i<44;i+=4){
        const float *s0=a+(i+84)*ld+40;
        for(int k=0;k<40;k+=8){
            PACK4(d+i*48, k, _mm256_loadu_ps(s0+r*ld+k));
        }
        {
            PACK4(d+i*48, 40, _mm256_maskload_ps(s0+r*ld+40,first_four));
        }
    }
}
static __attribute__((noinline)) void right10(const float *restrict b,long ld,long j,float *dst){
    const float *v0=b+40*ld+64+j;
    const float *v1=b+84*ld+64+j;
    for(int k=0;k<44;++k){
        #pragma GCC unroll 2
        for(int x=0;x<16;x+=8){
            _mm256_store_ps(dst+k*16+x,_mm256_sub_ps(_mm256_loadu_ps(v0+k*ld+x), _mm256_loadu_ps(v1+k*ld+x)));
        }
    }
}
static __attribute__((noinline)) void left7(const float *restrict a,long ld,float *restrict d){
    const __m256i first_four=_mm256_setr_epi32(-1,-1,-1,-1,0,0,0,0);
    for(int i=0;i<36;i+=6){
        const float *s0=a+(i+0)*ld+84;
        const float *s1=a+(i+84)*ld+0;
        for(int k=0;k<40;k+=8){
            PACK6(d+i*48, k, _mm256_sub_ps(_mm256_loadu_ps(s0+r*ld+k), _mm256_loadu_ps(s1+r*ld+k)));
        }
        {
            PACK6(d+i*48, 40, _mm256_maskload_ps(s0+r*ld+40,first_four));
        }
    }
    for(int i=36;i<40;i+=4){
        const float *s0=a+(i+0)*ld+84;
        const float *s1=a+(i+84)*ld+0;
        for(int k=0;k<40;k+=8){
            PACK4(d+i*48, k, _mm256_sub_ps(_mm256_loadu_ps(s0+r*ld+k), _mm256_loadu_ps(s1+r*ld+k)));
        }
        {
            PACK4(d+i*48, 40, _mm256_maskload_ps(s0+r*ld+40,first_four));
        }
    }
    for(int i=40;i<44;i+=4){
        const float *s0=a+(i+84)*ld+0;
        for(int k=0;k<40;k+=8){
            PACK4(d+i*48, k, _mm256_sub_ps(_mm256_setzero_ps(), _mm256_loadu_ps(s0+r*ld+k)));
        }
        {
            PACK4(d+i*48, 40, _mm256_setzero_ps());
        }
    }
}
static __attribute__((noinline)) void right7(const float *restrict b,long ld,long j,float *dst,const float *prior){
    const float *v0=b+0*ld+64+j;
    for(int k=0;k<40;++k){
        #pragma GCC unroll 2
        for(int x=0;x<16;x+=8){
            _mm256_store_ps(dst+k*16+x,_mm256_sub_ps(_mm256_loadu_ps(v0+k*ld+x), _mm256_load_ps(prior+k*16+x)));
        }
    }
    for(int k=40;k<44;++k){
        #pragma GCC unroll 2
        for(int x=0;x<16;x+=8){
            _mm256_store_ps(dst+k*16+x,_mm256_sub_ps(_mm256_setzero_ps(), _mm256_load_ps(prior+k*16+x)));
        }
    }
}
static __attribute__((noinline)) void left13(const float *restrict a,long ld,float *restrict d){
    const __m256i first_four=_mm256_setr_epi32(-1,-1,-1,-1,0,0,0,0);
    for(int i=0;i<36;i+=6){
        const float *s0=a+(i+40)*ld+84;
        const float *s1=a+(i+84)*ld+40;
        for(int k=0;k<40;k+=8){
            PACK6(d+i*48, k, _mm256_sub_ps(_mm256_loadu_ps(s0+r*ld+k), _mm256_loadu_ps(s1+r*ld+k)));
        }
        {
            PACK6(d+i*48, 40, _mm256_sub_ps(_mm256_maskload_ps(s0+r*ld+40,first_four), _mm256_maskload_ps(s1+r*ld+40,first_four)));
        }
    }
    for(int i=36;i<44;i+=4){
        const float *s0=a+(i+40)*ld+84;
        const float *s1=a+(i+84)*ld+40;
        for(int k=0;k<40;k+=8){
            PACK4(d+i*48, k, _mm256_sub_ps(_mm256_loadu_ps(s0+r*ld+k), _mm256_loadu_ps(s1+r*ld+k)));
        }
        {
            PACK4(d+i*48, 40, _mm256_sub_ps(_mm256_maskload_ps(s0+r*ld+40,first_four), _mm256_maskload_ps(s1+r*ld+40,first_four)));
        }
    }
}
static __attribute__((noinline)) void right13(const float *restrict b,long ld,long j,float *dst,const float *prior){
    const float *v0=b+40*ld+0+j;
    for(int k=0;k<44;++k){
        #pragma GCC unroll 2
        for(int x=0;x<16;x+=8){
            _mm256_store_ps(dst+k*16+x,_mm256_sub_ps(_mm256_loadu_ps(v0+k*ld+x), _mm256_load_ps(prior+k*16+x)));
        }
    }
}
static __attribute__((noinline)) void left1(const float *restrict a,long ld,float *restrict d){

    for(int i=0;i<36;i+=6){
        const float *s0=a+(i+0)*ld+0;
        const float *s1=a+(i+0)*ld+84;
        const float *s2=a+(i+40)*ld+0;
        for(int k=0;k<40;k+=8){
            PACK6(d+i*48, k, _mm256_sub_ps(_mm256_add_ps(_mm256_loadu_ps(s0+r*ld+k), _mm256_loadu_ps(s1+r*ld+k)), _mm256_loadu_ps(s2+r*ld+k)));
        }
    }
    for(int i=36;i<40;i+=4){
        const float *s0=a+(i+0)*ld+0;
        const float *s1=a+(i+0)*ld+84;
        const float *s2=a+(i+40)*ld+0;
        for(int k=0;k<40;k+=8){
            PACK4(d+i*48, k, _mm256_sub_ps(_mm256_add_ps(_mm256_loadu_ps(s0+r*ld+k), _mm256_loadu_ps(s1+r*ld+k)), _mm256_loadu_ps(s2+r*ld+k)));
        }
    }
}
static __attribute__((noinline)) void right1(const float *restrict b,long ld,long j,float *dst){
    const float *v0=b+0*ld+0+j;
    const float *v1=b+0*ld+64+j;
    for(int k=0;k<40;++k){
        #pragma GCC unroll 2
        for(int x=0;x<16;x+=8){
            _mm256_store_ps(dst+k*16+x,_mm256_sub_ps(_mm256_loadu_ps(v0+k*ld+x), _mm256_loadu_ps(v1+k*ld+x)));
        }
    }
}
static __attribute__((noinline)) void left3(const float *restrict a,long ld,float *restrict d){

    for(int i=0;i<36;i+=6){
        const float *s0=a+(i+40)*ld+0;
        for(int k=0;k<40;k+=8){
            PACK6(d+i*48, k, _mm256_loadu_ps(s0+r*ld+k));
        }
    }
    for(int i=36;i<40;i+=4){
        const float *s0=a+(i+40)*ld+0;
        for(int k=0;k<40;k+=8){
            PACK4(d+i*48, k, _mm256_loadu_ps(s0+r*ld+k));
        }
    }
    for(int i=40;i<44;i+=4){
        const float *s0=a+(i+40)*ld+0;
        for(int k=0;k<40;k+=8){
            PACK4(d+i*48, k, _mm256_loadu_ps(s0+r*ld+k));
        }
    }
}
static __attribute__((noinline)) void right3(const float *restrict b,long ld,long j,float *dst){
    const float *v0=b+0*ld+0+j;
    const float *v1=b+40*ld+0+j;
    for(int k=0;k<40;++k){
        #pragma GCC unroll 2
        for(int x=0;x<16;x+=8){
            _mm256_store_ps(dst+k*16+x,_mm256_add_ps(_mm256_loadu_ps(v0+k*ld+x), _mm256_loadu_ps(v1+k*ld+x)));
        }
    }
}
static __attribute__((noinline)) void left4(const float *restrict a,long ld,float *restrict d){
    const __m256i first_four=_mm256_setr_epi32(-1,-1,-1,-1,0,0,0,0);
    for(int i=0;i<36;i+=6){
        const float *s0=a+(i+0)*ld+40;
        const float *s1=a+(i+40)*ld+0;
        for(int k=0;k<40;k+=8){
            PACK6(d+i*48, k, _mm256_sub_ps(_mm256_loadu_ps(s0+r*ld+k), _mm256_loadu_ps(s1+r*ld+k)));
        }
        {
            PACK6(d+i*48, 40, _mm256_maskload_ps(s0+r*ld+40,first_four));
        }
    }
    for(int i=36;i<40;i+=4){
        const float *s0=a+(i+0)*ld+40;
        const float *s1=a+(i+40)*ld+0;
        for(int k=0;k<40;k+=8){
            PACK4(d+i*48, k, _mm256_sub_ps(_mm256_loadu_ps(s0+r*ld+k), _mm256_loadu_ps(s1+r*ld+k)));
        }
        {
            PACK4(d+i*48, 40, _mm256_maskload_ps(s0+r*ld+40,first_four));
        }
    }
    for(int i=40;i<44;i+=4){
        const float *s0=a+(i+40)*ld+0;
        for(int k=0;k<40;k+=8){
            PACK4(d+i*48, k, _mm256_sub_ps(_mm256_setzero_ps(), _mm256_loadu_ps(s0+r*ld+k)));
        }
        {
            PACK4(d+i*48, 40, _mm256_setzero_ps());
        }
    }
}
static __attribute__((noinline)) void right4(const float *restrict b,long ld,long j,float *dst){
    const float *v0=b+0*ld+64+j;
    const float *v1=b+40*ld+0+j;
    for(int k=0;k<40;++k){
        #pragma GCC unroll 2
        for(int x=0;x<16;x+=8){
            _mm256_store_ps(dst+k*16+x,_mm256_add_ps(_mm256_loadu_ps(v0+k*ld+x), _mm256_loadu_ps(v1+k*ld+x)));
        }
    }
    for(int k=40;k<44;++k){
        #pragma GCC unroll 2
        for(int x=0;x<16;x+=8){
            _mm256_store_ps(dst+k*16+x,_mm256_loadu_ps(v1+k*ld+x));
        }
    }
}
static __attribute__((noinline)) void left6(const float *restrict a,long ld,float *restrict d){
    const __m256i first_four=_mm256_setr_epi32(-1,-1,-1,-1,0,0,0,0);
    for(int i=0;i<36;i+=6){
        const float *s0=a+(i+40)*ld+84;
        const float *s1=a+(i+84)*ld+0;
        const float *s2=a+(i+84)*ld+84;
        for(int k=0;k<40;k+=8){
            PACK6(d+i*48, k, _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(s0+r*ld+k), _mm256_loadu_ps(s1+r*ld+k)), _mm256_loadu_ps(s2+r*ld+k)));
        }
        {
            PACK6(d+i*48, 40, _mm256_add_ps(_mm256_maskload_ps(s0+r*ld+40,first_four), _mm256_maskload_ps(s2+r*ld+40,first_four)));
        }
    }
    for(int i=36;i<44;i+=4){
        const float *s0=a+(i+40)*ld+84;
        const float *s1=a+(i+84)*ld+0;
        const float *s2=a+(i+84)*ld+84;
        for(int k=0;k<40;k+=8){
            PACK4(d+i*48, k, _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(s0+r*ld+k), _mm256_loadu_ps(s1+r*ld+k)), _mm256_loadu_ps(s2+r*ld+k)));
        }
        {
            PACK4(d+i*48, 40, _mm256_add_ps(_mm256_maskload_ps(s0+r*ld+40,first_four), _mm256_maskload_ps(s2+r*ld+40,first_four)));
        }
    }
}
static __attribute__((noinline)) void right6(const float *restrict b,long ld,long j,float *dst){
    const float *v0=b+84*ld+0+j;
    for(int k=0;k<44;++k){
        #pragma GCC unroll 2
        for(int x=0;x<16;x+=8){
            _mm256_store_ps(dst+k*16+x,_mm256_loadu_ps(v0+k*ld+x));
        }
    }
}
static __attribute__((noinline)) void left8(const float *restrict a,long ld,float *restrict d){
    const __m256i first_four=_mm256_setr_epi32(-1,-1,-1,-1,0,0,0,0);
    for(int i=0;i<36;i+=6){
        const float *s0=a+(i+40)*ld+40;
        const float *s1=a+(i+40)*ld+84;
        const float *s2=a+(i+0)*ld+40;
        for(int k=0;k<40;k+=8){
            PACK6(d+i*48, k, _mm256_sub_ps(_mm256_add_ps(_mm256_loadu_ps(s0+r*ld+k), _mm256_loadu_ps(s1+r*ld+k)), _mm256_loadu_ps(s2+r*ld+k)));
        }
        {
            PACK6(d+i*48, 40, _mm256_sub_ps(_mm256_add_ps(_mm256_maskload_ps(s0+r*ld+40,first_four), _mm256_maskload_ps(s1+r*ld+40,first_four)), _mm256_maskload_ps(s2+r*ld+40,first_four)));
        }
    }
    for(int i=36;i<40;i+=4){
        const float *s0=a+(i+40)*ld+40;
        const float *s1=a+(i+40)*ld+84;
        const float *s2=a+(i+0)*ld+40;
        for(int k=0;k<40;k+=8){
            PACK4(d+i*48, k, _mm256_sub_ps(_mm256_add_ps(_mm256_loadu_ps(s0+r*ld+k), _mm256_loadu_ps(s1+r*ld+k)), _mm256_loadu_ps(s2+r*ld+k)));
        }
        {
            PACK4(d+i*48, 40, _mm256_sub_ps(_mm256_add_ps(_mm256_maskload_ps(s0+r*ld+40,first_four), _mm256_maskload_ps(s1+r*ld+40,first_four)), _mm256_maskload_ps(s2+r*ld+40,first_four)));
        }
    }
    for(int i=40;i<44;i+=4){
        const float *s0=a+(i+40)*ld+40;
        const float *s1=a+(i+40)*ld+84;
        for(int k=0;k<40;k+=8){
            PACK4(d+i*48, k, _mm256_add_ps(_mm256_loadu_ps(s0+r*ld+k), _mm256_loadu_ps(s1+r*ld+k)));
        }
        {
            PACK4(d+i*48, 40, _mm256_add_ps(_mm256_maskload_ps(s0+r*ld+40,first_four), _mm256_maskload_ps(s1+r*ld+40,first_four)));
        }
    }
}
static __attribute__((noinline)) void right8(const float *restrict b,long ld,long j,float *dst){
    const float *v0=b+40*ld+64+j;
    const float *v1=b+40*ld+0+j;
    for(int k=0;k<44;++k){
        #pragma GCC unroll 2
        for(int x=0;x<16;x+=8){
            _mm256_store_ps(dst+k*16+x,_mm256_sub_ps(_mm256_loadu_ps(v0+k*ld+x), _mm256_loadu_ps(v1+k*ld+x)));
        }
    }
}
static __attribute__((noinline)) void left9(const float *restrict a,long ld,float *restrict d){
    const __m256i first_four=_mm256_setr_epi32(-1,-1,-1,-1,0,0,0,0);
    for(int i=0;i<36;i+=6){
        const float *s0=a+(i+0)*ld+40;
        for(int k=0;k<40;k+=8){
            PACK6(d+i*48, k, _mm256_loadu_ps(s0+r*ld+k));
        }
        {
            PACK6(d+i*48, 40, _mm256_maskload_ps(s0+r*ld+40,first_four));
        }
    }
    for(int i=36;i<40;i+=4){
        const float *s0=a+(i+0)*ld+40;
        for(int k=0;k<40;k+=8){
            PACK4(d+i*48, k, _mm256_loadu_ps(s0+r*ld+k));
        }
        {
            PACK4(d+i*48, 40, _mm256_maskload_ps(s0+r*ld+40,first_four));
        }
    }
}
static __attribute__((noinline)) void right9(const float *restrict b,long ld,long j,float *dst){
    const float *v0=b+0*ld+64+j;
    const float *v1=b+40*ld+64+j;
    for(int k=0;k<40;++k){
        #pragma GCC unroll 2
        for(int x=0;x<16;x+=8){
            _mm256_store_ps(dst+k*16+x,_mm256_add_ps(_mm256_loadu_ps(v0+k*ld+x), _mm256_loadu_ps(v1+k*ld+x)));
        }
    }
    for(int k=40;k<44;++k){
        #pragma GCC unroll 2
        for(int x=0;x<16;x+=8){
            _mm256_store_ps(dst+k*16+x,_mm256_loadu_ps(v1+k*ld+x));
        }
    }
}
static __attribute__((noinline)) void left11(const float *restrict a,long ld,float *restrict d){
    const __m256i first_four=_mm256_setr_epi32(-1,-1,-1,-1,0,0,0,0);
    for(int i=0;i<36;i+=6){
        const float *s0=a+(i+0)*ld+84;
        const float *s1=a+(i+84)*ld+40;
        const float *s2=a+(i+84)*ld+84;
        for(int k=0;k<40;k+=8){
            PACK6(d+i*48, k, _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(s0+r*ld+k), _mm256_loadu_ps(s1+r*ld+k)), _mm256_loadu_ps(s2+r*ld+k)));
        }
        {
            PACK6(d+i*48, 40, _mm256_add_ps(_mm256_add_ps(_mm256_maskload_ps(s0+r*ld+40,first_four), _mm256_maskload_ps(s1+r*ld+40,first_four)), _mm256_maskload_ps(s2+r*ld+40,first_four)));
        }
    }
    for(int i=36;i<40;i+=4){
        const float *s0=a+(i+0)*ld+84;
        const float *s1=a+(i+84)*ld+40;
        const float *s2=a+(i+84)*ld+84;
        for(int k=0;k<40;k+=8){
            PACK4(d+i*48, k, _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(s0+r*ld+k), _mm256_loadu_ps(s1+r*ld+k)), _mm256_loadu_ps(s2+r*ld+k)));
        }
        {
            PACK4(d+i*48, 40, _mm256_add_ps(_mm256_add_ps(_mm256_maskload_ps(s0+r*ld+40,first_four), _mm256_maskload_ps(s1+r*ld+40,first_four)), _mm256_maskload_ps(s2+r*ld+40,first_four)));
        }
    }
    for(int i=40;i<44;i+=4){
        const float *s0=a+(i+84)*ld+40;
        const float *s1=a+(i+84)*ld+84;
        for(int k=0;k<40;k+=8){
            PACK4(d+i*48, k, _mm256_add_ps(_mm256_loadu_ps(s0+r*ld+k), _mm256_loadu_ps(s1+r*ld+k)));
        }
        {
            PACK4(d+i*48, 40, _mm256_add_ps(_mm256_maskload_ps(s0+r*ld+40,first_four), _mm256_maskload_ps(s1+r*ld+40,first_four)));
        }
    }
}
static __attribute__((noinline)) void right11(const float *restrict b,long ld,long j,float *dst){
    const float *v0=b+84*ld+64+j;
    for(int k=0;k<44;++k){
        #pragma GCC unroll 2
        for(int x=0;x<16;x+=8){
            _mm256_store_ps(dst+k*16+x,_mm256_loadu_ps(v0+k*ld+x));
        }
    }
}
static __attribute__((noinline)) void left12(const float *restrict a,long ld,float *restrict d){
    const __m256i first_four=_mm256_setr_epi32(-1,-1,-1,-1,0,0,0,0);
    for(int i=0;i<36;i+=6){
        const float *s0=a+(i+40)*ld+84;
        for(int k=0;k<40;k+=8){
            PACK6(d+i*48, k, _mm256_loadu_ps(s0+r*ld+k));
        }
        {
            PACK6(d+i*48, 40, _mm256_maskload_ps(s0+r*ld+40,first_four));
        }
    }
    for(int i=36;i<44;i+=4){
        const float *s0=a+(i+40)*ld+84;
        for(int k=0;k<40;k+=8){
            PACK4(d+i*48, k, _mm256_loadu_ps(s0+r*ld+k));
        }
        {
            PACK4(d+i*48, 40, _mm256_maskload_ps(s0+r*ld+40,first_four));
        }
    }
}
static __attribute__((noinline)) void right12(const float *restrict b,long ld,long j,float *dst,const float *prior){
    const float *v0=b+84*ld+0+j;
    for(int k=0;k<44;++k){
        #pragma GCC unroll 2
        for(int x=0;x<16;x+=8){
            _mm256_store_ps(dst+k*16+x,_mm256_sub_ps(_mm256_load_ps(prior+k*16+x), _mm256_loadu_ps(v0+k*ld+x)));
        }
    }
}
static __attribute__((noinline)) void left14(const float *restrict a,long ld,float *restrict d){
    const __m256i first_four=_mm256_setr_epi32(-1,-1,-1,-1,0,0,0,0);
    for(int i=0;i<36;i+=6){
        const float *s0=a+(i+0)*ld+84;
        for(int k=0;k<40;k+=8){
            PACK6(d+i*48, k, _mm256_loadu_ps(s0+r*ld+k));
        }
        {
            PACK6(d+i*48, 40, _mm256_maskload_ps(s0+r*ld+40,first_four));
        }
    }
    for(int i=36;i<40;i+=4){
        const float *s0=a+(i+0)*ld+84;
        for(int k=0;k<40;k+=8){
            PACK4(d+i*48, k, _mm256_loadu_ps(s0+r*ld+k));
        }
        {
            PACK4(d+i*48, 40, _mm256_maskload_ps(s0+r*ld+40,first_four));
        }
    }
}
static __attribute__((noinline)) void right14(const float *restrict b,long ld,long j,float *dst,const float *prior){
    const float *v0=b+84*ld+64+j;
    for(int k=0;k<44;++k){
        #pragma GCC unroll 2
        for(int x=0;x<16;x+=8){
            _mm256_store_ps(dst+k*16+x,_mm256_sub_ps(_mm256_load_ps(prior+k*16+x), _mm256_loadu_ps(v0+k*ld+x)));
        }
    }
}
static __attribute__((noinline)) void rank15(const float *restrict A,int lda,const float *restrict B,int ldb,float *restrict C,int ldc){
    _Alignas(64) float a[2112],b[704];
    _Alignas(64) float cache[2][2880];
    left0(A,lda,a);
    for(int j=0;j<64;j+=16){right0(B,ldb,j,b);
        leaf6_40_store(a+24,b+32,6,C+0*ldc+0+j);
        leaf4_40_store(a+1744,b+32,1,C+36*ldc+0+j);
    }
    left2(A,lda,a);
    for(int j=0;j<64;j+=16){right2(B,ldb,j,b);
        leaf6_44_store(a+24,b+32,6,C+40*ldc+0+j);
        leaf4_44_store(a+1744,b+32,2,C+76*ldc+0+j);
    }
    left5(A,lda,a);
    for(int j=0;j<64;j+=16){right5(B,ldb,j,cache[0]+(j/16)*720);
        leaf6_40_sub_store(a+24,cache[0]+(j/16)*720+32,6,C+0*ldc+0+j,C+84*ldc+0+j);
        leaf4_40_sub_store(a+1744,cache[0]+(j/16)*720+32,1,C+36*ldc+0+j,C+120*ldc+0+j);
        leaf4_40_store(a+1936,cache[0]+(j/16)*720+32,1,C+124*ldc+0+j);
    }
    left10(A,lda,a);
    for(int j=0;j<64;j+=16){right10(B,ldb,j,cache[1]+(j/16)*720);
        leaf6_44_sub_fork_clone(a+24,cache[1]+(j/16)*720+32,6,C+40*ldc+0+j,C+84*ldc+0+j,C+84*ldc+64+j);
        leaf4_44_sub_fork_clone(a+1744,cache[1]+(j/16)*720+32,2,C+76*ldc+0+j,C+120*ldc+0+j,C+120*ldc+64+j);
    }
    left7(A,lda,a);
    for(int j=0;j<64;j+=16){right7(B,ldb,j,cache[0]+(j/16)*720,cache[0]+(j/16)*720);
        leaf6_44_fork_clone_sub(a+24,cache[0]+(j/16)*720+32,6,C+0*ldc+0+j,C+0*ldc+64+j,C+84*ldc+64+j);
        leaf4_44_fork_clone_sub(a+1744,cache[0]+(j/16)*720+32,1,C+36*ldc+0+j,C+36*ldc+64+j,C+120*ldc+64+j);
        leaf4_44_sub(a+1936,cache[0]+(j/16)*720+32,1,C+124*ldc+64+j);
    }
    left13(A,lda,a);
    for(int j=0;j<64;j+=16){right13(B,ldb,j,cache[1]+(j/16)*720,cache[1]+(j/16)*720);
        leaf6_44_fork_clone_sub(a+24,cache[1]+(j/16)*720+32,6,C+40*ldc+0+j,C+40*ldc+64+j,C+84*ldc+0+j);
        leaf4_44_fork_clone_sub(a+1744,cache[1]+(j/16)*720+32,2,C+76*ldc+0+j,C+76*ldc+64+j,C+120*ldc+0+j);
    }
    left1(A,lda,a);
    for(int j=0;j<64;j+=16){right1(B,ldb,j,b);
        leaf6_40_add(a+24,b+32,6,C+0*ldc+0+j);
        leaf4_40_add(a+1744,b+32,1,C+36*ldc+0+j);
    }
    left3(A,lda,a);
    for(int j=0;j<64;j+=16){right3(B,ldb,j,b);
        leaf6_40_add_add(a+24,b+32,6,C+0*ldc+0+j,C+40*ldc+0+j);
        leaf4_40_add_add(a+1744,b+32,1,C+36*ldc+0+j,C+76*ldc+0+j);
        leaf4_40_add(a+1936,b+32,1,C+80*ldc+0+j);
    }
    left4(A,lda,a);
    for(int j=0;j<64;j+=16){right4(B,ldb,j,b);
        leaf6_44_add_sub(a+24,b+32,6,C+0*ldc+0+j,C+40*ldc+64+j);
        leaf4_44_add_sub(a+1744,b+32,1,C+36*ldc+0+j,C+76*ldc+64+j);
        leaf4_44_sub(a+1936,b+32,1,C+80*ldc+64+j);
    }
    left6(A,lda,a);
    for(int j=0;j<64;j+=16){right6(B,ldb,j,b);
        leaf6_44_add(a+24,b+32,6,C+84*ldc+0+j);
        leaf4_44_add(a+1744,b+32,2,C+120*ldc+0+j);
    }
    left8(A,lda,a);
    for(int j=0;j<64;j+=16){right8(B,ldb,j,b);
        leaf6_44_add(a+24,b+32,6,C+40*ldc+64+j);
        leaf4_44_add(a+1744,b+32,2,C+76*ldc+64+j);
    }
    left9(A,lda,a);
    for(int j=0;j<64;j+=16){right9(B,ldb,j,b);
        leaf6_44_add_add(a+24,b+32,6,C+0*ldc+64+j,C+40*ldc+64+j);
        leaf4_44_add_add(a+1744,b+32,1,C+36*ldc+64+j,C+76*ldc+64+j);
    }
    left11(A,lda,a);
    for(int j=0;j<64;j+=16){right11(B,ldb,j,b);
        leaf6_44_add(a+24,b+32,6,C+84*ldc+64+j);
        leaf4_44_add(a+1744,b+32,2,C+120*ldc+64+j);
    }
    left12(A,lda,a);
    for(int j=0;j<64;j+=16){right12(B,ldb,j,b,cache[1]+(j/16)*720);
        leaf6_44_sub_add(a+24,b+32,6,C+40*ldc+0+j,C+84*ldc+0+j);
        leaf4_44_sub_add(a+1744,b+32,2,C+76*ldc+0+j,C+120*ldc+0+j);
    }
    left14(A,lda,a);
    for(int j=0;j<64;j+=16){right14(B,ldb,j,b,cache[0]+(j/16)*720);
        leaf6_44_sub_add(a+24,b+32,6,C+0*ldc+64+j,C+84*ldc+64+j);
        leaf4_44_sub_add(a+1744,b+32,1,C+36*ldc+64+j,C+120*ldc+64+j);
    }
}


enum { DIM=128, COUNT=DIM*DIM };
static _Thread_local _Alignas(64) float balanced_a[COUNT],balanced_b[COUNT];

static inline unsigned max_bits(const float *p){
    __m256i z=_mm256_setzero_si256(),x=z,y=z,w=z,abs=_mm256_set1_epi32(0x7fffffff);
    for(int i=0;i<COUNT;i+=32){
        z=_mm256_max_epu32(z,_mm256_and_si256(abs,_mm256_loadu_si256((const __m256i *)(p+i))));
        x=_mm256_max_epu32(x,_mm256_and_si256(abs,_mm256_loadu_si256((const __m256i *)(p+i+8))));
        y=_mm256_max_epu32(y,_mm256_and_si256(abs,_mm256_loadu_si256((const __m256i *)(p+i+16))));
        w=_mm256_max_epu32(w,_mm256_and_si256(abs,_mm256_loadu_si256((const __m256i *)(p+i+24))));
    }
    z=_mm256_max_epu32(_mm256_max_epu32(z,x),_mm256_max_epu32(y,w));
    __m128i v=_mm_max_epu32(_mm256_castsi256_si128(z),_mm256_extracti128_si256(z,1));
    v=_mm_max_epu32(v,_mm_shuffle_epi32(v,0x4e));return (unsigned)_mm_cvtsi128_si32(_mm_max_epu32(v,_mm_shuffle_epi32(v,0xb1)));
}
static inline float as_float(unsigned u){float f;__builtin_memcpy(&f,&u,4);return f;}
static inline float pow2_normal(int e){return as_float((unsigned)(e+127)<<23);}
static __attribute__((noinline)) void scaled_copy(const float *x,float *y,int exponent){
    const int e=exponent>127?127:(exponent < -126?-126:exponent);
    const int rem=exponent-e, f=rem>127?127:(rem < -126?-126:rem);
    __m256 h=_mm256_set1_ps(pow2_normal(e));
    if(!rem){for(int i=0;i<COUNT;i+=8)_mm256_storeu_ps(y+i,_mm256_mul_ps(h,_mm256_loadu_ps(x+i)));return;}
    __m256 l=_mm256_set1_ps(pow2_normal(f)),last=_mm256_set1_ps(pow2_normal(rem-f));
    for(int i=0;i<COUNT;i+=8){__m256 v=_mm256_loadu_ps(x+i);__asm__("vmulps %1,%0,%0" : "+x"(v) : "x"(h));__asm__("vmulps %1,%0,%0" : "+x"(v) : "x"(l));_mm256_storeu_ps(y+i,_mm256_mul_ps(v,last));}
}
static inline int norm_exceeds(const float *c,float threshold){
    __m256 mask=_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff)),t=_mm256_set1_ps(threshold);
    for(int i=0;i<COUNT;i+=32){
        __m256 a=_mm256_max_ps(_mm256_and_ps(mask,_mm256_loadu_ps(c+i)),_mm256_and_ps(mask,_mm256_loadu_ps(c+i+8)));
        __m256 b=_mm256_max_ps(_mm256_and_ps(mask,_mm256_loadu_ps(c+i+16)),_mm256_and_ps(mask,_mm256_loadu_ps(c+i+24)));
        if(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_max_ps(a,b),t,_CMP_GT_OQ)))return 1;
    }
    return 0;
}
/* FP32 product residual by FMA and error-free TwoSum. Explicit instructions
   preserve the residual when the caller builds the entire file with fast-math. */
static inline __attribute__((always_inline)) void accurate_step(__m256 a,__m256 b,__m256 *hi,__m256 *lo){
    __m256 p,e,t,b1,err,d,s=*hi,l=*lo;
    __asm__ ("vmulps %[a],%[b],%[p]\n\t" "vmovaps %[p],%[e]\n\t" "vfmsub231ps %[a],%[b],%[e]\n\t"
             "vaddps %[p],%[s],%[t]\n\t" "vsubps %[s],%[t],%[b1]\n\t" "vsubps %[b1],%[t],%[err]\n\t"
             "vsubps %[err],%[s],%[err]\n\t" "vsubps %[b1],%[p],%[d]\n\t" "vaddps %[d],%[err],%[err]\n\t"
             "vaddps %[e],%[err],%[err]\n\t" "vaddps %[err],%[l],%[l]"
             : [p] "=&x"(p),[e] "=&x"(e),[t] "=&x"(t),[b1] "=&x"(b1),[err] "=&x"(err),[d] "=&x"(d),[l] "+&x"(l)
             : [s] "x"(s),[a] "x"(a),[b] "x"(b));
    *hi=t;*lo=l;
}
static __attribute__((noinline)) void accurate_product(const float *a,const float *b,float *c,const int *ids,int nk){
    _Alignas(64) float panel[DIM*16];
    for(int j=0;j<DIM;j+=16){
        for(int k=0;k<nk;++k){_mm256_store_ps(panel+k*16,_mm256_loadu_ps(b+ids[k]*DIM+j));_mm256_store_ps(panel+k*16+8,_mm256_loadu_ps(b+ids[k]*DIM+j+8));}
        for(int i=0;i<DIM;++i){__m256 h0=_mm256_setzero_ps(),l0=h0,h1=h0,l1=h0;
            for(int k=0;k<nk;++k){__m256 x=_mm256_set1_ps(a[i*DIM+ids[k]]);accurate_step(x,_mm256_load_ps(panel+k*16),&h0,&l0);accurate_step(x,_mm256_load_ps(panel+k*16+8),&h1,&l1);}
            _mm256_storeu_ps(c+i*DIM+j,_mm256_add_ps(h0,l0));_mm256_storeu_ps(c+i*DIM+j+8,_mm256_add_ps(h1,l1));
        }
    }
}

/* Repeated TwoSum preserves four successively smaller FP32 components for
   cancellation that would be amplified by a large final exponent restore. */
static inline __attribute__((always_inline)) __m256 two_add(__m256 *acc,__m256 p){
    __m256 t,h,b,e,s=*acc;
    __asm__("vaddps %[p],%[s],%[t]\n\t" "vsubps %[s],%[t],%[b]\n\t" "vsubps %[b],%[t],%[h]\n\t"
            "vsubps %[h],%[s],%[h]\n\t" "vsubps %[b],%[p],%[e]\n\t" "vaddps %[h],%[e],%[e]"
            : [t] "=&x"(t),[h] "=&x"(h),[b] "=&x"(b),[e] "=&x"(e) : [s] "x"(s),[p] "x"(p));*acc=t;return e;
}
static inline __attribute__((always_inline)) void insert_term(__m256 *a,__m256 *b,__m256 *c,__m256 *d,__m256 term){
    term=two_add(a,term);term=two_add(b,term);term=two_add(c,term);*d=_mm256_add_ps(*d,term);
}
static __attribute__((noinline)) void extended_product(const float *a,const float *b,float *c,const int *ids,int nk){
    _Alignas(64) float panel[DIM*8];
    for(int j=0;j<DIM;j+=8){
        for(int k=0;k<nk;++k)_mm256_store_ps(panel+8*k,_mm256_loadu_ps(b+ids[k]*DIM+j));
        for(int i=0;i<DIM;++i){__m256 s0=_mm256_setzero_ps(),s1=s0,s2=s0,s3=s0;
            for(int k=0;k<nk;++k){__m256 x=_mm256_set1_ps(a[i*DIM+ids[k]]),y=_mm256_load_ps(panel+k*8),p,e;
                __asm__("vmulps %[x],%[y],%[p]\n\t" "vmovaps %[p],%[e]\n\t" "vfmsub231ps %[x],%[y],%[e]"
                        : [p] "=&x"(p),[e] "=&x"(e):[x] "x"(x),[y] "x"(y));
                insert_term(&s0,&s1,&s2,&s3,p);insert_term(&s0,&s1,&s2,&s3,e);
            }
            /* Renormalize from the leading component. Merely adding the tail
               first would lose it when the leading two components cancel. */
            __m256 carry=two_add(&s0,s1);carry=two_add(&s2,carry);s3=_mm256_add_ps(s3,carry);
            carry=two_add(&s0,s2);s3=_mm256_add_ps(s3,carry);
            _mm256_storeu_ps(c+i*DIM+j,_mm256_add_ps(s0,s3));
        }
    }
}
static inline int value_exponent(unsigned u){return u<0x800000u?(31-__builtin_clz(u)-149):((int)(u>>23)-127);}
static inline __m256 mul_stage(__m256 x,__m256 y){__asm__("vmulps %1,%0,%0":"+x"(x):"x"(y));return x;}
/* Determine the true range of matching contraction coordinates before a
   global downscale can discard their products. A zero column or row contributes
   exactly zero; the compensated summation skips it in both operands. */
static __attribute__((noinline)) void recover_original(const float *a,const float *b,float *c){
    _Alignas(64) unsigned am[DIM]={0},bm[DIM];int indices[DIM],ne=0,top=-10000;
    __m256i mask=_mm256_set1_epi32(0x7fffffff);
    for(int row=0;row<DIM;++row){__m256i maxi=_mm256_setzero_si256();
        for(int j=0;j<DIM;j+=8){
            __m256i va=_mm256_and_si256(mask,_mm256_loadu_si256((const __m256i*)(a+row*DIM+j)));
            __m256i vb=_mm256_and_si256(mask,_mm256_loadu_si256((const __m256i*)(b+row*DIM+j)));
            _mm256_store_si256((__m256i*)(am+j),_mm256_max_epu32(va,_mm256_load_si256((const __m256i*)(am+j))));maxi=_mm256_max_epu32(maxi,vb);
        }
        __m128i m=_mm_max_epu32(_mm256_castsi256_si128(maxi),_mm256_extracti128_si256(maxi,1));m=_mm_max_epu32(m,_mm_shuffle_epi32(m,0x4e));m=_mm_max_epu32(m,_mm_shuffle_epi32(m,0xb1));bm[row]=(unsigned)_mm_cvtsi128_si32(m);
    }
    for(int k=0;k<DIM;++k)if(am[k]&&bm[k]){indices[ne++]=k;int e=value_exponent(am[k])+value_exponent(bm[k])+2;top=e>top?e:top;}
    if(!ne){__builtin_memset(c,0,(size_t)COUNT*sizeof(*c));return;}
    int shift=(top>85 || top < -85)?top:0;
    if(shift){
        _Alignas(64) float alpha[3][DIM],beta[3][DIM];
        for(int k=0;k<DIM;++k){
            if(!am[k]||!bm[k]){for(int z=0;z<3;++z)alpha[z][k]=beta[z][k]=0;continue;}
            int x=(value_exponent(bm[k])-value_exponent(am[k])-shift)/2,y=-shift-x;
            for(int z=0;z<3;++z){int u=x>127?127:x< -126?-126:x,v=y>127?127:y< -126?-126:y;alpha[z][k]=pow2_normal(u);beta[z][k]=pow2_normal(v);x-=u;y-=v;}
        }
        for(int k=0;k<DIM;++k){__m256 y0=_mm256_set1_ps(beta[0][k]),y1=_mm256_set1_ps(beta[1][k]),y2=_mm256_set1_ps(beta[2][k]);
            for(int j=0;j<DIM;j+=8){__m256 x=_mm256_loadu_ps(a+k*DIM+j),y=_mm256_loadu_ps(b+k*DIM+j);
                x=mul_stage(x,_mm256_load_ps(alpha[0]+j));x=mul_stage(x,_mm256_load_ps(alpha[1]+j));x=mul_stage(x,_mm256_load_ps(alpha[2]+j));
                y=mul_stage(y,y0);y=mul_stage(y,y1);y=mul_stage(y,y2);
                _mm256_store_ps(balanced_a+k*DIM+j,x);_mm256_store_ps(balanced_b+k*DIM+j,y);
            }
        }
        a=balanced_a;b=balanced_b;
    }
    accurate_product(a,b,c,indices,ne);
    if(shift>45 && !norm_exceeds(c,0x1p-14f))extended_product(a,b,c,indices,ne);
    if(shift)scaled_copy(c,c,shift);
}
static void guarded_product(const float *a,const float *b,float *c){
    const float *source_a=a,*source_b=b;
    unsigned u=max_bits(a),v=max_bits(b);
    if(u>=0x7f800000u || v>=0x7f800000u){gemm_fallback(a,b,c,DIM,DIM,DIM);return;}
    if(u==0 || v==0){__builtin_memset(c,0,(size_t)COUNT*sizeof(*c));return;}
    int ea=u<0x800000u?(31-__builtin_clz(u)-149):((int)(u>>23)-127);
    int eb=v<0x800000u?(31-__builtin_clz(v)-149):((int)(v>>23)-127),sa=0,sb=0;
    /* Exact power-of-two normalization protects the intermediate products. */
    unsigned before=_mm_getcsr();int gradual=(ea < -80 || eb < -80 || ea > 80 || eb > 80);
    if(gradual)_mm_setcsr(before & ~0x8040u);
    if(ea < -40 || eb < -40 || ea > 40 || eb > 40){sa=-ea;sb=-eb;}
    else if(ea-eb>1 || eb-ea>1){sa=(eb-ea)/2;sb=-sa;}
    if(sa){scaled_copy(a,balanced_a,sa);a=balanced_a;}
    if(sb){scaled_copy(b,balanced_b,sb);b=balanced_b;}
    float am=pow2_normal(ea+sa+1),bm=pow2_normal(eb+sb+1);
    rank15(a,DIM,b,DIM,c,DIM);
    /* n*max|A|*max|B| is an upper bound on every absolute dot sum. A small
       output on this scale indicates cancellation or little overlapping support.
       This is a conditioning screen, not a universal forward-error bound. */
    if(!norm_exceeds(c,(am*bm)*(DIM*(1.0f/64.0f))))recover_original(source_a,source_b,c);
    else if(sa+sb)scaled_copy(c,c,-sa-sb);
    if(gradual)_mm_setcsr((_mm_getcsr()&0x3fu)|(before&~0x3fu));
}
#endif
void challenge_gemm(const float *restrict a,const float *restrict b,float *restrict c,int m,int n,int k){
    if(m<=0||n<=0)return;
    if(k<=0){memset(c,0,(size_t)m*n*sizeof(*c));return;}
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
    if(m==128&&n==128&&k==128){guarded_product(a,b,c);return;}
#endif
    gemm_fallback(a,b,c,m,n,k);
}
