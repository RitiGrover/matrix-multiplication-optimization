/* void axpy_asm(float *row, const float *other, long long n, float scale);
 * row[j] += scale * other[j], eight floats at a time (AVX2 + FMA), AT&T syntax.
 *
 * Arguments arrive in different registers on Windows and on Linux, so the first
 * few instructions move them into the same places.
 *   after set-up: rcx = row, rdx = other, r8 = n, ymm0 = scale in all 8 lanes
 */
        .text
        .globl  axpy_asm
axpy_asm:
#ifdef _WIN32
        vbroadcastss %xmm3, %ymm0       /* Windows: rcx, rdx, r8, xmm3 */
#else
        vbroadcastss %xmm0, %ymm0       /* Linux:   rdi, rsi, rdx, xmm0 */
        movq    %rdx, %r8
        movq    %rsi, %rdx
        movq    %rdi, %rcx
#endif
        xorq    %rax, %rax              /* j = 0 */
        movq    %r8, %r9
        andq    $-8, %r9                /* r9 = n rounded down to a multiple of 8 */

.Lvector:
        cmpq    %r9, %rax
        jge     .Ltail
        vmovups (%rcx,%rax,4), %ymm1            /* ymm1 = row[j..j+7] */
        vfmadd231ps (%rdx,%rax,4), %ymm0, %ymm1 /* ymm1 += scale * other[j..j+7] */
        vmovups %ymm1, (%rcx,%rax,4)
        addq    $8, %rax
        jmp     .Lvector

.Ltail:                                 /* leftover elements, one at a time */
        cmpq    %r8, %rax
        jge     .Ldone
        vmovss  (%rcx,%rax,4), %xmm1
        vfmadd231ss (%rdx,%rax,4), %xmm0, %xmm1
        vmovss  %xmm1, (%rcx,%rax,4)
        incq    %rax
        jmp     .Ltail

.Ldone:
        vzeroupper
        ret

#if defined(__linux__) && defined(__ELF__)
        .section .note.GNU-stack,"",@progbits
#endif
