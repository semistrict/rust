/*
 * ABI-preserving x86-64 System V lazy compilation trampoline.
 *
 * Entry contract:
 *   Caller executed: `call stub_i` (rsp is 16n + 8, [rsp] = caller_ret)
 *   stub_i executed: `jmp qword ptr [rip + got_i]` -> slow_thunk_i
 *   slow_thunk_i executed: `call qword ptr [rip + common_ptr]`
 *     -> rsp is now 16n, [rsp + 0] = slow_thunk_i + 6, [rsp + 8] = caller_ret.
 *
 * We save ALL SysV AMD64 caller-saved GPRs and XMM0..XMM7, call
 *   void *target = rustc_lazy_jit_resolve_from_ret_addr(slow_thunk_i + 6);
 * overwrite [rsp_entry + 0] with `target`, restore ALL registers verbatim,
 * and execute `ret` to tail-jump straight to `target` with [rsp] = caller_ret
 * and every single register and stack byte identical to a direct call.
 */

    .text
    .globl rustc_lazy_jit_lazy_trampoline_common
    .type rustc_lazy_jit_lazy_trampoline_common, @function
    .p2align 4
rustc_lazy_jit_lazy_trampoline_common:
    .cfi_startproc
    /* Save 9 caller-saved GPRs (72 bytes) + 8-byte pad = 80 bytes -> rsp stays 16-aligned */
    pushq %rax
    .cfi_adjust_cfa_offset 8
    pushq %rcx
    .cfi_adjust_cfa_offset 8
    pushq %rdx
    .cfi_adjust_cfa_offset 8
    pushq %rsi
    .cfi_adjust_cfa_offset 8
    pushq %rdi
    .cfi_adjust_cfa_offset 8
    pushq %r8
    .cfi_adjust_cfa_offset 8
    pushq %r9
    .cfi_adjust_cfa_offset 8
    pushq %r10
    .cfi_adjust_cfa_offset 8
    pushq %r11
    .cfi_adjust_cfa_offset 8
    /* Reserve 136 bytes: 8-byte pad + 128 bytes for xmm0..xmm7 (total pushed = 208 bytes, 16-aligned!) */
    subq $136, %rsp
    .cfi_adjust_cfa_offset 136

    movdqu %xmm0,   0(%rsp)
    movdqu %xmm1,  16(%rsp)
    movdqu %xmm2,  32(%rsp)
    movdqu %xmm3,  48(%rsp)
    movdqu %xmm4,  64(%rsp)
    movdqu %xmm5,  80(%rsp)
    movdqu %xmm6,  96(%rsp)
    movdqu %xmm7, 112(%rsp)

    /* Load slow_thunk return address from [rsp + 208] */
    movq 208(%rsp), %rdi
    call rustc_lazy_jit_resolve_from_ret_addr@PLT

    /* Replace [rsp + 208] with resolved target address for tail `ret` */
    movq %rax, 208(%rsp)

    movdqu   0(%rsp), %xmm0
    movdqu  16(%rsp), %xmm1
    movdqu  32(%rsp), %xmm2
    movdqu  48(%rsp), %xmm3
    movdqu  64(%rsp), %xmm4
    movdqu  80(%rsp), %xmm5
    movdqu  96(%rsp), %xmm6
    movdqu 112(%rsp), %xmm7

    addq $136, %rsp
    .cfi_adjust_cfa_offset -136
    popq %r11
    .cfi_adjust_cfa_offset -8
    popq %r10
    .cfi_adjust_cfa_offset -8
    popq %r9
    .cfi_adjust_cfa_offset -8
    popq %r8
    .cfi_adjust_cfa_offset -8
    popq %rdi
    .cfi_adjust_cfa_offset -8
    popq %rsi
    .cfi_adjust_cfa_offset -8
    popq %rdx
    .cfi_adjust_cfa_offset -8
    popq %rcx
    .cfi_adjust_cfa_offset -8
    popq %rax
    .cfi_adjust_cfa_offset -8

    /* Tail-jump to target without clobbering any register! */
    ret
    .cfi_endproc
    .size rustc_lazy_jit_lazy_trampoline_common, .-rustc_lazy_jit_lazy_trampoline_common

    .section .note.GNU-stack,"",@progbits
