/*
 * ABI-preserving lazy compilation trampoline (x86-64 SysV & AArch64 AAPCS64).
 */

#if defined(__x86_64__)
/*
 * Entry contract (x86-64 SysV):
 *   Caller executed: `call stub_i` (rsp is 16n + 8, [rsp] = caller_ret)
 *   stub_i executed: `jmp qword ptr [rip + got_i]` -> slow_thunk_i
 *   slow_thunk_i executed: `call qword ptr [rip + common_ptr]`
 *     -> rsp is now 16n, [rsp + 0] = slow_thunk_i + 6, [rsp + 8] = caller_ret.
 */

    .text
    .globl rustc_lazy_jit_lazy_trampoline_common
    .type rustc_lazy_jit_lazy_trampoline_common, @function
    .p2align 4
rustc_lazy_jit_lazy_trampoline_common:
    .cfi_startproc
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

    movq 208(%rsp), %rdi
    call rustc_lazy_jit_resolve_from_ret_addr@PLT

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

    ret
    .cfi_endproc
    .size rustc_lazy_jit_lazy_trampoline_common, .-rustc_lazy_jit_lazy_trampoline_common

    .section .note.GNU-stack,"",@progbits

#elif defined(__aarch64__)
/*
 * Entry contract (AArch64 AAPCS64):
 *   Caller executed: `bl stub_i` (x30 = caller_ret, sp is 16-aligned)
 *   stub_i executed: `ldr x16, #16; ldr x16, [x16]; br x16` -> slow_thunk_i
 *   slow_thunk_i executed: `adr x16, #0; ldr x17, #12; br x17` -> common
 *     -> x16 = &slow_thunk_i, x30 = caller_ret, sp untouched, x0..x15/q0..q7 untouched.
 *
 * We save x29/x30, x0..x15, and q0..q7 (272 bytes, 16-aligned), call
 *   void *target = rustc_lazy_jit_resolve_from_ret_addr(x16);
 * move target into x16, restore all registers verbatim, and tail-jump `br x16`.
 */

#ifdef __APPLE__
#define CSYM(name) _##name
#else
#define CSYM(name) name
#endif

    .text
    .globl CSYM(rustc_lazy_jit_lazy_trampoline_common)
#ifndef __APPLE__
    .type rustc_lazy_jit_lazy_trampoline_common, @function
#endif
    .p2align 4
CSYM(rustc_lazy_jit_lazy_trampoline_common):
    .cfi_startproc
    sub sp, sp, #272
    .cfi_def_cfa_offset 272

    stp x29, x30, [sp, #0]
    .cfi_offset x29, -272
    .cfi_offset x30, -264
    mov x29, sp

    stp x0,  x1,  [sp, #16]
    stp x2,  x3,  [sp, #32]
    stp x4,  x5,  [sp, #48]
    stp x6,  x7,  [sp, #64]
    stp x8,  x9,  [sp, #80]
    stp x10, x11, [sp, #96]
    stp x12, x13, [sp, #112]
    stp x14, x15, [sp, #128]

    stp q0,  q1,  [sp, #144]
    stp q2,  q3,  [sp, #176]
    stp q4,  q5,  [sp, #208]
    stp q6,  q7,  [sp, #240]

    mov x0, x16
    bl CSYM(rustc_lazy_jit_resolve_from_ret_addr)
    mov x16, x0

    ldp q6,  q7,  [sp, #240]
    ldp q4,  q5,  [sp, #208]
    ldp q2,  q3,  [sp, #176]
    ldp q0,  q1,  [sp, #144]

    ldp x14, x15, [sp, #128]
    ldp x12, x13, [sp, #112]
    ldp x10, x11, [sp, #96]
    ldp x8,  x9,  [sp, #80]
    ldp x6,  x7,  [sp, #64]
    ldp x4,  x5,  [sp, #48]
    ldp x2,  x3,  [sp, #32]
    ldp x0,  x1,  [sp, #16]

    ldp x29, x30, [sp, #0]
    add sp, sp, #272
    .cfi_def_cfa_offset 0
    .cfi_restore x29
    .cfi_restore x30

    br x16
    .cfi_endproc

#ifdef __APPLE__
/*
 * Darwin AArch64 TLV calling convention (LLVM CSR_Darwin_AArch64_TLS):
 *   x0 holds MachOTlvDesc*; return value in x0 is the thread-local address.
 *   Callers assume ALL registers survive except x0, x16, x17, and x30 (LR) —
 *   including x1..x15, x19..x28, x29, and all 128-bit SIMD/FP q0..q31.
 *   x19..x28 are AAPCS64 callee-saved; we save/restore x1..x15, nzcv, x29/x30,
 *   and q0..q31 around the C helper `_rustc_lazy_jit_macho_tlv_thunk_impl`.
 *
 * Frame layout (656 bytes, 16-byte aligned):
 *   [sp,   #0..#15]   x29, x30
 *   [sp,  #16..#143]  x1..x15, saved nzcv (via x16)
 *   [sp, #144..#655]  q0..q31
 */
    .globl _rustc_lazy_jit_macho_tlv_thunk
    .p2align 4
_rustc_lazy_jit_macho_tlv_thunk:
    .cfi_startproc
    sub sp, sp, #656
    .cfi_def_cfa_offset 656

    stp x29, x30, [sp, #0]
    .cfi_offset x29, -656
    .cfi_offset x30, -648
    mov x29, sp

    mrs x16, nzcv
    stp x1,  x2,  [sp, #16]
    stp x3,  x4,  [sp, #32]
    stp x5,  x6,  [sp, #48]
    stp x7,  x8,  [sp, #64]
    stp x9,  x10, [sp, #80]
    stp x11, x12, [sp, #96]
    stp x13, x14, [sp, #112]
    stp x15, x16, [sp, #128]

    stp q0,  q1,  [sp, #144]
    stp q2,  q3,  [sp, #176]
    stp q4,  q5,  [sp, #208]
    stp q6,  q7,  [sp, #240]
    stp q8,  q9,  [sp, #272]
    stp q10, q11, [sp, #304]
    stp q12, q13, [sp, #336]
    stp q14, q15, [sp, #368]
    stp q16, q17, [sp, #400]
    stp q18, q19, [sp, #432]
    stp q20, q21, [sp, #464]
    stp q22, q23, [sp, #496]
    stp q24, q25, [sp, #528]
    stp q26, q27, [sp, #560]
    stp q28, q29, [sp, #592]
    stp q30, q31, [sp, #624]

    bl _rustc_lazy_jit_macho_tlv_thunk_impl

    ldp q30, q31, [sp, #624]
    ldp q28, q29, [sp, #592]
    ldp q26, q27, [sp, #560]
    ldp q24, q25, [sp, #528]
    ldp q22, q23, [sp, #496]
    ldp q20, q21, [sp, #464]
    ldp q18, q19, [sp, #432]
    ldp q16, q17, [sp, #400]
    ldp q14, q15, [sp, #368]
    ldp q12, q13, [sp, #336]
    ldp q10, q11, [sp, #304]
    ldp q8,  q9,  [sp, #272]
    ldp q6,  q7,  [sp, #240]
    ldp q4,  q5,  [sp, #208]
    ldp q2,  q3,  [sp, #176]
    ldp q0,  q1,  [sp, #144]

    ldp x15, x16, [sp, #128]
    ldp x13, x14, [sp, #112]
    ldp x11, x12, [sp, #96]
    ldp x9,  x10, [sp, #80]
    ldp x7,  x8,  [sp, #64]
    ldp x5,  x6,  [sp, #48]
    ldp x3,  x4,  [sp, #32]
    ldp x1,  x2,  [sp, #16]
    msr nzcv, x16

    ldp x29, x30, [sp, #0]
    add sp, sp, #656
    .cfi_def_cfa_offset 0
    .cfi_restore x29
    .cfi_restore x30

    ret
    .cfi_endproc
#else
    .size rustc_lazy_jit_lazy_trampoline_common, .-rustc_lazy_jit_lazy_trampoline_common
    .section .note.GNU-stack,"",@progbits
#endif

#else
#error "Unsupported architecture for rustc_fast_lazy_jit_stub.S"
#endif
