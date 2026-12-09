#ifndef RUSTC_FAST_JIT_ABI_H
#define RUSTC_FAST_JIT_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RUSTC_JIT_MOD_MAGIC 0x524A4954u /* "RJIT" */

/* Compact relocation-minimal symbol entry: name is at mod->strtab + name_off */
typedef struct RustcJitSymEntry {
    const void *addr;
    uint32_t name_off;
    uint32_t pad;
} RustcJitSymEntry;

/*
 * Emitted once per CGU into ELF section "rustc_jit_mods" (8-byte aligned).
 * All strings live in a single relocation-free `strtab` blob.
 */
typedef struct RustcJitModuleDesc {
    uint32_t magic;
    uint32_t bc_len;            /* compressed (or raw) bitcode byte length */
    uint32_t bc_raw_len;        /* uncompressed length (0 => raw uncompressed) */
    uint32_t num_syms;          /* number of entries in `syms` */
    uint32_t num_def_fns;       /* number of entries in `def_fn_offs` */
    uint32_t strtab_len;        /* byte length of `strtab` */
    const uint8_t *bc_data;     /* pointer to bitcode bytes in .rodata */
    const char *strtab;         /* single null-separated string table in .rodata */
    const RustcJitSymEntry *syms; /* runtime addresses of globals & functions */
    const uint32_t *def_fn_offs;  /* offsets into `strtab` for defined functions */
} RustcJitModuleDesc;

/* Per-function descriptor for Tier-1 entry tier-up */
typedef struct RustcJitFnDesc {
    void *compiled_fn;          /* atomic: NULL until Tier-1 compiled */
    int32_t counter;            /* initialized to CALL_THRESHOLD, decremented on entry */
    int32_t state;              /* atomic: 0=cold, 1=queued/compiling, 2=compiled, 3=disabled */
    const RustcJitModuleDesc *mod;
    uint32_t fn_name_off;       /* offset into mod->strtab */
    uint32_t pad;
} RustcJitFnDesc;

/* Per-loop descriptor for On-Stack Replacement (OSR) */
typedef struct RustcOsrLoopDesc {
    void *compiled_fn;          /* atomic: int32_t (*)(void *osr_state) */
    int32_t counter;            /* initialized to OSR_THRESHOLD, decremented per iteration */
    int32_t state;              /* atomic: 0=cold, 1=queued/compiling, 2=compiled, 3=disabled */
    const RustcJitModuleDesc *mod;
    uint32_t fn_name_off;       /* offset into mod->strtab */
    uint32_t header_bb_idx;     /* BB index of loop header H in clean pre-instr IR */
    uint32_t num_live_ins;      /* sanity check against runtime collector */
    uint32_t num_exits;         /* sanity check against runtime collector */
} RustcOsrLoopDesc;

/* Runtime entrypoints called from Tier-0 code (defined in rustc_fast_jit_shim.c) */
void *__rustc_jit_compile_fn(RustcJitFnDesc *desc);
int32_t __rustc_osr_enter(RustcOsrLoopDesc *desc, void *osr_state);

/* Engine plugin entrypoints (defined in librustc_fast_jit_engine.so) */
typedef void (*RustcJitInitFn)(const RustcJitModuleDesc *start,
                               const RustcJitModuleDesc *stop);
typedef void (*RustcJitRegisterModFn)(const RustcJitModuleDesc *desc);
typedef void *(*RustcJitFallbackSymFn)(void *ctx, const char *name);
typedef void (*RustcJitOnFnCompiledFn)(void *ctx, const char *name, void *addr);
typedef void (*RustcJitSetLazyJitHooksFn)(RustcJitFallbackSymFn fallback_sym,
                                      RustcJitOnFnCompiledFn on_fn_compiled,
                                      void *ctx);
typedef void *(*RustcJitCompileFnPtr)(RustcJitFnDesc *desc);
typedef int32_t (*RustcOsrEnterFnPtr)(RustcOsrLoopDesc *desc, void *osr_state);
typedef void (*RustcJitEnqueueFnPtr)(RustcJitFnDesc *desc);
typedef void (*RustcJitEnqueueOsrPtr)(RustcOsrLoopDesc *desc);

typedef void (*RustcJitOnTier1ObjFn)(void *ctx,
                                     int is_osr,
                                     const char *fn_name,
                                     uint32_t header_bb_idx,
                                     const char *entry_name,
                                     const uint8_t *obj_bytes,
                                     size_t obj_len);
typedef void (*RustcJitSetTier1ObjCbFn)(RustcJitOnTier1ObjFn cb, void *ctx);

void rustc_fast_jit_register_module(const RustcJitModuleDesc *desc);
void rustc_fast_jit_set_lazy_jit_hooks(RustcJitFallbackSymFn fallback_sym,
                                  RustcJitOnFnCompiledFn on_fn_compiled,
                                  void *ctx);
void rustc_fast_jit_set_tier1_obj_cb(RustcJitOnTier1ObjFn cb, void *ctx);

#ifdef __cplusplus
}
#endif

#endif /* RUSTC_FAST_JIT_ABI_H */
