#ifndef RUSTC_FAST_LAZY_JIT_ABI_H
#define RUSTC_FAST_LAZY_JIT_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void *(*RustcLazyJitHostDlsymCb)(const char *name);
typedef int (*RustcLazyJitIsLazySymCb)(void *ctx, const char *name, size_t len);
typedef void *(*RustcLazyJitResolveStubCb)(void *ctx, uint32_t stub_id, const char *name, size_t len);
typedef void *(*RustcLazyJitResolveStaticCb)(void *ctx, const char *name, size_t len);

typedef struct RustcLazyJitRt RustcLazyJitRt;

/* Launcher entrypoints (in rustc_fast_lazy_jit_launcher.o, linked into target bin) */
int __rustc_lazy_jit_entry(int argc, char **argv, const char *manifest_path);
void *__rustc_lazy_jit_host_dlsym(const char *name);

/* Driver entrypoints (exported by librustc_driver.so) */
typedef int (*RustcLazyJitRunMainFn)(const char *manifest_path,
                                 int argc,
                                 char **argv,
                                 RustcLazyJitHostDlsymCb host_dlsym);
typedef int (*RustcLazyJitAttachCompilerFn)(const char *manifest_path,
                                        RustcLazyJitRt *rt,
                                        RustcLazyJitHostDlsymCb host_dlsym);

/* Runtime JIT + Stub Table API (exported by librustc_fast_lazy_jit_rt.so) */
RustcLazyJitRt *rustc_lazy_jit_rt_create(RustcLazyJitResolveStubCb resolve_stub_cb,
                                RustcLazyJitIsLazySymCb is_lazy_sym_cb,
                                RustcLazyJitResolveStaticCb resolve_static_cb,
                                RustcLazyJitHostDlsymCb host_dlsym_cb,
                                void *ctx);
void rustc_lazy_jit_rt_destroy(RustcLazyJitRt *rt);
void rustc_lazy_jit_rt_shutdown_active(void);
typedef void (*RustcLazyJitShutdownActiveFn)(void);

int rustc_lazy_jit_rt_add_object(RustcLazyJitRt *rt,
                            const uint8_t *buf,
                            size_t len,
                            const char *name);

void *rustc_lazy_jit_rt_lookup(RustcLazyJitRt *rt, const char *name);
int rustc_lazy_jit_rt_is_defined(RustcLazyJitRt *rt, const char *name);
void *rustc_lazy_jit_rt_get_or_create_stub(RustcLazyJitRt *rt, const char *name, size_t len, uint32_t *out_stub_id);
void rustc_lazy_jit_rt_patch_stub(RustcLazyJitRt *rt, uint32_t stub_id, void *addr);
void rustc_lazy_jit_rt_patch_stub_by_name(RustcLazyJitRt *rt, const char *name, size_t len, void *addr);
void rustc_lazy_jit_rt_register_osr_module(RustcLazyJitRt *rt, const void *mod_desc);
void rustc_lazy_jit_rt_set_entry_meta(RustcLazyJitRt *rt,
                                 const char *start_sym,
                                 const char *main_sym,
                                 uint8_t sigpipe);
void rustc_lazy_jit_rt_set_cache_path(RustcLazyJitRt *rt, const char *cache_path);
int rustc_lazy_jit_rt_save_cache(RustcLazyJitRt *rt, const char *cache_path);
void rustc_lazy_jit_rt_attach_callbacks(RustcLazyJitRt *rt,
                                   RustcLazyJitResolveStubCb resolve_stub_cb,
                                   RustcLazyJitIsLazySymCb is_lazy_sym_cb,
                                   RustcLazyJitResolveStaticCb resolve_static_cb,
                                   void *ctx);
int rustc_lazy_jit_rt_run_cached(const char *cache_path,
                            const char *manifest_path,
                            const char *driver_path,
                            int argc,
                            char **argv,
                            RustcLazyJitHostDlsymCb host_dlsym);
typedef int (*RustcLazyJitRunCachedFn)(const char *cache_path,
                                   const char *manifest_path,
                                   const char *driver_path,
                                   int argc,
                                   char **argv,
                                   RustcLazyJitHostDlsymCb host_dlsym);
void *rustc_lazy_jit_rt_resolve_so_miss(const char *manifest_path,
                                   const char *driver_path,
                                   void *so_handle,
                                   const char *sym_name,
                                   RustcLazyJitHostDlsymCb host_dlsym);
typedef void *(*RustcLazyJitResolveSoMissFn)(const char *manifest_path,
                                         const char *driver_path,
                                         void *so_handle,
                                         const char *sym_name,
                                         RustcLazyJitHostDlsymCb host_dlsym);
void rustc_lazy_jit_rt_print_stats(RustcLazyJitRt *rt);

/* Assembly trampoline helper */
void rustc_lazy_jit_lazy_trampoline_common(void);
void *rustc_lazy_jit_resolve_from_ret_addr(uintptr_t ret_addr);

#ifdef __cplusplus
}
#endif

#endif /* RUSTC_FAST_LAZY_JIT_ABI_H */
