#ifndef RUSTC_FAST_JVM_ABI_H
#define RUSTC_FAST_JVM_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void *(*RustcJvmHostDlsymCb)(const char *name);
typedef int (*RustcJvmIsLazySymCb)(void *ctx, const char *name, size_t len);
typedef void *(*RustcJvmResolveStubCb)(void *ctx, uint32_t stub_id, const char *name, size_t len);
typedef void *(*RustcJvmResolveStaticCb)(void *ctx, const char *name, size_t len);

typedef struct RustcJvmRt RustcJvmRt;

/* Launcher entrypoints (in rustc_fast_jvm_launcher.o, linked into target bin) */
int __rustc_jvm_entry(int argc, char **argv, const char *manifest_path);
void *__rustc_jvm_host_dlsym(const char *name);

/* Driver entrypoints (exported by librustc_driver.so) */
typedef int (*RustcJvmRunMainFn)(const char *manifest_path,
                                 int argc,
                                 char **argv,
                                 RustcJvmHostDlsymCb host_dlsym);
typedef int (*RustcJvmAttachCompilerFn)(const char *manifest_path,
                                        RustcJvmRt *rt,
                                        RustcJvmHostDlsymCb host_dlsym);

/* Runtime JIT + Stub Table API (exported by librustc_fast_jvm_rt.so) */
RustcJvmRt *rustc_jvm_rt_create(RustcJvmResolveStubCb resolve_stub_cb,
                                RustcJvmIsLazySymCb is_lazy_sym_cb,
                                RustcJvmResolveStaticCb resolve_static_cb,
                                RustcJvmHostDlsymCb host_dlsym_cb,
                                void *ctx);
void rustc_jvm_rt_destroy(RustcJvmRt *rt);
void rustc_jvm_rt_shutdown_active(void);
typedef void (*RustcJvmShutdownActiveFn)(void);

int rustc_jvm_rt_add_object(RustcJvmRt *rt,
                            const uint8_t *buf,
                            size_t len,
                            const char *name);

void *rustc_jvm_rt_lookup(RustcJvmRt *rt, const char *name);
int rustc_jvm_rt_is_defined(RustcJvmRt *rt, const char *name);
void *rustc_jvm_rt_get_or_create_stub(RustcJvmRt *rt, const char *name, size_t len, uint32_t *out_stub_id);
void rustc_jvm_rt_patch_stub(RustcJvmRt *rt, uint32_t stub_id, void *addr);
void rustc_jvm_rt_patch_stub_by_name(RustcJvmRt *rt, const char *name, size_t len, void *addr);
void rustc_jvm_rt_register_osr_module(RustcJvmRt *rt, const void *mod_desc);
void rustc_jvm_rt_set_entry_meta(RustcJvmRt *rt,
                                 const char *start_sym,
                                 const char *main_sym,
                                 uint8_t sigpipe);
void rustc_jvm_rt_set_cache_path(RustcJvmRt *rt, const char *cache_path);
int rustc_jvm_rt_save_cache(RustcJvmRt *rt, const char *cache_path);
void rustc_jvm_rt_attach_callbacks(RustcJvmRt *rt,
                                   RustcJvmResolveStubCb resolve_stub_cb,
                                   RustcJvmIsLazySymCb is_lazy_sym_cb,
                                   RustcJvmResolveStaticCb resolve_static_cb,
                                   void *ctx);
int rustc_jvm_rt_run_cached(const char *cache_path,
                            const char *manifest_path,
                            const char *driver_path,
                            int argc,
                            char **argv,
                            RustcJvmHostDlsymCb host_dlsym);
typedef int (*RustcJvmRunCachedFn)(const char *cache_path,
                                   const char *manifest_path,
                                   const char *driver_path,
                                   int argc,
                                   char **argv,
                                   RustcJvmHostDlsymCb host_dlsym);
void *rustc_jvm_rt_resolve_so_miss(const char *manifest_path,
                                   const char *driver_path,
                                   void *so_handle,
                                   const char *sym_name,
                                   RustcJvmHostDlsymCb host_dlsym);
typedef void *(*RustcJvmResolveSoMissFn)(const char *manifest_path,
                                         const char *driver_path,
                                         void *so_handle,
                                         const char *sym_name,
                                         RustcJvmHostDlsymCb host_dlsym);
void rustc_jvm_rt_print_stats(RustcJvmRt *rt);

/* Assembly trampoline helper */
void rustc_jvm_lazy_trampoline_common(void);
void *rustc_jvm_resolve_from_ret_addr(uintptr_t ret_addr);

#ifdef __cplusplus
}
#endif

#endif /* RUSTC_FAST_JVM_ABI_H */
