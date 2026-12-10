#define _GNU_SOURCE
#include "rustc_fast_jit_abi.h"

#include <dlfcn.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef __APPLE__
extern const RustcJitModuleDesc __start_rustc_jit_mods[] __asm("section$start$__DATA$rustc_jit_mods");
extern const RustcJitModuleDesc __stop_rustc_jit_mods[] __asm("section$end$__DATA$rustc_jit_mods");
#else
extern const RustcJitModuleDesc __start_rustc_jit_mods[] __attribute__((weak));
extern const RustcJitModuleDesc __stop_rustc_jit_mods[] __attribute__((weak));
#endif

#ifndef RUSTC_FAST_JIT_ENGINE_DEFAULT_PATH
#ifdef __APPLE__
#define RUSTC_FAST_JIT_ENGINE_DEFAULT_PATH "librustc_fast_jit_engine.dylib"
#else
#define RUSTC_FAST_JIT_ENGINE_DEFAULT_PATH "librustc_fast_jit_engine.so"
#endif
#endif

#define PENDING_CAP 256

typedef struct PendingItem {
    int is_osr;
    void *desc;
} PendingItem;

static pthread_once_t g_init_once = PTHREAD_ONCE_INIT;
static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_sync_mode = 0;
static int g_runtime_disabled = 0;
static int g_engine_ready = 0; /* 0=loading, 1=ready, -1=failed */
static RustcJitCompileFnPtr g_compile_fn = NULL;
static RustcOsrEnterFnPtr g_osr_enter = NULL;
static RustcJitEnqueueFnPtr g_enqueue_fn = NULL;
static RustcJitEnqueueOsrPtr g_enqueue_osr = NULL;
typedef void (*RustcJitShutdownFnPtr)(void);
static RustcJitShutdownFnPtr g_shutdown_fn = NULL;

static PendingItem g_pending[PENDING_CAP];
static uint32_t g_pending_len = 0;

static void load_engine_sync(void) {
    const char *path = getenv("RUSTC_FAST_JIT_ENGINE");
    if (!path || !path[0]) {
        path = RUSTC_FAST_JIT_ENGINE_DEFAULT_PATH;
    }

    void *handle = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
    if (!handle) {
        if (getenv("RUSTC_FAST_JIT_STATS")) {
            fprintf(stderr, "[rustc-fast-jit] dlopen(%s) failed: %s\n", path, dlerror());
        }
        pthread_mutex_lock(&g_mu);
        __atomic_store_n(&g_engine_ready, -1, __ATOMIC_RELEASE);
        pthread_mutex_unlock(&g_mu);
        return;
    }

    RustcJitInitFn init_fn = (RustcJitInitFn)dlsym(handle, "rustc_fast_jit_engine_init");
    RustcJitCompileFnPtr compile_fn =
        (RustcJitCompileFnPtr)dlsym(handle, "rustc_fast_jit_compile_fn_impl");
    RustcOsrEnterFnPtr osr_fn =
        (RustcOsrEnterFnPtr)dlsym(handle, "rustc_fast_osr_enter_impl");
    RustcJitEnqueueFnPtr enq_fn =
        (RustcJitEnqueueFnPtr)dlsym(handle, "rustc_fast_jit_enqueue_fn");
    RustcJitEnqueueOsrPtr enq_osr =
        (RustcJitEnqueueOsrPtr)dlsym(handle, "rustc_fast_jit_enqueue_osr");
    RustcJitShutdownFnPtr shut_fn =
        (RustcJitShutdownFnPtr)dlsym(handle, "rustc_fast_jit_engine_shutdown");

    if (!init_fn || !compile_fn || !osr_fn || !enq_fn || !enq_osr) {
        if (getenv("RUSTC_FAST_JIT_STATS")) {
            fprintf(stderr, "[rustc-fast-jit] missing engine symbols in %s\n", path);
        }
        pthread_mutex_lock(&g_mu);
        __atomic_store_n(&g_engine_ready, -1, __ATOMIC_RELEASE);
        pthread_mutex_unlock(&g_mu);
        return;
    }

    init_fn(__start_rustc_jit_mods, __stop_rustc_jit_mods);

    pthread_mutex_lock(&g_mu);
    g_compile_fn = compile_fn;
    g_osr_enter = osr_fn;
    g_enqueue_fn = enq_fn;
    g_enqueue_osr = enq_osr;
    g_shutdown_fn = shut_fn;
    __atomic_store_n(&g_engine_ready, 1, __ATOMIC_RELEASE);
    /* Flush any items queued while dlopen/init ran on the loader thread. */
    for (uint32_t i = 0; i < g_pending_len; ++i) {
        if (g_pending[i].is_osr) {
            enq_osr((RustcOsrLoopDesc *)g_pending[i].desc);
        } else {
            enq_fn((RustcJitFnDesc *)g_pending[i].desc);
        }
    }
    g_pending_len = 0;
    pthread_mutex_unlock(&g_mu);
}

static pthread_t g_loader_tid;
static int g_loader_spawned = 0;

static void wait_loader_at_exit(void) {
    if (g_loader_spawned) {
        pthread_join(g_loader_tid, NULL);
    }
    if (g_shutdown_fn) {
        g_shutdown_fn();
    }
}

static void *loader_thread_main(void *arg) {
    (void)arg;
    load_engine_sync();
    return NULL;
}

static void start_engine_once(void) {
    const char *disable = getenv("RUSTC_FAST_JIT_RUNTIME_DISABLE");
    if (disable && disable[0] == '1') {
        g_runtime_disabled = 1;
        __atomic_store_n(&g_engine_ready, -1, __ATOMIC_RELEASE);
        return;
    }
    const char *sync_env = getenv("RUSTC_FAST_JIT_SYNC");
    if (sync_env && sync_env[0] == '1') {
        g_sync_mode = 1;
        load_engine_sync();
        atexit(wait_loader_at_exit);
        return;
    }
    /* Async default: load libLLVM + init engine on a background thread so main never stalls! */
    if (pthread_create(&g_loader_tid, NULL, loader_thread_main, NULL) == 0) {
        g_loader_spawned = 1;
        atexit(wait_loader_at_exit);
    } else {
        load_engine_sync();
    }
}

void *__rustc_jit_compile_fn(RustcJitFnDesc *desc) {
    if (!desc)
        return NULL;

    void *fn = __atomic_load_n(&desc->compiled_fn, __ATOMIC_ACQUIRE);
    if (fn)
        return fn;

    int32_t st = __atomic_load_n(&desc->state, __ATOMIC_ACQUIRE);
    if (st == 3) {
        desc->counter = 0x3fffffff;
        return NULL;
    }

    pthread_once(&g_init_once, start_engine_once);
    if (g_runtime_disabled) {
        __atomic_store_n(&desc->state, 3, __ATOMIC_RELEASE);
        desc->counter = 0x3fffffff;
        return NULL;
    }

    if (g_sync_mode) {
        if (__atomic_load_n(&g_engine_ready, __ATOMIC_ACQUIRE) != 1) {
            desc->counter = 0x3fffffff;
            return NULL;
        }
        return g_compile_fn(desc);
    }

    /* Async mode: enqueue once without stalling the calling thread. */
    int32_t expected = 0;
    if (__atomic_compare_exchange_n(&desc->state, &expected, 1, 0,
                                    __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        int ready = __atomic_load_n(&g_engine_ready, __ATOMIC_ACQUIRE);
        if (ready == 1) {
            g_enqueue_fn(desc);
        } else if (ready == 0) {
            pthread_mutex_lock(&g_mu);
            if (__atomic_load_n(&g_engine_ready, __ATOMIC_ACQUIRE) == 1) {
                pthread_mutex_unlock(&g_mu);
                g_enqueue_fn(desc);
            } else if (__atomic_load_n(&g_engine_ready, __ATOMIC_ACQUIRE) == 0 &&
                       g_pending_len < PENDING_CAP) {
                g_pending[g_pending_len++] = (PendingItem){0, desc};
                pthread_mutex_unlock(&g_mu);
            } else {
                pthread_mutex_unlock(&g_mu);
                __atomic_store_n(&desc->state, 3, __ATOMIC_RELEASE);
            }
        } else {
            __atomic_store_n(&desc->state, 3, __ATOMIC_RELEASE);
        }
    }
    /* Keep Tier-0 running smoothly; compiled_fn check at entry will pick it up once ready. */
    desc->counter = 0x3fffffff;
    return NULL;
}

int32_t __rustc_osr_enter(RustcOsrLoopDesc *desc, void *osr_state) {
    if (!desc)
        return -1;

    /* Fast path: already compiled -> enter OSR code immediately! */
    void *fn = __atomic_load_n(&desc->compiled_fn, __ATOMIC_ACQUIRE);
    if (fn) {
        typedef int32_t (*OsrFnTy)(void *);
        return ((OsrFnTy)fn)(osr_state);
    }

    int32_t st = __atomic_load_n(&desc->state, __ATOMIC_ACQUIRE);
    if (st == 3) {
        desc->counter = 0x3fffffff;
        return -1;
    }

    pthread_once(&g_init_once, start_engine_once);
    if (g_runtime_disabled) {
        __atomic_store_n(&desc->state, 3, __ATOMIC_RELEASE);
        desc->counter = 0x3fffffff;
        return -1;
    }

    if (g_sync_mode) {
        if (__atomic_load_n(&g_engine_ready, __ATOMIC_ACQUIRE) != 1) {
            desc->counter = 0x3fffffff;
            return -1;
        }
        return g_osr_enter(desc, osr_state);
    }

    /* Async OSR: enqueue once and re-check every 10000 iterations until ready! */
    int32_t expected = 0;
    if (__atomic_compare_exchange_n(&desc->state, &expected, 1, 0,
                                    __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        int ready = __atomic_load_n(&g_engine_ready, __ATOMIC_ACQUIRE);
        if (ready == 1) {
            g_enqueue_osr(desc);
        } else if (ready == 0) {
            pthread_mutex_lock(&g_mu);
            if (__atomic_load_n(&g_engine_ready, __ATOMIC_ACQUIRE) == 1) {
                pthread_mutex_unlock(&g_mu);
                g_enqueue_osr(desc);
            } else if (__atomic_load_n(&g_engine_ready, __ATOMIC_ACQUIRE) == 0 &&
                       g_pending_len < PENDING_CAP) {
                g_pending[g_pending_len++] = (PendingItem){1, desc};
                pthread_mutex_unlock(&g_mu);
            } else {
                pthread_mutex_unlock(&g_mu);
                __atomic_store_n(&desc->state, 3, __ATOMIC_RELEASE);
            }
        } else {
            __atomic_store_n(&desc->state, 3, __ATOMIC_RELEASE);
        }
    }
    /* Re-poll in 10,000 iterations so OSR transitions mid-loop as soon as ready! */
    desc->counter = 10000;
    return -1;
}
