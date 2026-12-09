#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "rustc_fast_jit_abi.h"
#include "rustc_fast_lazy_jit_abi.h"

#include <dlfcn.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifdef __APPLE__
#include <mach-o/dyld.h>
#include <mach-o/loader.h>
#include <mach-o/nlist.h>
#else
#include <elf.h>
#include <link.h>
#endif

static int get_self_exe_path(char *out, size_t cap) {
#ifdef __APPLE__
    char raw[PATH_MAX];
    uint32_t sz = (uint32_t)sizeof(raw);
    if (_NSGetExecutablePath(raw, &sz) != 0) {
        return 0;
    }
    char resolved[PATH_MAX];
    const char *src = realpath(raw, resolved) ? resolved : raw;
    size_t len = strlen(src);
    if (len == 0 || len + 1 > cap) return 0;
    memcpy(out, src, len + 1);
    return 1;
#else
    ssize_t n = readlink("/proc/self/exe", out, cap - 1);
    if (n <= 0 || (size_t)n + 1 > cap) {
        return 0;
    }
    out[n] = '\0';
    return 1;
#endif
}

#ifndef __APPLE__
/* Tier-0 TPDE frames are unoptimized (no LLVM StackColoring), so threads requesting
 * tiny explicit stacks (e.g. 512 KiB sized for -O3) can overflow in Tier-0.
 * Linux demand-pages stacks so a 4 MiB virtual floor costs 0 extra physical RAM. */
int pthread_attr_setstacksize(pthread_attr_t *attr, size_t stacksize) {
    static int (*real_fn)(pthread_attr_t *, size_t) = NULL;
    if (!real_fn) {
        real_fn = (int (*)(pthread_attr_t *, size_t))dlsym(RTLD_NEXT, "pthread_attr_setstacksize");
    }
    const size_t min_tier0_stack = 4u * 1024u * 1024u;
    if (stacksize < min_tier0_stack) {
        stacksize = min_tier0_stack;
    }
    return real_fn(attr, stacksize);
}
#endif

void *__rustc_lazy_jit_host_dlsym(const char *name) {
    if (!name) return NULL;
    return dlsym(RTLD_DEFAULT, name);
}

/* ============================================================================
 * Native <exe>.jit.{so,dylib} warm-cache runtime hooks (ZERO libLLVM / LLJIT!)
 * ============================================================================ */

void *__rustc_jit_compile_fn(RustcJitFnDesc *desc) {
    if (!desc) return NULL;
    void *fn = __atomic_load_n(&desc->compiled_fn, __ATOMIC_ACQUIRE);
    if (fn) return fn;
    desc->counter = 0x3fffffff;
    __atomic_store_n(&desc->state, 3, __ATOMIC_RELEASE);
    return NULL;
}

int32_t __rustc_osr_enter(RustcOsrLoopDesc *desc, void *osr_state) {
    if (!desc) return -1;
    void *fn = __atomic_load_n(&desc->compiled_fn, __ATOMIC_ACQUIRE);
    if (fn) {
        return ((int32_t (*)(void *))fn)(osr_state);
    }
    desc->counter = 0x3fffffff;
    __atomic_store_n(&desc->state, 3, __ATOMIC_RELEASE);
    return -1;
}

static void *g_so_handle = NULL;
static const char *g_so_manifest_path = NULL;
static const char *g_so_driver_path = NULL;
static const char *g_so_rt_path = NULL;
static uint64_t g_so_lazy_count = 0;
static void **g_so_lazy_got = NULL;
static const char **g_so_lazy_names = NULL;
static volatile int g_so_exiting = 0;
static volatile int g_so_miss_inflight = 0;
static unsigned long long g_so_lazy_misses = 0;
static pthread_mutex_t g_so_miss_mu = PTHREAD_MUTEX_INITIALIZER;
static RustcLazyJitResolveSoMissFn g_so_resolve_miss_fn = NULL;
static char g_saved_rt_path[PATH_MAX] = {0};

static volatile int g_in_exit = 0;

static void shutdown_active_rt(void) {
    if (g_saved_rt_path[0]) {
        void *rt_h = dlopen(g_saved_rt_path, RTLD_LAZY | RTLD_NOLOAD);
        if (rt_h) {
            RustcLazyJitShutdownActiveFn shut =
                (RustcLazyJitShutdownActiveFn)dlsym(rt_h, "rustc_lazy_jit_rt_shutdown_active");
            if (shut) {
                shut();
            }
        }
    }
}

/* Intercept exit() so binaries calling std::process::exit() (e.g. comrak)
 * join Tier-1 worker threads and persist .jit.cache/.jit.{so,dylib} BEFORE libc
 * tears down lazily-registered libLLVM ManagedStatic atexit destructors, and
 * preserve the exact exit status when a lazy so-miss is in flight! */
void exit(int status) {
    static void (*real_exit)(int) = NULL;
    if (!real_exit) {
        real_exit = (void (*)(int))dlsym(RTLD_NEXT, "exit");
    }
    if (!__atomic_exchange_n(&g_in_exit, 1, __ATOMIC_ACQ_REL)) {
        __atomic_store_n(&g_so_exiting, 1, __ATOMIC_RELEASE);
        if (__atomic_load_n(&g_so_miss_inflight, __ATOMIC_ACQUIRE) > 0) {
            fflush(NULL);
            _exit(status);
        }
        shutdown_active_rt();
    }
    if (real_exit) {
        real_exit(status);
    }
    _exit(status);
}

#ifdef __APPLE__
/* Fallback atexit hook on macOS for foreign two-level-namespace dylibs that call
 * libSystem's exit() directly without passing through the main binary's exit()
 * interposer. Shares g_in_exit so it no-ops whenever exit() already ran, and never
 * calls _exit(0) (which would clobber a non-zero exit code). */
static void macos_shutdown_active_atexit(void) {
    if (__atomic_exchange_n(&g_in_exit, 1, __ATOMIC_ACQ_REL)) {
        return;
    }
    __atomic_store_n(&g_so_exiting, 1, __ATOMIC_RELEASE);
    /* Wait briefly for any in-flight so-miss resolver to observe g_so_exiting and finish;
     * if still in flight, skip teardown rather than clobbering the real exit status. */
    for (int i = 0; i < 2000 && __atomic_load_n(&g_so_miss_inflight, __ATOMIC_ACQUIRE) > 0; i++) {
        usleep(1000);
    }
    if (__atomic_load_n(&g_so_miss_inflight, __ATOMIC_ACQUIRE) > 0) {
        fflush(NULL);
        return;
    }
    shutdown_active_rt();
}

/* Re-register macos_shutdown_active_atexit AFTER dlopen()ing libLLVM, librustc_driver,
 * librustc_fast_lazy_jit_rt, or librustc_fast_jit_engine so LIFO atexit order runs our
 * shutdown hook BEFORE any lazily-registered LLVM/C++ static destructors. */
void __rustc_lazy_jit_macos_arm_atexit(void) {
    atexit(macos_shutdown_active_atexit);
}
#endif

static void preload_libllvm_global(const char *driver_path);

void *__rustc_lazy_jit_so_on_lazy_miss(uint64_t idx) {
    if (__atomic_load_n(&g_so_exiting, __ATOMIC_ACQUIRE)) {
        pthread_exit(NULL);
    }
    if (!g_so_lazy_got || !g_so_lazy_names || idx >= g_so_lazy_count) {
        fprintf(stderr, "[rustc-jit] FATAL: invalid .so lazy miss idx=%llu\n",
                (unsigned long long)idx);
        abort();
    }
    const char *sym_name = g_so_lazy_names[idx];
    if (!sym_name || !sym_name[0]) {
        fprintf(stderr, "[rustc-jit] FATAL: empty .so lazy miss name idx=%llu\n",
                (unsigned long long)idx);
        abort();
    }
    if (getenv("RUSTC_FAST_LAZY_JIT_STATS") && getenv("RUSTC_FAST_LAZY_JIT_STATS")[0] == '1') {
        fprintf(stderr, "[rustc-jit] so-cache lazy miss: %s\n", sym_name);
    }
    __atomic_fetch_add(&g_so_miss_inflight, 1, __ATOMIC_ACQ_REL);

    pthread_mutex_lock(&g_so_miss_mu);
    if (!g_so_resolve_miss_fn) {
        preload_libllvm_global(g_so_driver_path);
        void *rt_h = g_so_rt_path ? dlopen(g_so_rt_path, RTLD_LAZY | RTLD_LOCAL) : NULL;
        if (rt_h) {
#ifdef __APPLE__
            __rustc_lazy_jit_macos_arm_atexit();
#endif
            g_so_resolve_miss_fn =
                (RustcLazyJitResolveSoMissFn)dlsym(rt_h, "rustc_lazy_jit_rt_resolve_so_miss");
        }
    }
    RustcLazyJitResolveSoMissFn fn = g_so_resolve_miss_fn;
    pthread_mutex_unlock(&g_so_miss_mu);

    if (!fn) {
        __atomic_fetch_sub(&g_so_miss_inflight, 1, __ATOMIC_ACQ_REL);
        fprintf(stderr, "[rustc-jit] FATAL: failed to load rustc_lazy_jit_rt_resolve_so_miss for %s\n",
                sym_name);
        abort();
    }

    void *addr = fn(g_so_manifest_path, g_so_driver_path, g_so_handle, sym_name,
                    __rustc_lazy_jit_host_dlsym);
    __atomic_fetch_sub(&g_so_miss_inflight, 1, __ATOMIC_ACQ_REL);
    if (!addr) {
        if (__atomic_load_n(&g_so_exiting, __ATOMIC_ACQUIRE)) {
            pthread_exit(NULL);
        }
        fprintf(stderr, "[rustc-jit] FATAL: unresolved .so lazy symbol %s\n", sym_name);
        abort();
    }
    __atomic_store_n(&g_so_lazy_got[idx], addr, __ATOMIC_RELEASE);
    __atomic_fetch_add(&g_so_lazy_misses, 1, __ATOMIC_RELAXED);
    return addr;
}

#if defined(__x86_64__)
__asm__(
    ".text\n"
    ".globl __rustc_lazy_jit_so_lazy_trampoline\n"
    ".type __rustc_lazy_jit_so_lazy_trampoline, @function\n"
    "__rustc_lazy_jit_so_lazy_trampoline:\n"
    "  pushq %rdi\n"
    "  pushq %rsi\n"
    "  pushq %rdx\n"
    "  pushq %rcx\n"
    "  pushq %r8\n"
    "  pushq %r9\n"
    "  pushq %rax\n"
    "  pushq %r10\n"
    "  pushq %r11\n"
    "  subq $136, %rsp\n"
    "  movdqu %xmm0, 0(%rsp)\n"
    "  movdqu %xmm1, 16(%rsp)\n"
    "  movdqu %xmm2, 32(%rsp)\n"
    "  movdqu %xmm3, 48(%rsp)\n"
    "  movdqu %xmm4, 64(%rsp)\n"
    "  movdqu %xmm5, 80(%rsp)\n"
    "  movdqu %xmm6, 96(%rsp)\n"
    "  movdqu %xmm7, 112(%rsp)\n"
    "  movq 208(%rsp), %rdi\n"
    "  call __rustc_lazy_jit_so_on_lazy_miss@PLT\n"
    "  movq %rax, 208(%rsp)\n"
    "  movdqu 0(%rsp), %xmm0\n"
    "  movdqu 16(%rsp), %xmm1\n"
    "  movdqu 32(%rsp), %xmm2\n"
    "  movdqu 48(%rsp), %xmm3\n"
    "  movdqu 64(%rsp), %xmm4\n"
    "  movdqu 80(%rsp), %xmm5\n"
    "  movdqu 96(%rsp), %xmm6\n"
    "  movdqu 112(%rsp), %xmm7\n"
    "  addq $136, %rsp\n"
    "  popq %r11\n"
    "  popq %r10\n"
    "  popq %rax\n"
    "  popq %r9\n"
    "  popq %r8\n"
    "  popq %rcx\n"
    "  popq %rdx\n"
    "  popq %rsi\n"
    "  popq %rdi\n"
    "  ret\n"
    ".size __rustc_lazy_jit_so_lazy_trampoline, .-__rustc_lazy_jit_so_lazy_trampoline\n"
);
#elif defined(__aarch64__)
#ifdef __APPLE__
__asm__(
    ".text\n"
    ".globl ___rustc_lazy_jit_so_lazy_trampoline\n"
    ".p2align 4\n"
    "___rustc_lazy_jit_so_lazy_trampoline:\n"
    "  sub sp, sp, #272\n"
    "  stp x29, x30, [sp, #0]\n"
    "  mov x29, sp\n"
    "  stp x0,  x1,  [sp, #16]\n"
    "  stp x2,  x3,  [sp, #32]\n"
    "  stp x4,  x5,  [sp, #48]\n"
    "  stp x6,  x7,  [sp, #64]\n"
    "  stp x8,  x9,  [sp, #80]\n"
    "  stp x10, x11, [sp, #96]\n"
    "  stp x12, x13, [sp, #112]\n"
    "  stp x14, x15, [sp, #128]\n"
    "  stp q0,  q1,  [sp, #144]\n"
    "  stp q2,  q3,  [sp, #176]\n"
    "  stp q4,  q5,  [sp, #208]\n"
    "  stp q6,  q7,  [sp, #240]\n"
    "  mov x0, x16\n"
    "  bl ___rustc_lazy_jit_so_on_lazy_miss\n"
    "  mov x16, x0\n"
    "  ldp q6,  q7,  [sp, #240]\n"
    "  ldp q4,  q5,  [sp, #208]\n"
    "  ldp q2,  q3,  [sp, #176]\n"
    "  ldp q0,  q1,  [sp, #144]\n"
    "  ldp x14, x15, [sp, #128]\n"
    "  ldp x12, x13, [sp, #112]\n"
    "  ldp x10, x11, [sp, #96]\n"
    "  ldp x8,  x9,  [sp, #80]\n"
    "  ldp x6,  x7,  [sp, #64]\n"
    "  ldp x4,  x5,  [sp, #48]\n"
    "  ldp x2,  x3,  [sp, #32]\n"
    "  ldp x0,  x1,  [sp, #16]\n"
    "  ldp x29, x30, [sp, #0]\n"
    "  add sp, sp, #272\n"
    "  br x16\n"
);
#else
__asm__(
    ".text\n"
    ".globl __rustc_lazy_jit_so_lazy_trampoline\n"
    ".type __rustc_lazy_jit_so_lazy_trampoline, @function\n"
    ".p2align 4\n"
    "__rustc_lazy_jit_so_lazy_trampoline:\n"
    "  sub sp, sp, #272\n"
    "  stp x29, x30, [sp, #0]\n"
    "  mov x29, sp\n"
    "  stp x0,  x1,  [sp, #16]\n"
    "  stp x2,  x3,  [sp, #32]\n"
    "  stp x4,  x5,  [sp, #48]\n"
    "  stp x6,  x7,  [sp, #64]\n"
    "  stp x8,  x9,  [sp, #80]\n"
    "  stp x10, x11, [sp, #96]\n"
    "  stp x12, x13, [sp, #112]\n"
    "  stp x14, x15, [sp, #128]\n"
    "  stp q0,  q1,  [sp, #144]\n"
    "  stp q2,  q3,  [sp, #176]\n"
    "  stp q4,  q5,  [sp, #208]\n"
    "  stp q6,  q7,  [sp, #240]\n"
    "  mov x0, x16\n"
    "  bl __rustc_lazy_jit_so_on_lazy_miss\n"
    "  mov x16, x0\n"
    "  ldp q6,  q7,  [sp, #240]\n"
    "  ldp q4,  q5,  [sp, #208]\n"
    "  ldp q2,  q3,  [sp, #176]\n"
    "  ldp q0,  q1,  [sp, #144]\n"
    "  ldp x14, x15, [sp, #128]\n"
    "  ldp x12, x13, [sp, #112]\n"
    "  ldp x10, x11, [sp, #96]\n"
    "  ldp x8,  x9,  [sp, #80]\n"
    "  ldp x6,  x7,  [sp, #64]\n"
    "  ldp x4,  x5,  [sp, #48]\n"
    "  ldp x2,  x3,  [sp, #32]\n"
    "  ldp x0,  x1,  [sp, #16]\n"
    "  ldp x29, x30, [sp, #0]\n"
    "  add sp, sp, #272\n"
    "  br x16\n"
    ".size __rustc_lazy_jit_so_lazy_trampoline, .-__rustc_lazy_jit_so_lazy_trampoline\n"
);
#endif
#endif

static uint64_t fnv1a_str(const char *s) {
    uint64_t h = 14695981039346656037ULL;
    for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
        h ^= (uint64_t)*p;
        h *= 1099511628211ULL;
    }
    return h;
}

#ifdef __APPLE__
/* Pure-C Mach-O LC_SYMTAB resolver for hidden host exe symbols on macOS. */
static int resolve_so_exe_got(uint64_t count, void **got, const char **names) {
    if (count == 0) return 1;
    if (!got || !names) return 0;

    char exe_path[PATH_MAX];
    if (!get_self_exe_path(exe_path, sizeof(exe_path))) return 0;

    intptr_t slide = _dyld_get_image_vmaddr_slide(0);
    int fd = open(exe_path, O_RDONLY);
    if (fd < 0) return 0;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(struct mach_header_64)) {
        close(fd);
        return 0;
    }
    size_t fsz = (size_t)st.st_size;
    const uint8_t *base = (const uint8_t *)mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (base == MAP_FAILED) return 0;

    size_t cap = 16;
    while (cap < count * 2) cap <<= 1;
    size_t mask = cap - 1;
    int64_t *ht = (int64_t *)malloc(cap * sizeof(int64_t));
    if (!ht) {
        munmap((void *)base, fsz);
        return 0;
    }
    for (size_t i = 0; i < cap; ++i) ht[i] = -1;
    for (uint64_t i = 0; i < count; ++i) {
        got[i] = NULL;
        size_t pos = (size_t)(fnv1a_str(names[i]) & mask);
        while (ht[pos] != -1) pos = (pos + 1) & mask;
        ht[pos] = (int64_t)i;
    }

    uint64_t remaining = count;
    const struct mach_header_64 *mh = (const struct mach_header_64 *)base;
    if (mh->magic == MH_MAGIC_64) {
        size_t off = sizeof(struct mach_header_64);
        for (uint32_t ci = 0; ci < mh->ncmds && remaining > 0; ++ci) {
            if (off + sizeof(struct load_command) > fsz) break;
            const struct load_command *lc = (const struct load_command *)(base + off);
            if (lc->cmdsize < sizeof(struct load_command) || off + lc->cmdsize > fsz) break;
            if (lc->cmd == LC_SYMTAB && lc->cmdsize >= sizeof(struct symtab_command)) {
                const struct symtab_command *sc = (const struct symtab_command *)lc;
                if ((size_t)sc->symoff + (size_t)sc->nsyms * sizeof(struct nlist_64) <= fsz &&
                    (size_t)sc->stroff + (size_t)sc->strsize <= fsz) {
                    const struct nlist_64 *syms = (const struct nlist_64 *)(base + sc->symoff);
                    const char *strtab = (const char *)(base + sc->stroff);
                    for (uint32_t k = 0; k < sc->nsyms && remaining > 0; ++k) {
                        uint8_t stype = syms[k].n_type & N_TYPE;
                        if ((syms[k].n_type & N_STAB) != 0) continue;
                        if (stype != N_SECT || syms[k].n_value == 0) continue;
                        uint32_t strx = syms[k].n_un.n_strx;
                        if (strx == 0 || strx >= sc->strsize) continue;
                        const char *sn = strtab + strx;
                        if (sn[0] == '_') sn++;
                        size_t pos = (size_t)(fnv1a_str(sn) & mask);
                        while (ht[pos] != -1) {
                            int64_t idx = ht[pos];
                            if (strcmp(names[idx], sn) == 0) {
                                if (!got[idx]) {
                                    uintptr_t addr = (uintptr_t)((intptr_t)syms[k].n_value + slide);
                                    got[idx] = (void *)addr;
                                    --remaining;
                                }
                                break;
                            }
                            pos = (pos + 1) & mask;
                        }
                    }
                }
            }
            off += lc->cmdsize;
        }
    }

    free(ht);
    munmap((void *)base, fsz);
    return remaining == 0;
}
#else
static int find_exe_base_cb(struct dl_phdr_info *info, size_t size, void *data) {
    (void)size;
    if (!info->dlpi_name || info->dlpi_name[0] == '\0') {
        *(uintptr_t *)data = (uintptr_t)info->dlpi_addr;
        return 1;
    }
    return 0;
}

/* Pure-C <elf.h> /proc/self/exe .symtab resolver for hidden host exe symbols
 * (e.g. ring_core_* C/asm routines) — runs in <0.5ms with zero LLVM dependency. */
static int resolve_so_exe_got(uint64_t count, void **got, const char **names) {
    if (count == 0) return 1;
    if (!got || !names) return 0;

    uintptr_t exe_base = 0;
    dl_iterate_phdr(find_exe_base_cb, &exe_base);

    int fd = open("/proc/self/exe", O_RDONLY);
    if (fd < 0) return 0;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(Elf64_Ehdr)) {
        close(fd);
        return 0;
    }
    size_t fsz = (size_t)st.st_size;
    const uint8_t *base = (const uint8_t *)mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (base == MAP_FAILED) return 0;

    size_t cap = 16;
    while (cap < count * 2) cap <<= 1;
    size_t mask = cap - 1;
    int64_t *ht = (int64_t *)malloc(cap * sizeof(int64_t));
    if (!ht) {
        munmap((void *)base, fsz);
        return 0;
    }
    for (size_t i = 0; i < cap; ++i) ht[i] = -1;
    for (uint64_t i = 0; i < count; ++i) {
        got[i] = NULL;
        size_t pos = (size_t)(fnv1a_str(names[i]) & mask);
        while (ht[pos] != -1) pos = (pos + 1) & mask;
        ht[pos] = (int64_t)i;
    }

    uint64_t remaining = count;
    const Elf64_Ehdr *eh = (const Elf64_Ehdr *)base;
    if (memcmp(eh->e_ident, ELFMAG, SELFMAG) == 0 && eh->e_ident[EI_CLASS] == ELFCLASS64 &&
        eh->e_shoff > 0 && eh->e_shoff + (size_t)eh->e_shnum * eh->e_shentsize <= fsz) {
        const Elf64_Shdr *shdrs = (const Elf64_Shdr *)(base + eh->e_shoff);
        for (uint16_t si = 0; si < eh->e_shnum && remaining > 0; ++si) {
            if (shdrs[si].sh_type != SHT_SYMTAB) continue;
            uint32_t str_idx = shdrs[si].sh_link;
            if (str_idx >= eh->e_shnum) continue;
            if (shdrs[si].sh_offset + shdrs[si].sh_size > fsz) continue;
            if (shdrs[str_idx].sh_offset + shdrs[str_idx].sh_size > fsz) continue;

            const Elf64_Sym *syms = (const Elf64_Sym *)(base + shdrs[si].sh_offset);
            size_t nsyms = shdrs[si].sh_size / sizeof(Elf64_Sym);
            const char *strtab = (const char *)(base + shdrs[str_idx].sh_offset);
            size_t strsz = shdrs[str_idx].sh_size;

            for (size_t k = 0; k < nsyms && remaining > 0; ++k) {
                if (syms[k].st_shndx == SHN_UNDEF || syms[k].st_value == 0) continue;
                if (ELF64_ST_TYPE(syms[k].st_info) == STT_TLS) continue;
                if (syms[k].st_name == 0 || syms[k].st_name >= strsz) continue;
                const char *sn = strtab + syms[k].st_name;
                size_t pos = (size_t)(fnv1a_str(sn) & mask);
                while (ht[pos] != -1) {
                    int64_t idx = ht[pos];
                    if (strcmp(names[idx], sn) == 0) {
                        if (!got[idx]) {
                            uintptr_t addr = (syms[k].st_shndx == SHN_ABS)
                                                 ? (uintptr_t)syms[k].st_value
                                                 : (exe_base + (uintptr_t)syms[k].st_value);
                            got[idx] = (void *)addr;
                            --remaining;
                        }
                        break;
                    }
                    pos = (pos + 1) & mask;
                }
            }
        }
    }

    free(ht);
    munmap((void *)base, fsz);
    return remaining == 0;
}
#endif

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static int try_run_native_so(const char *cache_path,
                             const char *manifest_path,
                             const char *driver_path,
                             const char *rt_path,
                             int argc,
                             char **argv,
                             int *out_rc) {
    const char *no_so = getenv("RUSTC_FAST_LAZY_JIT_NO_SO");
    if (no_so && no_so[0] == '1') return 0;

    char base_path[PATH_MAX];
    size_t clen = strlen(cache_path);
    const char *suffix = ".jit.cache";
    size_t slen = strlen(suffix);
    if (clen >= sizeof(base_path)) return 0;
    memcpy(base_path, cache_path, clen + 1);
    if (clen > slen && strcmp(base_path + clen - slen, suffix) == 0) {
        base_path[clen - slen] = '\0';
    }

    char so_path[PATH_MAX];
    char meta_path[PATH_MAX];
#ifdef __APPLE__
    const char *so_ext = ".jit.dylib";
    const char *meta_ext = ".jit.dylib.meta";
#else
    const char *so_ext = ".jit.so";
    const char *meta_ext = ".jit.so.meta";
#endif
    if (snprintf(so_path, sizeof(so_path), "%s%s", base_path, so_ext) >= (int)sizeof(so_path) ||
        snprintf(meta_path, sizeof(meta_path), "%s%s", base_path, meta_ext) >= (int)sizeof(meta_path)) {
        return 0;
    }

    char exe_path[PATH_MAX];
    if (!get_self_exe_path(exe_path, sizeof(exe_path))) return 0;

    struct stat exe_st, so_st;
    if (stat(exe_path, &exe_st) != 0 || stat(so_path, &so_st) != 0 || so_st.st_size < 64) {
        return 0;
    }

    FILE *mf = fopen(meta_path, "rb");
    if (!mf) return 0;
    char magic[32] = {0};
    long long m_mtime = 0, m_size = 0;
    unsigned m_sigpipe = 0;
    char start_sym[1024] = {0};
    char main_sym[1024] = {0};
    int ok_meta = (fscanf(mf, "%31s\n%lld\n%lld\n%u\n%1023s\n%1023s",
                          magic, &m_mtime, &m_size, &m_sigpipe, start_sym, main_sym) == 6);
    fclose(mf);
    if (!ok_meta || strcmp(magic, "RJVS0001") != 0 ||
        m_mtime != (long long)exe_st.st_mtime || m_size != (long long)exe_st.st_size) {
        return 0;
    }

    int stats = (getenv("RUSTC_FAST_LAZY_JIT_STATS") && getenv("RUSTC_FAST_LAZY_JIT_STATS")[0] == '1');
    double t0 = stats ? now_ms() : 0.0;

#ifndef __APPLE__
    /* Ensure libm (round, floor, sin, etc.) is globally available for <exe>.jit.so
     * even though libLLVM.so is NOT loaded on the fast native .so path. */
    dlopen("libm.so.6", RTLD_LAZY | RTLD_GLOBAL);
#endif

    void *so_h = dlopen(so_path, RTLD_LAZY | RTLD_LOCAL);
    if (!so_h) {
        if (stats) {
            fprintf(stderr, "[rustc-jit] so-cache dlopen(%s) failed: %s\n", so_path, dlerror());
        }
        return 0;
    }

    uint64_t *exe_cnt_p = (uint64_t *)dlsym(so_h, "__rljit_so_exe_count");
    void **exe_got = (void **)dlsym(so_h, "__rljit_so_exe_got");
    const char **exe_names = (const char **)dlsym(so_h, "__rljit_so_exe_names");
    if (exe_cnt_p && *exe_cnt_p > 0) {
        if (!resolve_so_exe_got(*exe_cnt_p, exe_got, exe_names)) {
            if (stats) {
                fprintf(stderr, "[rustc-jit] so-cache exe_got resolution failed\n");
            }
            dlclose(so_h);
            return 0;
        }
    }

    uint64_t *lazy_cnt_p = (uint64_t *)dlsym(so_h, "__rljit_so_lazy_count");
    void **lazy_got = (void **)dlsym(so_h, "__rljit_so_lazy_got");
    const char **lazy_names = (const char **)dlsym(so_h, "__rljit_so_lazy_names");

    g_so_handle = so_h;
    g_so_manifest_path = manifest_path;
    g_so_driver_path = driver_path;
    g_so_rt_path = rt_path;
    g_so_lazy_count = lazy_cnt_p ? *lazy_cnt_p : 0;
    g_so_lazy_got = lazy_got;
    g_so_lazy_names = lazy_names;

    void **start_ptr_p = (void **)dlsym(so_h, "__rljit_so_start_ptr");
    void **main_ptr_p = (void **)dlsym(so_h, "__rljit_so_main_ptr");
    void *start_addr = (start_ptr_p && *start_ptr_p) ? *start_ptr_p : dlsym(so_h, start_sym);
    void *main_addr = (main_ptr_p && *main_ptr_p) ? *main_ptr_p : dlsym(so_h, main_sym);
    if (!start_addr || !main_addr) {
        if (stats) {
            fprintf(stderr, "[rustc-jit] so-cache missing start/main ptrs\n");
        }
        dlclose(so_h);
        return 0;
    }

    double t1 = stats ? now_ms() : 0.0;
    typedef intptr_t (*LangStartFn)(const void *, intptr_t, const uint8_t *const *, uint8_t);
    intptr_t rc = ((LangStartFn)start_addr)(
        main_addr,
        (intptr_t)argc,
        (const uint8_t *const *)argv,
        (uint8_t)m_sigpipe);
    __atomic_store_n(&g_so_exiting, 1, __ATOMIC_RELEASE);
    double t2 = stats ? now_ms() : 0.0;

    if (stats) {
        fprintf(stderr,
                "[rustc-jit] so_cache_hit=true dlopen=%.2fms main_exec=%.2fms lazy_misses=%llu\n",
                t1 - t0, t2 - t1,
                __atomic_load_n(&g_so_lazy_misses, __ATOMIC_RELAXED));
    }

    if (__atomic_load_n(&g_so_miss_inflight, __ATOMIC_ACQUIRE) > 0) {
        fflush(NULL);
        _exit((int)rc);
    }

    *out_rc = (int)rc;
    return 1;
}

static char *extract_json_string(const char *json, const char *key) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return NULL;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == ':') p++;
    if (*p != '"') return NULL;
    p++;
    const char *start = p;
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) p += 2;
        else p++;
    }
    size_t len = (size_t)(p - start);
    char *out = (char *)malloc(len + 1);
    if (!out) return NULL;
    size_t j = 0;
    for (size_t i = 0; i < len; i++) {
        if (start[i] == '\\' && i + 1 < len) {
            i++;
            out[j++] = start[i];
        } else {
            out[j++] = start[i];
        }
    }
    out[j] = '\0';
    return out;
}

static int get_cache_path(char *out, size_t cap) {
    const char *env_p = getenv("RUSTC_FAST_LAZY_JIT_CACHE");
    if (env_p && env_p[0]) {
        snprintf(out, cap, "%s", env_p);
        return 1;
    }
    char exe_path[PATH_MAX];
    if (!get_self_exe_path(exe_path, sizeof(exe_path))) {
        return 0;
    }
    if (strlen(exe_path) + 16 >= cap) {
        return 0;
    }
    snprintf(out, cap, "%s.jit.cache", exe_path);
    return 1;
}

static void preload_libllvm_global(const char *driver_path) {
    if (!driver_path) return;
    const char *slash = strrchr(driver_path, '/');
    if (!slash) return;
    size_t dir_len = (size_t)(slash - driver_path);
    char llvm_path[PATH_MAX];
    if (dir_len + 40 < sizeof(llvm_path)) {
        memcpy(llvm_path, driver_path, dir_len);
#ifdef __APPLE__
        snprintf(llvm_path + dir_len, sizeof(llvm_path) - dir_len, "/libLLVM.dylib");
#else
        snprintf(llvm_path + dir_len, sizeof(llvm_path) - dir_len,
                 "/libLLVM.so.23.1-rust-dev");
#endif
        dlopen(llvm_path, RTLD_LAZY | RTLD_GLOBAL);
    }
}

int __rustc_lazy_jit_entry(int argc, char **argv, const char *manifest_path) {
#ifndef __APPLE__
    /* Ensure glibc reserves enough static TLS surplus if librustc_driver.so is ever
     * dlopen'd (either on cold run or lazily on a warm-run cache miss). */
    if (!getenv("RUSTC_LAZY_JIT_TLS_REEXEC")) {
        const char *old_tunables = getenv("GLIBC_TUNABLES");
        if (!old_tunables || !strstr(old_tunables, "optional_static_tls")) {
            setenv("RUSTC_LAZY_JIT_TLS_REEXEC", "1", 1);
            if (old_tunables && old_tunables[0]) {
                char buf[512];
                snprintf(buf, sizeof(buf), "%s:glibc.rtld.optional_static_tls=0x100000",
                         old_tunables);
                setenv("GLIBC_TUNABLES", buf, 1);
            } else {
                setenv("GLIBC_TUNABLES", "glibc.rtld.optional_static_tls=0x100000", 1);
            }
            execv("/proc/self/exe", argv);
        }
    }
#endif

    const char *driver_path = getenv("RUSTC_FAST_DRIVER_SO");
    char *owned_driver = NULL;
    char *owned_rt = NULL;

    FILE *f = fopen(manifest_path, "rb");
    if (f) {
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (sz > 0 && sz <= 64 * 1024 * 1024) {
            char *buf = (char *)malloc((size_t)sz + 1);
            if (buf) {
                size_t n = fread(buf, 1, (size_t)sz, f);
                buf[n] = '\0';
                if (!driver_path || !driver_path[0]) {
                    owned_driver = extract_json_string(buf, "driver_so");
                    driver_path = owned_driver;
                }
                owned_rt = extract_json_string(buf, "rt_so");
                if (owned_rt && owned_rt[0]) {
                    snprintf(g_saved_rt_path, sizeof(g_saved_rt_path), "%s", owned_rt);
#ifdef __APPLE__
                    /* Early fallback registration covering the window before the first
                     * lazy so-miss dlopen; later __rustc_lazy_jit_macos_arm_atexit()
                     * re-arms still run first (LIFO), and g_in_exit prevents duplicates. */
                    __rustc_lazy_jit_macos_arm_atexit();
#endif
                }
                free(buf);
            }
        }
        fclose(f);
    }

    if (!driver_path || !driver_path[0]) {
        fprintf(stderr, "[rustc-jit] missing driver_so in manifest %s\n", manifest_path);
        free(owned_driver);
        free(owned_rt);
        return 101;
    }

    /* Ultra-Fast Warm Path: dlopen(<exe>.jit.{so,dylib}) directly with ZERO libLLVM / LLJIT! */
    const char *no_cache = getenv("RUSTC_FAST_LAZY_JIT_NO_CACHE");
    char cache_path[PATH_MAX];
    int has_cache_path = get_cache_path(cache_path, sizeof(cache_path));
    if ((!no_cache || no_cache[0] != '1') && has_cache_path) {
        int so_rc = 0;
        if (try_run_native_so(cache_path, manifest_path, driver_path, owned_rt,
                              argc, argv, &so_rc)) {
            free(owned_driver);
            free(owned_rt);
            return so_rc;
        }
    }

    preload_libllvm_global(driver_path);

    /* Fallback Warm Path: if valid <exe>.jit.cache exists, run via librustc_fast_lazy_jit_rt
     * WITHOUT loading librustc_driver at all! */
    if ((!no_cache || no_cache[0] != '1') && owned_rt && owned_rt[0] && has_cache_path) {
        struct stat cst;
        if (stat(cache_path, &cst) == 0 && cst.st_size > 32) {
            void *rt_handle = dlopen(owned_rt, RTLD_LAZY | RTLD_LOCAL);
            if (rt_handle) {
#ifdef __APPLE__
                __rustc_lazy_jit_macos_arm_atexit();
#endif
                RustcLazyJitRunCachedFn run_cached =
                    (RustcLazyJitRunCachedFn)dlsym(rt_handle, "rustc_lazy_jit_rt_run_cached");
                if (run_cached) {
                    int rc = run_cached(cache_path, manifest_path, driver_path, argc, argv,
                                        __rustc_lazy_jit_host_dlsym);
                    if (rc != -2) {
                        free(owned_driver);
                        free(owned_rt);
                        return rc;
                    }
                }
            }
        }
    }

    /* Cold Path: load librustc_driver with RTLD_LOCAL so its std/allocator stay isolated
     * from the target binary's global symbol namespace. */
    void *handle = dlopen(driver_path, RTLD_LAZY | RTLD_LOCAL);
    if (!handle) {
        const char *err = dlerror();
#ifndef __APPLE__
        if (err && strstr(err, "static TLS") && !getenv("RUSTC_LAZY_JIT_TLS_REEXEC")) {
            setenv("RUSTC_LAZY_JIT_TLS_REEXEC", "1", 1);
            const char *old_tunables = getenv("GLIBC_TUNABLES");
            if (old_tunables && old_tunables[0]) {
                char buf[512];
                snprintf(buf, sizeof(buf), "%s:glibc.rtld.optional_static_tls=0x100000",
                         old_tunables);
                setenv("GLIBC_TUNABLES", buf, 1);
            } else {
                setenv("GLIBC_TUNABLES", "glibc.rtld.optional_static_tls=0x100000", 1);
            }
            execv("/proc/self/exe", argv);
        }
#endif
        fprintf(stderr, "[rustc-jit] dlopen(%s) failed: %s\n", driver_path, err ? err : "unknown");
        free(owned_driver);
        free(owned_rt);
        return 101;
    }
#ifdef __APPLE__
    __rustc_lazy_jit_macos_arm_atexit();
#endif

    RustcLazyJitRunMainFn run_main =
        (RustcLazyJitRunMainFn)dlsym(handle, "rustc_fast_lazy_jit_run_main");
    if (!run_main) {
        fprintf(stderr, "[rustc-jit] dlsym(rustc_fast_lazy_jit_run_main) failed: %s\n", dlerror());
        free(owned_driver);
        free(owned_rt);
        return 101;
    }

    int rc = run_main(manifest_path, argc, argv, __rustc_lazy_jit_host_dlsym);
    free(owned_driver);
    free(owned_rt);
    return rc;
}

extern const char __rustc_lazy_jit_manifest_path[];

int main(int argc, char **argv) {
    return __rustc_lazy_jit_entry(argc, argv, __rustc_lazy_jit_manifest_path);
}
