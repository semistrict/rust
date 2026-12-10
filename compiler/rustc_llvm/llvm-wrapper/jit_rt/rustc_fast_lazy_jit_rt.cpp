#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "rustc_fast_lazy_jit_abi.h"
#include "rustc_fast_jit_abi.h"

#include "llvm/ExecutionEngine/JITLink/JITLink.h"
#include "llvm/ExecutionEngine/Orc/Core.h"
#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/ExecutionEngine/Orc/ObjectLinkingLayer.h"
#include "llvm/Object/ELFObjectFile.h"
#include "llvm/Object/ObjectFile.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/TargetSelect.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits.h>
#ifdef __APPLE__
#include <libkern/OSCacheControl.h>
#include <mach-o/dyld.h>
#include <mach-o/loader.h>
#include <mach-o/nlist.h>
#include <pthread.h>
#else
#include <link.h>
#endif
#include <memory>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace llvm;
using namespace llvm::orc;

#ifndef STT_NOTYPE
#define STT_NOTYPE llvm::ELF::STT_NOTYPE
#define STT_FUNC llvm::ELF::STT_FUNC
#define STT_TLS llvm::ELF::STT_TLS
#define STT_GNU_IFUNC llvm::ELF::STT_GNU_IFUNC
#define STB_LOCAL llvm::ELF::STB_LOCAL
#endif

namespace {

static bool get_self_exe_path(char *Out, size_t Cap) {
#ifdef __APPLE__
    char Raw[PATH_MAX];
    uint32_t Sz = static_cast<uint32_t>(sizeof(Raw));
    if (_NSGetExecutablePath(Raw, &Sz) != 0) return false;
    char Resolved[PATH_MAX];
    const char *Src = realpath(Raw, Resolved) ? Resolved : Raw;
    size_t Len = std::strlen(Src);
    if (Len == 0 || Len + 1 > Cap) return false;
    std::memcpy(Out, Src, Len + 1);
    return true;
#else
    ssize_t N = readlink("/proc/self/exe", Out, Cap - 1);
    if (N <= 0 || static_cast<size_t>(N) + 1 > Cap) return false;
    Out[N] = '\0';
    return true;
#endif
}

static inline StringRef strip_macho_prefix(StringRef S) {
#ifdef __APPLE__
    if (S.size() > 1 && S[0] == '_') return S.drop_front(1);
#endif
    return S;
}

#if defined(__aarch64__)
constexpr uint32_t MAX_STUBS = 131072;
constexpr size_t STUB_STRIDE = 32;
constexpr size_t REGION_BYTES = static_cast<size_t>(MAX_STUBS) * STUB_STRIDE; /* 4 MiB each */
constexpr size_t GOT_BYTES = static_cast<size_t>(MAX_STUBS) * sizeof(void *); /* 1 MiB */
constexpr uint32_t CHUNK_STUBS = 1024; /* 32 KiB chunks initialized lazily */

struct StubTable {
    uint8_t *CodeBase = nullptr;
    uint8_t *Stubs = nullptr;
    uint8_t *SlowThunks = nullptr;
    void **Got = nullptr;
    uint32_t NextId = 0;
    uint32_t PreparedChunks = 0;
    std::mutex Mu;

    bool init() {
#ifdef __APPLE__
        void *CodeMem = mmap(nullptr, 2 * REGION_BYTES, PROT_READ | PROT_WRITE | PROT_EXEC,
                             MAP_PRIVATE | MAP_ANON | MAP_JIT, -1, 0);
#else
        void *CodeMem = mmap(nullptr, 2 * REGION_BYTES, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
#endif
        if (CodeMem == MAP_FAILED) return false;
        void *GotMem = mmap(nullptr, GOT_BYTES, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANON, -1, 0);
        if (GotMem == MAP_FAILED) {
            munmap(CodeMem, 2 * REGION_BYTES);
            return false;
        }
        CodeBase = static_cast<uint8_t *>(CodeMem);
        Stubs = CodeBase;
        SlowThunks = CodeBase + REGION_BYTES;
        Got = static_cast<void **>(GotMem);
        return true;
    }

    ~StubTable() {
        if (CodeBase) munmap(CodeBase, 2 * REGION_BYTES);
        if (Got) munmap(Got, GOT_BYTES);
    }

    bool ensureChunk(uint32_t Id) {
        uint32_t ChunkIdx = Id / CHUNK_STUBS;
        while (PreparedChunks <= ChunkIdx) {
            uint32_t Start = PreparedChunks * CHUNK_STUBS;
            uint32_t End = Start + CHUNK_STUBS;
            size_t ByteOff = static_cast<size_t>(Start) * STUB_STRIDE;
            size_t ByteLen = static_cast<size_t>(CHUNK_STUBS) * STUB_STRIDE;

#ifdef __APPLE__
            pthread_jit_write_protect_np(0);
#else
            if (mprotect(Stubs + ByteOff, ByteLen, PROT_READ | PROT_WRITE) != 0) return false;
            if (mprotect(SlowThunks + ByteOff, ByteLen, PROT_READ | PROT_WRITE) != 0) return false;
#endif

            uint64_t CommonAddr =
                reinterpret_cast<uint64_t>(&rustc_lazy_jit_lazy_trampoline_common);
            for (uint32_t i = Start; i < End; ++i) {
                uint8_t *S = Stubs + static_cast<size_t>(i) * STUB_STRIDE;
                uint32_t *SI = reinterpret_cast<uint32_t *>(S);
                uint64_t GotSlotAddr = reinterpret_cast<uint64_t>(&Got[i]);
                /* ldr x16, #16; ldr x16, [x16]; br x16; nop; .quad &Got[i] */
                SI[0] = 0x58000090u;
                SI[1] = 0xF9400210u;
                SI[2] = 0xD61F0200u;
                SI[3] = 0xD503201Fu;
                std::memcpy(S + 16, &GotSlotAddr, 8);
                std::memset(S + 24, 0, 8);

                uint8_t *T = SlowThunks + static_cast<size_t>(i) * STUB_STRIDE;
                uint32_t *TI = reinterpret_cast<uint32_t *>(T);
                /* adr x16, #0; ldr x17, #12; br x17; nop; .quad &common */
                TI[0] = 0x10000010u;
                TI[1] = 0x58000071u;
                TI[2] = 0xD61F0220u;
                TI[3] = 0xD503201Fu;
                std::memcpy(T + 16, &CommonAddr, 8);
                std::memset(T + 24, 0, 8);

                __atomic_store_n(&Got[i], static_cast<void *>(T), __ATOMIC_RELAXED);
            }

#ifdef __APPLE__
            pthread_jit_write_protect_np(1);
            sys_icache_invalidate(Stubs + ByteOff, ByteLen);
            sys_icache_invalidate(SlowThunks + ByteOff, ByteLen);
#else
            if (mprotect(Stubs + ByteOff, ByteLen, PROT_READ | PROT_EXEC) != 0) return false;
            if (mprotect(SlowThunks + ByteOff, ByteLen, PROT_READ | PROT_EXEC) != 0) return false;
            __builtin___clear_cache(reinterpret_cast<char *>(Stubs + ByteOff),
                                    reinterpret_cast<char *>(Stubs + ByteOff + ByteLen));
            __builtin___clear_cache(reinterpret_cast<char *>(SlowThunks + ByteOff),
                                    reinterpret_cast<char *>(SlowThunks + ByteOff + ByteLen));
#endif
            PreparedChunks++;
        }
        return true;
    }

    void *stubAddr(uint32_t Id) const {
        return static_cast<void *>(Stubs + static_cast<size_t>(Id) * STUB_STRIDE);
    }

    void *allocStub(uint32_t *OutId) {
        std::lock_guard<std::mutex> Lock(Mu);
        if (NextId >= MAX_STUBS) return nullptr;
        uint32_t Id = NextId++;
        if (!ensureChunk(Id)) return nullptr;
        *OutId = Id;
        return stubAddr(Id);
    }

    void patch(uint32_t Id, void *Addr) {
        if (Id < MAX_STUBS && Addr) {
            __atomic_store_n(&Got[Id], Addr, __ATOMIC_RELEASE);
        }
    }

    void *loadGot(uint32_t Id) {
        if (Id >= MAX_STUBS) return nullptr;
        return __atomic_load_n(&Got[Id], __ATOMIC_ACQUIRE);
    }

    bool isSlowThunk(uint32_t Id, void *Ptr) const {
        return Ptr == static_cast<const void *>(SlowThunks + static_cast<size_t>(Id) * STUB_STRIDE);
    }

    bool decodeRetAddr(uintptr_t RetAddr, uint32_t *OutId) const {
        uintptr_t TBase = reinterpret_cast<uintptr_t>(SlowThunks);
        if (RetAddr < TBase || RetAddr >= TBase + REGION_BYTES) return false;
        uintptr_t Off = RetAddr - TBase;
        if ((Off & (STUB_STRIDE - 1)) != 0) return false;
        *OutId = static_cast<uint32_t>(Off / STUB_STRIDE);
        return true;
    }
};
#else
/*
 * Contiguous 6 MiB W^X lazy trampoline slab (demand-paged by Linux):
 *   [0 .. 2 MiB)    : RX Stub Table       (262,144 x 8B: `jmp [rip + disp32]`)
 *   [2 .. 4 MiB)    : RX Slow-Thunk Table (262,144 x 8B: `call [rip + disp32]`)
 *   [4 .. 6 MiB)    : RW GOT Table        (262,144 x 8B atomic void*)
 *   [6 MiB .. +4KB) : RW Meta Page        (holds common trampoline fn ptr)
 */
constexpr uint32_t MAX_STUBS = 262144;
constexpr size_t STUB_STRIDE = 8;
constexpr size_t REGION_BYTES = 2 * 1024 * 1024;
constexpr size_t TOTAL_MMAP_BYTES = 3 * REGION_BYTES + 4096;
constexpr uint32_t CHUNK_STUBS = 4096; /* 32 KiB chunks initialized lazily */

struct StubTable {
    uint8_t *Base = nullptr;
    uint8_t *Stubs = nullptr;
    uint8_t *SlowThunks = nullptr;
    void **Got = nullptr;
    void **CommonPtrSlot = nullptr;
    uint32_t NextId = 0;
    uint32_t PreparedChunks = 0;
    std::mutex Mu;

    bool init() {
        void *Mem = mmap(nullptr, TOTAL_MMAP_BYTES, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (Mem == MAP_FAILED) {
            return false;
        }
        Base = static_cast<uint8_t *>(Mem);
        Stubs = Base;
        SlowThunks = Base + REGION_BYTES;
        Got = reinterpret_cast<void **>(Base + 2 * REGION_BYTES);
        CommonPtrSlot = reinterpret_cast<void **>(Base + 3 * REGION_BYTES);
        *CommonPtrSlot = reinterpret_cast<void *>(&rustc_lazy_jit_lazy_trampoline_common);
        return true;
    }

    ~StubTable() {
        if (Base) {
            munmap(Base, TOTAL_MMAP_BYTES);
        }
    }

    bool ensureChunk(uint32_t Id) {
        uint32_t ChunkIdx = Id / CHUNK_STUBS;
        while (PreparedChunks <= ChunkIdx) {
            uint32_t Start = PreparedChunks * CHUNK_STUBS;
            uint32_t End = Start + CHUNK_STUBS;
            size_t ByteOff = static_cast<size_t>(Start) * 8;
            size_t ByteLen = static_cast<size_t>(CHUNK_STUBS) * 8;

            if (mprotect(Stubs + ByteOff, ByteLen, PROT_READ | PROT_WRITE) != 0)
                return false;
            if (mprotect(SlowThunks + ByteOff, ByteLen, PROT_READ | PROT_WRITE) != 0)
                return false;

            for (uint32_t i = Start; i < End; ++i) {
                uint8_t *S = Stubs + static_cast<size_t>(i) * 8;
                int32_t StubDisp = static_cast<int32_t>(2 * REGION_BYTES - 6);
                S[0] = 0xFF;
                S[1] = 0x25;
                std::memcpy(S + 2, &StubDisp, 4);
                S[6] = 0x90;
                S[7] = 0x90;

                uint8_t *T = SlowThunks + static_cast<size_t>(i) * 8;
                intptr_t TargetAddr = reinterpret_cast<intptr_t>(CommonPtrSlot);
                intptr_t NextRip = reinterpret_cast<intptr_t>(T + 6);
                int32_t ThunkDisp = static_cast<int32_t>(TargetAddr - NextRip);
                T[0] = 0xFF;
                T[1] = 0x15;
                std::memcpy(T + 2, &ThunkDisp, 4);
                T[6] = 0x90;
                T[7] = 0x90;

                __atomic_store_n(&Got[i], static_cast<void *>(T), __ATOMIC_RELAXED);
            }

            if (mprotect(Stubs + ByteOff, ByteLen, PROT_READ | PROT_EXEC) != 0)
                return false;
            if (mprotect(SlowThunks + ByteOff, ByteLen, PROT_READ | PROT_EXEC) != 0)
                return false;
            PreparedChunks++;
        }
        return true;
    }

    void *stubAddr(uint32_t Id) const {
        return static_cast<void *>(Stubs + static_cast<size_t>(Id) * 8);
    }

    void *allocStub(uint32_t *OutId) {
        std::lock_guard<std::mutex> Lock(Mu);
        if (NextId >= MAX_STUBS)
            return nullptr;
        uint32_t Id = NextId++;
        if (!ensureChunk(Id))
            return nullptr;
        *OutId = Id;
        return stubAddr(Id);
    }

    void patch(uint32_t Id, void *Addr) {
        if (Id < MAX_STUBS && Addr) {
            __atomic_store_n(&Got[Id], Addr, __ATOMIC_RELEASE);
        }
    }

    void *loadGot(uint32_t Id) {
        if (Id >= MAX_STUBS)
            return nullptr;
        return __atomic_load_n(&Got[Id], __ATOMIC_ACQUIRE);
    }

    bool isSlowThunk(uint32_t Id, void *Ptr) const {
        return Ptr == static_cast<const void *>(SlowThunks + static_cast<size_t>(Id) * 8);
    }

    bool decodeRetAddr(uintptr_t RetAddr, uint32_t *OutId) const {
        uintptr_t TBase = reinterpret_cast<uintptr_t>(SlowThunks);
        if (RetAddr < TBase + 6 || RetAddr >= TBase + REGION_BYTES + 6)
            return false;
        uintptr_t Off = RetAddr - 6 - TBase;
        if ((Off & 7) != 0)
            return false;
        *OutId = static_cast<uint32_t>(Off / 8);
        return true;
    }
};
#endif

struct RecordedObj {
    std::string Name;
    std::vector<uint8_t> Bytes;
};

struct RecordedTier1Obj {
    uint8_t IsOsr = 0;
    uint32_t HeaderBBIdx = 0;
    std::string FnName;
    std::string EntryName;
    std::vector<uint8_t> Bytes;
};

struct CacheHeader {
    char Magic[8];
    int64_t ExeMtimeSec;
    int64_t ExeSize;
    uint8_t Sigpipe;
    uint8_t Pad[7];
    uint32_t StartSymLen;
    uint32_t MainSymLen;
    uint32_t NumObjs;
    uint32_t NumStubNames;
    uint32_t NumTier1Objs;
    uint32_t Pad2;
};

constexpr char CACHE_MAGIC[8] = {'R', 'J', 'V', 'C', '0', '0', '0', '2'};

static inline std::string make_tier1_key(bool IsOsr, const char *FnName, uint32_t HeaderBBIdx) {
    std::string K;
    if (IsOsr) {
        K = "O#" + std::to_string(HeaderBBIdx) + "#";
    } else {
        K = "F#";
    }
    K.append(FnName);
    return K;
}

static inline const char *jit_desc_str(const RustcJitModuleDesc *Mod, uint32_t Off) {
    if (!Mod || !Mod->strtab || Off >= Mod->strtab_len)
        return nullptr;
    return Mod->strtab + Off;
}

} // namespace

struct LazyJitTlsSlotMeta {
    size_t Size = 64;
    bool IsZeroFill = true;
};

struct LazyJitTlsDesc {
    uint64_t SlotId;
    const void *TemplateAddr;
};

struct OsrEngineHandles {
    std::mutex Mu;
    std::atomic<int> State{0}; /* 0=unloaded, 1=ready, -1=failed/disabled */
    bool SyncMode = false;
    void *DlHandle = nullptr;
    RustcJitInitFn InitFn = nullptr;
    RustcJitRegisterModFn RegisterModFn = nullptr;
    RustcJitSetLazyJitHooksFn SetHooksFn = nullptr;
    RustcJitSetTier1ObjCbFn SetTier1ObjCbFn = nullptr;
    RustcJitCompileFnPtr CompileFn = nullptr;
    RustcOsrEnterFnPtr OsrEnterFn = nullptr;
    RustcJitEnqueueFnPtr EnqueueFn = nullptr;
    RustcJitEnqueueOsrPtr EnqueueOsrFn = nullptr;
    void (*ShutdownFn)(void) = nullptr;

    std::vector<const RustcJitModuleDesc *> AllMods;
    std::unordered_map<void *, std::vector<const RustcJitModuleDesc *>> PendingByMR;
    std::unordered_map<std::string, uint64_t> LocalSymMap; /* __rj_* -> addr for cached Tier-1 */
};

struct LazyAttachState {
    std::mutex Mu;
    std::condition_variable CV;
    bool Started = false;
    bool Ready = false;
    bool Failed = false;
    std::string ManifestPath;
    std::string DriverPath;
    std::thread CompilerThread;
};

struct RustcLazyJitRt {
    StubTable Stubs;
    std::unique_ptr<LLJIT> JIT;
    JITDylib *HooksJD = nullptr;
    JITDylib *CanonStubsJD = nullptr;
    JITDylib *CodeJD = nullptr;
    JITDylib *StubsJD = nullptr;
    std::recursive_mutex JitMu;

    std::mutex TlsMu;
    std::vector<LazyJitTlsSlotMeta> TlsSlots;
    std::unordered_map<std::string, uint64_t> NameToTlsSlot;

    OsrEngineHandles Osr;
    LazyAttachState Attach;

    RustcLazyJitResolveStubCb ResolveStubCb = nullptr;
    RustcLazyJitIsLazySymCb IsLazySymCb = nullptr;
    RustcLazyJitResolveStaticCb ResolveStaticCb = nullptr;
    RustcLazyJitHostDlsymCb HostDlsymCb = nullptr;
    void *CbCtx = nullptr;

    std::unordered_map<std::string, uint32_t> NameToStub;
    std::vector<std::string> StubToName;
    std::unordered_map<std::string, void *> CompiledSyms;
    std::unordered_map<std::string, void *> ExeSymtab;
    std::unordered_map<std::string, bool> ExeSymIsFunc;
    bool ExeSymtabLoaded = false;

    /* Persistent cache state */
    std::string CachePath;
    std::string StartSym;
    std::string MainSym;
    uint8_t Sigpipe = 0;
    uint32_t CachedObjsCount = 0;
    uint32_t CachedTier1Count = 0;
    std::vector<RecordedObj> RecordedObjs;
    std::mutex Tier1CacheMu;
    std::vector<RecordedTier1Obj> RecordedTier1Objs;
    std::unordered_map<std::string, size_t> CachedTier1Idx;
    std::atomic<uint64_t> NextTier1CacheJdId{1};
    std::unordered_set<std::string> KnownLazyFnSyms;
    bool CacheDirty = false;
    bool CacheMode = false;
    bool SoMissMode = false;
    std::atomic<bool> Finalized{false};

    std::atomic<uint64_t> StubsCreated{0};
    std::atomic<uint64_t> StubsResolved{0};
    std::atomic<uint64_t> ObjectsAdded{0};
    std::atomic<uint64_t> OsrEntries{0};
    std::atomic<uint64_t> Tier1CacheHits{0};
    std::atomic<uint64_t> Tier1CacheMisses{0};
    std::atomic<uint64_t> NewTier0Objs{0};
    std::atomic<uint64_t> NewTier1Objs{0};
    std::atomic<uint64_t> Tier1LinkUs{0};
    std::atomic<uint64_t> CacheReadUs{0};
    std::atomic<uint64_t> CacheAddObjsUs{0};
    std::atomic<uint64_t> MainExecUs{0};
    std::atomic<uint64_t> TotalResolveUs{0};
    std::mutex PerfMapMu;
    FILE *PerfMapFile = nullptr;
    bool PerfMapEnabled = false;
    std::chrono::steady_clock::time_point StartTime;
};

static RustcLazyJitRt *g_active_rt = nullptr;

extern "C" void *rustc_lazy_jit_tls_get_addr(const LazyJitTlsDesc *Desc) {
    if (!Desc) return nullptr;
    uint64_t Id = Desc->SlotId;
    /* Trivially-destructible POD so ThreadSlots is NEVER destroyed before Rust's
     * __cxa_thread_atexit thread_local! destructors (e.g. boa_gc::BOA_GC)! */
    static thread_local void **ThreadSlots = nullptr;
    static thread_local size_t ThreadSlotsCap = 0;
    if (Id < ThreadSlotsCap && ThreadSlots[Id]) {
        return ThreadSlots[Id];
    }
    size_t Sz = 64;
    bool IsZero = true;
    if (RustcLazyJitRt *Rt = g_active_rt) {
        std::lock_guard<std::mutex> Lock(Rt->TlsMu);
        if (Id < Rt->TlsSlots.size()) {
            Sz = Rt->TlsSlots[Id].Size;
            IsZero = Rt->TlsSlots[Id].IsZeroFill;
        }
    }
    size_t AllocSz = (Sz + 63) & ~size_t(63);
    if (AllocSz == 0) AllocSz = 64;
    void *Buf = nullptr;
    if (posix_memalign(&Buf, 64, AllocSz) != 0 || !Buf) {
        fprintf(stderr, "[rustc-jit] FATAL: TLS allocation failed (size=%zu)\n", AllocSz);
        abort();
    }
    if (IsZero || !Desc->TemplateAddr) {
        std::memset(Buf, 0, AllocSz);
    } else {
        std::memcpy(Buf, Desc->TemplateAddr, Sz);
        if (AllocSz > Sz) {
            std::memset(static_cast<uint8_t *>(Buf) + Sz, 0, AllocSz - Sz);
        }
    }
    if (Id >= ThreadSlotsCap) {
        size_t NewCap = ThreadSlotsCap ? ThreadSlotsCap * 2 : 64;
        while (NewCap <= Id) NewCap *= 2;
        void **NewArr = static_cast<void **>(std::realloc(ThreadSlots, NewCap * sizeof(void *)));
        if (!NewArr) {
            fprintf(stderr, "[rustc-jit] FATAL: TLS slot table realloc failed\n");
            abort();
        }
        std::memset(NewArr + ThreadSlotsCap, 0, (NewCap - ThreadSlotsCap) * sizeof(void *));
        ThreadSlots = NewArr;
        ThreadSlotsCap = NewCap;
    }
    ThreadSlots[Id] = Buf;
    return Buf;
}

#ifdef __APPLE__
struct MachOTlvDesc {
    void *(*Thunk)(MachOTlvDesc *);
    uint64_t SlotId;
    const void *TemplateAddr;
};

/* Assembly wrapper in rustc_fast_lazy_jit_stub.S preserving Darwin TLV ABI
 * registers (x1..x15, nzcv, q0..q31) around rustc_lazy_jit_macho_tlv_thunk_impl. */
extern "C" void *rustc_lazy_jit_macho_tlv_thunk(MachOTlvDesc *Desc);

extern "C" void *rustc_lazy_jit_macho_tlv_thunk_impl(MachOTlvDesc *Desc) {
    if (!Desc) return nullptr;
    LazyJitTlsDesc Compat{Desc->SlotId, Desc->TemplateAddr};
    return rustc_lazy_jit_tls_get_addr(&Compat);
}

static void macos_arm_launcher_atexit() {
    using ArmFn = void (*)(void);
    if (auto Arm = reinterpret_cast<ArmFn>(dlsym(RTLD_DEFAULT, "__rustc_lazy_jit_macos_arm_atexit"))) {
        Arm();
    } else {
        atexit([]() {
            if (RustcLazyJitRt *Active = g_active_rt) {
                rustc_lazy_jit_rt_destroy(Active);
            }
        });
    }
}
#endif

static void *lookup_exe_symtab(RustcLazyJitRt *Rt, const std::string &Name) {
    std::lock_guard<std::recursive_mutex> Lock(Rt->JitMu);
    if (!Rt->ExeSymtabLoaded) {
        Rt->ExeSymtabLoaded = true;
        intptr_t ExeBase = 0;
        char ExePath[PATH_MAX];
        if (!get_self_exe_path(ExePath, sizeof(ExePath))) {
            return nullptr;
        }
#ifdef __APPLE__
        ExeBase = _dyld_get_image_vmaddr_slide(0);
#else
        dl_iterate_phdr(
            [](struct dl_phdr_info *Info, size_t, void *Data) -> int {
                if (!Info->dlpi_name || Info->dlpi_name[0] == '\0') {
                    *static_cast<intptr_t *>(Data) = static_cast<intptr_t>(Info->dlpi_addr);
                    return 1;
                }
                return 0;
            },
            &ExeBase);
#endif
        auto BinOrErr = object::ObjectFile::createObjectFile(ExePath);
        if (!BinOrErr) {
            consumeError(BinOrErr.takeError());
            return nullptr;
        }
        auto *Obj = BinOrErr->getBinary();
        for (const object::SymbolRef &Sym : Obj->symbols()) {
            auto FlagsOrErr = Sym.getFlags();
            if (!FlagsOrErr) {
                consumeError(FlagsOrErr.takeError());
                continue;
            }
            uint32_t Flags = *FlagsOrErr;
            if (Flags & object::SymbolRef::SF_Undefined) continue;
            bool IsFunc = false;
            if (isa<object::ELFObjectFileBase>(Obj)) {
                object::ELFSymbolRef ESym(Sym);
                uint8_t EType = ESym.getELFType();
                if (EType == STT_TLS) continue;
                if (EType == STT_FUNC || EType == STT_GNU_IFUNC) {
                    IsFunc = true;
                } else if (EType == STT_NOTYPE) {
                    auto SecOrErr = Sym.getSection();
                    if (SecOrErr && *SecOrErr != Obj->section_end()) {
                        IsFunc = (*SecOrErr)->isText();
                    } else if (!SecOrErr) {
                        consumeError(SecOrErr.takeError());
                    }
                }
            } else {
                auto SecOrErr = Sym.getSection();
                if (SecOrErr && *SecOrErr != Obj->section_end()) {
                    IsFunc = (*SecOrErr)->isText();
                } else if (!SecOrErr) {
                    consumeError(SecOrErr.takeError());
                }
            }
            auto NameOrErr = Sym.getName();
            if (!NameOrErr) {
                consumeError(NameOrErr.takeError());
                continue;
            }
            StringRef SN = strip_macho_prefix(*NameOrErr);
            if (SN.empty()) continue;
            auto AddrOrErr = Sym.getAddress();
            if (!AddrOrErr) {
                consumeError(AddrOrErr.takeError());
                continue;
            }
            uint64_t Addr = *AddrOrErr;
            if (Addr == 0) continue;
            uintptr_t FinalAddr =
                (Flags & object::SymbolRef::SF_Absolute)
                    ? static_cast<uintptr_t>(Addr)
                    : static_cast<uintptr_t>(static_cast<intptr_t>(Addr) + ExeBase);
            std::string SName = SN.str();
            Rt->ExeSymtab.try_emplace(SName, reinterpret_cast<void *>(FinalAddr));
            Rt->ExeSymIsFunc.try_emplace(std::move(SName), IsFunc);
        }
    }
    auto It = Rt->ExeSymtab.find(Name);
    return (It != Rt->ExeSymtab.end()) ? It->second : nullptr;
}

/* ============================================================================
 * Tier-1 LLVM -O2 + Mid-Loop OSR bridge (lazy-loaded librustc_fast_jit_engine.so)
 * ============================================================================ */

static void *lazy_jit_osr_fallback_sym(void *Ctx, const char *Name) {
    auto *Rt = static_cast<RustcLazyJitRt *>(Ctx);
    if (!Rt || !Name) return nullptr;
    std::string Key(Name);
    if (Key == "__tls_get_addr") {
        return reinterpret_cast<void *>(&rustc_lazy_jit_tls_get_addr);
    }
#ifdef __APPLE__
    if (Key == "_tlv_bootstrap") {
        return reinterpret_cast<void *>(&rustc_lazy_jit_macho_tlv_thunk);
    }
#endif
    {
        std::lock_guard<std::recursive_mutex> Lock(Rt->JitMu);
        /* Canonical function pointer identity: if a W^X stub was EVER created for Key,
         * ALWAYS return its stub address so fn_addr_eq matches across Tier-0 and Tier-1! */
        auto SIt = Rt->NameToStub.find(Key);
        if (SIt != Rt->NameToStub.end()) {
            return Rt->Stubs.stubAddr(SIt->second);
        }
        auto It = Rt->CompiledSyms.find(Key);
        if (It != Rt->CompiledSyms.end() && It->second) {
            return It->second;
        }
    }
    if (Rt->HostDlsymCb) {
        if (void *P = Rt->HostDlsymCb(Name)) {
            return P;
        }
    }
    if (void *P = dlsym(RTLD_DEFAULT, Name)) {
        return P;
    }
    if (void *P = lookup_exe_symtab(Rt, Key)) {
        return P;
    }
    if (Rt->IsLazySymCb) {
        int Kind = Rt->IsLazySymCb(Rt->CbCtx, Key.data(), Key.size());
        if (Kind == 1) {
            uint32_t StubId = 0;
            return rustc_lazy_jit_rt_get_or_create_stub(Rt, Key.data(), Key.size(), &StubId);
        } else if (Kind == 2 && Rt->ResolveStaticCb) {
            return Rt->ResolveStaticCb(Rt->CbCtx, Key.data(), Key.size());
        }
    } else if (Rt->CacheMode) {
        std::lock_guard<std::recursive_mutex> Lock(Rt->JitMu);
        if (Rt->KnownLazyFnSyms.count(Key)) {
            uint32_t StubId = 0;
            return rustc_lazy_jit_rt_get_or_create_stub(Rt, Key.data(), Key.size(), &StubId);
        }
    }
    return nullptr;
}

static void lazy_jit_osr_on_fn_compiled(void *Ctx, const char *Name, void *Addr) {
    auto *Rt = static_cast<RustcLazyJitRt *>(Ctx);
    if (!Rt || !Name || !Addr) return;
    /* Patch the W^X stub's GOT slot straight to Tier-1 -O2 code, WITHOUT overwriting
     * Rt->CompiledSyms[Name] so canonical function pointer identity (fn_addr_eq) stays intact. */
    std::lock_guard<std::recursive_mutex> Lock(Rt->JitMu);
    auto It = Rt->NameToStub.find(Name);
    if (It != Rt->NameToStub.end()) {
        Rt->Stubs.patch(It->second, Addr);
    }
}

static void lazy_jit_osr_on_tier1_obj(void *Ctx,
                                 int IsOsr,
                                 const char *FnName,
                                 uint32_t HeaderBBIdx,
                                 const char *EntryName,
                                 const uint8_t *ObjBytes,
                                 size_t ObjLen) {
    auto *Rt = static_cast<RustcLazyJitRt *>(Ctx);
    if (!Rt || !FnName || !EntryName || !ObjBytes || ObjLen == 0) return;
    std::string Key = make_tier1_key(IsOsr != 0, FnName, HeaderBBIdx);
    std::lock_guard<std::mutex> Lock(Rt->Tier1CacheMu);
    if (Rt->CachedTier1Idx.count(Key)) return;
    size_t Idx = Rt->RecordedTier1Objs.size();
    RecordedTier1Obj Rec;
    Rec.IsOsr = IsOsr ? 1 : 0;
    Rec.HeaderBBIdx = HeaderBBIdx;
    Rec.FnName = FnName;
    Rec.EntryName = EntryName;
    Rec.Bytes.assign(ObjBytes, ObjBytes + ObjLen);
    Rt->RecordedTier1Objs.push_back(std::move(Rec));
    Rt->CachedTier1Idx.emplace(std::move(Key), Idx);
    Rt->NewTier1Objs.fetch_add(1, std::memory_order_relaxed);
    Rt->CacheDirty = true;
}

class Tier1CacheSymGenerator : public DefinitionGenerator {
public:
    explicit Tier1CacheSymGenerator(RustcLazyJitRt *Rt) : Rt(Rt) {}

    Error tryToGenerate(LookupState &LS, LookupKind K, JITDylib &JD,
                        JITDylibLookupFlags JDLookupFlags,
                        const SymbolLookupSet &LookupSet) override {
        (void)LS;
        (void)K;
        (void)JDLookupFlags;
        SymbolMap Added;
        {
            std::lock_guard<std::mutex> Lock(Rt->Osr.Mu);
            for (const auto &KV : LookupSet) {
                StringRef Name = *KV.first;
                if (!Name.starts_with("__rj_")) continue;
                std::string NameStr(Name.data(), Name.size());
                auto It = Rt->Osr.LocalSymMap.find(NameStr);
                if (It != Rt->Osr.LocalSymMap.end() && It->second != 0) {
                    Added[KV.first] = ExecutorSymbolDef(
                        ExecutorAddr(It->second), JITSymbolFlags::Exported);
                }
            }
        }
        if (Added.empty())
            return Error::success();
        return JD.define(absoluteSymbols(std::move(Added)));
    }

private:
    RustcLazyJitRt *Rt;
};

static void *try_load_cached_tier1(RustcLazyJitRt *Rt,
                                   bool IsOsr,
                                   const RustcJitModuleDesc *Mod,
                                   uint32_t FnNameOff,
                                   uint32_t HeaderBBIdx,
                                   std::string *OutFnName = nullptr) {
    if (!Rt || !Mod) return nullptr;
    const char *FnName = jit_desc_str(Mod, FnNameOff);
    if (!FnName) return nullptr;
    if (OutFnName) *OutFnName = FnName;

    std::string Key = make_tier1_key(IsOsr, FnName, HeaderBBIdx);
    std::string EntryName;
    std::vector<uint8_t> Bytes;
    {
        std::lock_guard<std::mutex> Lock(Rt->Tier1CacheMu);
        auto It = Rt->CachedTier1Idx.find(Key);
        if (It == Rt->CachedTier1Idx.end())
            return nullptr;
        const RecordedTier1Obj &Rec = Rt->RecordedTier1Objs[It->second];
        EntryName = Rec.EntryName;
        Bytes = Rec.Bytes;
    }

    uint64_t JdId = Rt->NextTier1CacheJdId.fetch_add(1, std::memory_order_relaxed);
    std::string JdName = "rjit_c_" + std::to_string(JdId);

    auto T0 = std::chrono::steady_clock::now();
    std::lock_guard<std::recursive_mutex> Lock(Rt->JitMu);
    auto JDOrErr = Rt->JIT->createJITDylib(JdName);
    if (!JDOrErr) {
        consumeError(JDOrErr.takeError());
        return nullptr;
    }
    JITDylib &JD = *JDOrErr;
    JD.addGenerator(std::make_unique<Tier1CacheSymGenerator>(Rt));
    JD.setLinkOrder(
        {
            {&JD, JITDylibLookupFlags::MatchAllSymbols},
            {Rt->HooksJD, JITDylibLookupFlags::MatchAllSymbols},
            {Rt->CanonStubsJD, JITDylibLookupFlags::MatchAllSymbols},
            {Rt->CodeJD, JITDylibLookupFlags::MatchAllSymbols},
            {&Rt->JIT->getMainJITDylib(), JITDylibLookupFlags::MatchExportedSymbolsOnly},
            {Rt->StubsJD, JITDylibLookupFlags::MatchAllSymbols},
        },
        /*LinkAgainstThisJITDylibFirst=*/false);

    auto MB = MemoryBuffer::getMemBufferCopy(
        StringRef(reinterpret_cast<const char *>(Bytes.data()), Bytes.size()), JdName);
    if (Error Err = Rt->JIT->addObjectFile(JD, std::move(MB))) {
        consumeError(std::move(Err));
        consumeError(Rt->JIT->getExecutionSession().removeJITDylib(JD));
        Rt->Tier1CacheMisses.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }

    auto &ES = Rt->JIT->getExecutionSession();
    auto SymOrErr = ES.lookup(
        JITDylibSearchOrder{{&JD, JITDylibLookupFlags::MatchAllSymbols}},
        Rt->JIT->mangleAndIntern(EntryName));
    auto T1 = std::chrono::steady_clock::now();
    Rt->Tier1LinkUs.fetch_add(
        std::chrono::duration_cast<std::chrono::microseconds>(T1 - T0).count(),
        std::memory_order_relaxed);
    if (!SymOrErr) {
        consumeError(SymOrErr.takeError());
        consumeError(Rt->JIT->getExecutionSession().removeJITDylib(JD));
        Rt->Tier1CacheMisses.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    Rt->Tier1CacheHits.fetch_add(1, std::memory_order_relaxed);
    void *Addr = SymOrErr->getAddress().toPtr<void *>();
    if (Rt->PerfMapEnabled && Rt->PerfMapFile) {
        std::lock_guard<std::mutex> PL(Rt->PerfMapMu);
        fprintf(Rt->PerfMapFile, "%lx %x [T1%s] %s\n",
                reinterpret_cast<unsigned long>(Addr),
                static_cast<unsigned>(Bytes.size()),
                IsOsr ? ":OSR" : "",
                FnName);
        fflush(Rt->PerfMapFile);
    }
    return Addr;
}

static bool ensure_osr_engine_loaded(RustcLazyJitRt *Rt) {
    int St = Rt->Osr.State.load(std::memory_order_acquire);
    if (St == 1) return true;
    if (St == -1) return false;

    std::lock_guard<std::mutex> Lock(Rt->Osr.Mu);
    St = Rt->Osr.State.load(std::memory_order_acquire);
    if (St == 1) return true;
    if (St == -1) return false;

    const char *Disable = getenv("RUSTC_FAST_JIT_RUNTIME_DISABLE");
    if (Disable && Disable[0] == '1') {
        Rt->Osr.State.store(-1, std::memory_order_release);
        return false;
    }

    const char *SyncEnv = getenv("RUSTC_FAST_JIT_SYNC");
    Rt->Osr.SyncMode = (SyncEnv && SyncEnv[0] == '1');

    std::string EnginePath;
    if (const char *EnvPath = getenv("RUSTC_FAST_JIT_ENGINE"); EnvPath && EnvPath[0]) {
        EnginePath = EnvPath;
    } else {
#ifdef __APPLE__
        const char *EngineLibName = "librustc_fast_jit_engine.dylib";
#else
        const char *EngineLibName = "librustc_fast_jit_engine.so";
#endif
        Dl_info Dli{};
        if (dladdr(reinterpret_cast<void *>(&rustc_lazy_jit_rt_create), &Dli) && Dli.dli_fname) {
            std::string SelfPath(Dli.dli_fname);
            size_t Slash = SelfPath.rfind('/');
            if (Slash != std::string::npos) {
                EnginePath = SelfPath.substr(0, Slash + 1) + EngineLibName;
            }
        }
        if (EnginePath.empty()) {
            EnginePath = EngineLibName;
        }
    }

    void *H = dlopen(EnginePath.c_str(), RTLD_LAZY | RTLD_LOCAL);
    if (!H) {
        if (getenv("RUSTC_FAST_JIT_STATS") || getenv("RUSTC_FAST_LAZY_JIT_STATS")) {
            fprintf(stderr, "[rustc-jit] OSR engine dlopen(%s) failed: %s\n",
                    EnginePath.c_str(), dlerror());
        }
        Rt->Osr.State.store(-1, std::memory_order_release);
        return false;
    }

    Rt->Osr.DlHandle = H;
    Rt->Osr.InitFn = reinterpret_cast<RustcJitInitFn>(dlsym(H, "rustc_fast_jit_engine_init"));
    Rt->Osr.RegisterModFn =
        reinterpret_cast<RustcJitRegisterModFn>(dlsym(H, "rustc_fast_jit_register_module"));
    Rt->Osr.SetHooksFn =
        reinterpret_cast<RustcJitSetLazyJitHooksFn>(dlsym(H, "rustc_fast_jit_set_lazy_jit_hooks"));
    Rt->Osr.SetTier1ObjCbFn =
        reinterpret_cast<RustcJitSetTier1ObjCbFn>(dlsym(H, "rustc_fast_jit_set_tier1_obj_cb"));
    Rt->Osr.CompileFn =
        reinterpret_cast<RustcJitCompileFnPtr>(dlsym(H, "rustc_fast_jit_compile_fn_impl"));
    Rt->Osr.OsrEnterFn =
        reinterpret_cast<RustcOsrEnterFnPtr>(dlsym(H, "rustc_fast_osr_enter_impl"));
    Rt->Osr.EnqueueFn =
        reinterpret_cast<RustcJitEnqueueFnPtr>(dlsym(H, "rustc_fast_jit_enqueue_fn"));
    Rt->Osr.EnqueueOsrFn =
        reinterpret_cast<RustcJitEnqueueOsrPtr>(dlsym(H, "rustc_fast_jit_enqueue_osr"));
    Rt->Osr.ShutdownFn =
        reinterpret_cast<void (*)(void)>(dlsym(H, "rustc_fast_jit_engine_shutdown"));

    if (!Rt->Osr.InitFn || !Rt->Osr.RegisterModFn || !Rt->Osr.CompileFn ||
        !Rt->Osr.OsrEnterFn || !Rt->Osr.EnqueueFn || !Rt->Osr.EnqueueOsrFn) {
        fprintf(stderr, "[rustc-jit] OSR engine missing symbols in %s\n", EnginePath.c_str());
        Rt->Osr.State.store(-1, std::memory_order_release);
        return false;
    }

    Rt->Osr.InitFn(nullptr, nullptr);
    if (Rt->Osr.SetHooksFn) {
        Rt->Osr.SetHooksFn(lazy_jit_osr_fallback_sym, lazy_jit_osr_on_fn_compiled, Rt);
    }
    if (Rt->Osr.SetTier1ObjCbFn) {
        Rt->Osr.SetTier1ObjCbFn(lazy_jit_osr_on_tier1_obj, Rt);
    }
    for (const RustcJitModuleDesc *Desc : Rt->Osr.AllMods) {
        Rt->Osr.RegisterModFn(Desc);
    }
    Rt->Osr.State.store(1, std::memory_order_release);
    /* Register an atexit handler AFTER librustc_fast_jit_engine.so initializes LLVM's
     * ManagedStatics so LIFO atexit order ALWAYS joins worker threads & saves cache
     * BEFORE glibc destroys LLVM's static state (fixes std::process::exit() callers!). */
    static std::once_flag PostOsrAtExit;
    std::call_once(PostOsrAtExit, []() {
#ifdef __APPLE__
        macos_arm_launcher_atexit();
#else
        atexit([]() {
            if (RustcLazyJitRt *Active = g_active_rt) {
                rustc_lazy_jit_rt_destroy(Active);
            }
        });
#endif
    });
    return true;
}

extern "C" void *rustc_lazy_jit_osr_compile_fn(RustcJitFnDesc *Desc) {
    if (!Desc) return nullptr;
    void *Fn = __atomic_load_n(&Desc->compiled_fn, __ATOMIC_ACQUIRE);
    if (Fn) return Fn;
    int32_t St = __atomic_load_n(&Desc->state, __ATOMIC_ACQUIRE);
    if (St == 3) {
        Desc->counter = 0x3fffffff;
        return nullptr;
    }
    RustcLazyJitRt *Rt = g_active_rt;
    if (!Rt) return nullptr;

    /* Fast path: synchronously materialize precompiled Tier-1 -O2 ELF from .jit.cache! */
    if (Rt->CachedTier1Count > 0 && St == 0) {
        int32_t Expected = 0;
        if (__atomic_compare_exchange_n(&Desc->state, &Expected, 1, false,
                                        __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            std::string FnName;
            if (void *Cached = try_load_cached_tier1(Rt, /*IsOsr=*/false, Desc->mod,
                                                     Desc->fn_name_off, 0, &FnName)) {
                __atomic_store_n(&Desc->compiled_fn, Cached, __ATOMIC_RELEASE);
                __atomic_store_n(&Desc->state, 2, __ATOMIC_RELEASE);
                lazy_jit_osr_on_fn_compiled(Rt, FnName.c_str(), Cached);
                return Cached;
            }
            /* Cache miss -> restore state=0 to fall through to live Tier-1 engine */
            __atomic_store_n(&Desc->state, 0, __ATOMIC_RELEASE);
        } else {
            return __atomic_load_n(&Desc->compiled_fn, __ATOMIC_ACQUIRE);
        }
    }

    if (!ensure_osr_engine_loaded(Rt)) {
        __atomic_store_n(&Desc->state, 3, __ATOMIC_RELEASE);
        Desc->counter = 0x3fffffff;
        return nullptr;
    }
    if (Rt->Osr.SyncMode) {
        return Rt->Osr.CompileFn(Desc);
    }
    int32_t Expected = 0;
    if (__atomic_compare_exchange_n(&Desc->state, &Expected, 1, false,
                                    __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        Rt->Osr.EnqueueFn(Desc);
    }
    Desc->counter = 0x3fffffff;
    return nullptr;
}

extern "C" int32_t rustc_lazy_jit_osr_enter(RustcOsrLoopDesc *Desc, void *OsrState) {
    if (!Desc) return -1;
    void *Fn = __atomic_load_n(&Desc->compiled_fn, __ATOMIC_ACQUIRE);
    if (Fn) {
        if (RustcLazyJitRt *Rt = g_active_rt) {
            Rt->OsrEntries.fetch_add(1, std::memory_order_relaxed);
        }
        typedef int32_t (*OsrFnTy)(void *);
        return reinterpret_cast<OsrFnTy>(Fn)(OsrState);
    }
    int32_t St = __atomic_load_n(&Desc->state, __ATOMIC_ACQUIRE);
    if (St == 3) {
        Desc->counter = 0x3fffffff;
        return -1;
    }
    RustcLazyJitRt *Rt = g_active_rt;
    if (!Rt) return -1;

    /* Fast path: synchronously enter precompiled Tier-1 -O2 OSR loop from .jit.cache! */
    if (Rt->CachedTier1Count > 0 && St == 0) {
        int32_t Expected = 0;
        if (__atomic_compare_exchange_n(&Desc->state, &Expected, 1, false,
                                        __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            if (void *Cached = try_load_cached_tier1(Rt, /*IsOsr=*/true, Desc->mod,
                                                     Desc->fn_name_off, Desc->header_bb_idx)) {
                __atomic_store_n(&Desc->compiled_fn, Cached, __ATOMIC_RELEASE);
                __atomic_store_n(&Desc->state, 2, __ATOMIC_RELEASE);
                Desc->counter = 1;
                Rt->OsrEntries.fetch_add(1, std::memory_order_relaxed);
                typedef int32_t (*OsrFnTy)(void *);
                return reinterpret_cast<OsrFnTy>(Cached)(OsrState);
            }
            __atomic_store_n(&Desc->state, 0, __ATOMIC_RELEASE);
        } else {
            if (void *Ready = __atomic_load_n(&Desc->compiled_fn, __ATOMIC_ACQUIRE)) {
                Rt->OsrEntries.fetch_add(1, std::memory_order_relaxed);
                typedef int32_t (*OsrFnTy)(void *);
                return reinterpret_cast<OsrFnTy>(Ready)(OsrState);
            }
            return -1;
        }
    }

    if (!ensure_osr_engine_loaded(Rt)) {
        __atomic_store_n(&Desc->state, 3, __ATOMIC_RELEASE);
        Desc->counter = 0x3fffffff;
        return -1;
    }
    if (Rt->Osr.SyncMode) {
        return Rt->Osr.OsrEnterFn(Desc, OsrState);
    }
    int32_t Expected = 0;
    if (__atomic_compare_exchange_n(&Desc->state, &Expected, 1, false,
                                    __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        Rt->Osr.EnqueueOsrFn(Desc);
    }
    Desc->counter = 4000;
    return -1;
}

namespace {

class LazyJitTlsPlugin : public ObjectLinkingLayer::Plugin {
public:
    explicit LazyJitTlsPlugin(RustcLazyJitRt *Rt) : Rt(Rt) {}

    void modifyPassConfig(MaterializationResponsibility &MR,
                          jitlink::LinkGraph &G,
                          jitlink::PassConfiguration &Config) override {
        (void)MR;
        RustcLazyJitRt *RtPtr = Rt;
        Config.PreFixupPasses.push_back([RtPtr](jitlink::LinkGraph &LG) -> Error {
#ifdef __APPLE__
            if (auto *TvSec = LG.findSectionByName("__DATA,__thread_vars")) {
                for (auto *B : TvSec->blocks()) {
                    if (B->getSize() < 24) continue;
                    std::string SymName;
                    for (auto *S : TvSec->symbols()) {
                        if (&S->getBlock() == B && S->hasName()) {
                            StringRef N = strip_macho_prefix(*S->getName());
                            SymName.assign(N.data(), N.size());
                            break;
                        }
                    }
                    size_t SymSize = 64;
                    bool HasDef = false;
                    bool IsZero = true;
                    for (auto &E : B->edges()) {
                        if (E.getOffset() == 16) {
                            auto &Target = E.getTarget();
                            if (Target.isDefined()) {
                                HasDef = true;
                                SymSize = Target.getSize();
                                if (SymSize == 0) SymSize = Target.getBlock().getSize();
                                if (SymSize == 0) SymSize = 64;
                                IsZero = Target.getBlock().isZeroFill();
                            }
                            break;
                        }
                    }
                    uint64_t SlotId = 0;
                    {
                        std::lock_guard<std::mutex> Lock(RtPtr->TlsMu);
                        if (!SymName.empty()) {
                            auto It = RtPtr->NameToTlsSlot.find(SymName);
                            if (It != RtPtr->NameToTlsSlot.end()) {
                                SlotId = It->second;
                                if (HasDef) {
                                    RtPtr->TlsSlots[SlotId].Size = SymSize;
                                    RtPtr->TlsSlots[SlotId].IsZeroFill = IsZero;
                                }
                            } else {
                                SlotId = RtPtr->TlsSlots.size();
                                RtPtr->TlsSlots.push_back(LazyJitTlsSlotMeta{
                                    HasDef ? SymSize : 64,
                                    HasDef ? IsZero : true,
                                });
                                RtPtr->NameToTlsSlot.emplace(SymName, SlotId);
                            }
                        } else {
                            SlotId = RtPtr->TlsSlots.size();
                            RtPtr->TlsSlots.push_back(LazyJitTlsSlotMeta{
                                HasDef ? SymSize : 64,
                                HasDef ? IsZero : true,
                            });
                        }
                    }
                    auto Content = B->getMutableContent(LG);
                    std::memcpy(Content.data() + 8, &SlotId, sizeof(SlotId));
                }
            }
#endif
            auto *TlsSec = LG.findSectionByName("$__TLSINFO");
            if (!TlsSec) return Error::success();
            for (auto *B : TlsSec->blocks()) {
                if (B->getSize() < 16) continue;
                std::string SymName;
                size_t SymSize = 0;
                bool HasDef = false;
                bool IsZero = true;
                for (auto &E : B->edges()) {
                    if (E.getOffset() == 8) {
                        auto &Target = E.getTarget();
                        if (Target.hasName()) {
                            SymName = std::string(*Target.getName());
                        }
                        if (Target.isDefined()) {
                            HasDef = true;
                            SymSize = Target.getSize();
                            if (SymSize == 0) SymSize = Target.getBlock().getSize();
                            if (SymSize == 0) SymSize = 64;
                            IsZero = Target.getBlock().isZeroFill();
                        }
                        break;
                    }
                }
                uint64_t SlotId = 0;
                {
                    std::lock_guard<std::mutex> Lock(RtPtr->TlsMu);
                    if (!SymName.empty()) {
                        auto It = RtPtr->NameToTlsSlot.find(SymName);
                        if (It != RtPtr->NameToTlsSlot.end()) {
                            SlotId = It->second;
                            if (HasDef) {
                                RtPtr->TlsSlots[SlotId].Size = SymSize;
                                RtPtr->TlsSlots[SlotId].IsZeroFill = IsZero;
                            }
                        } else {
                            SlotId = RtPtr->TlsSlots.size();
                            RtPtr->TlsSlots.push_back(LazyJitTlsSlotMeta{
                                HasDef ? SymSize : 64,
                                HasDef ? IsZero : true,
                            });
                            RtPtr->NameToTlsSlot.emplace(SymName, SlotId);
                        }
                    } else {
                        SlotId = RtPtr->TlsSlots.size();
                        RtPtr->TlsSlots.push_back(LazyJitTlsSlotMeta{
                            HasDef ? SymSize : 64,
                            HasDef ? IsZero : true,
                        });
                    }
                }
                auto Content = B->getMutableContent(LG);
                std::memcpy(Content.data(), &SlotId, sizeof(SlotId));
            }
            return Error::success();
        });
    }

    Error notifyFailed(MaterializationResponsibility &MR) override {
        (void)MR;
        return Error::success();
    }
    Error notifyRemovingResources(JITDylib &JD, ResourceKey K) override {
        (void)JD;
        (void)K;
        return Error::success();
    }
    void notifyTransferringResources(JITDylib &JD, ResourceKey DstKey,
                                     ResourceKey SrcKey) override {
        (void)JD;
        (void)DstKey;
        (void)SrcKey;
    }

private:
    RustcLazyJitRt *Rt;
};

class LazyJitOsrPlugin : public ObjectLinkingLayer::Plugin {
public:
    explicit LazyJitOsrPlugin(RustcLazyJitRt *Rt) : Rt(Rt) {}

    void modifyPassConfig(MaterializationResponsibility &MR,
                          jitlink::LinkGraph &G,
                          jitlink::PassConfiguration &Config) override {
        (void)G;
        RustcLazyJitRt *RtPtr = Rt;
        void *MRKey = &MR;
        /* Keep rustc_jit_mods alive even in mini-modules with ONLY small (<20 inst)
         * functions (no FnDesc reference), so Tier-1 DefFnMap sees 100% of tiny helpers
         * like Gc::inner_ptr, ptr::add, _mm256_movemask_epi8, Simd::splat! */
        Config.PrePrunePasses.push_back([](jitlink::LinkGraph &LG) -> Error {
            auto *Sec = LG.findSectionByName("__DATA,rustc_jit_mods");
            if (!Sec) Sec = LG.findSectionByName("rustc_jit_mods");
            if (Sec) {
                for (auto *Sym : Sec->symbols()) {
                    Sym->setLive(true);
                }
            }
            return Error::success();
        });
        Config.PostFixupPasses.push_back([RtPtr, MRKey](jitlink::LinkGraph &LG) -> Error {
            if (RtPtr->PerfMapEnabled && RtPtr->PerfMapFile) {
                std::lock_guard<std::mutex> PL(RtPtr->PerfMapMu);
                for (jitlink::Symbol *Sym : LG.defined_symbols()) {
                    if (!Sym->hasName() || !Sym->isCallable()) continue;
                    uint64_t Addr = Sym->getAddress().getValue();
                    uint64_t Sz = Sym->getSize();
                    if (Sz == 0) Sz = Sym->getBlock().getSize();
                    if (Addr && Sz) {
                        StringRef N = *Sym->getName();
                        fprintf(RtPtr->PerfMapFile, "%lx %lx [T0] %.*s\n",
                                static_cast<unsigned long>(Addr),
                                static_cast<unsigned long>(Sz),
                                static_cast<int>(N.size()), N.data());
                    }
                }
                fflush(RtPtr->PerfMapFile);
            }
            auto *Sec = LG.findSectionByName("__DATA,rustc_jit_mods");
            if (!Sec) Sec = LG.findSectionByName("rustc_jit_mods");
            if (!Sec) return Error::success();
            std::vector<const RustcJitModuleDesc *> Found;
            for (auto *B : Sec->blocks()) {
                size_t Sz = B->getSize();
                if (Sz < sizeof(RustcJitModuleDesc) || B->isZeroFill()) continue;
                const uint8_t *Content = reinterpret_cast<const uint8_t *>(B->getContent().data());
                const uint8_t *Addr = B->getAddress().toPtr<const uint8_t *>();
                for (size_t Off = 0; Off + sizeof(RustcJitModuleDesc) <= Sz; Off += 8) {
                    uint32_t Magic = 0;
                    std::memcpy(&Magic, Content + Off, sizeof(Magic));
                    if (Magic == RUSTC_JIT_MOD_MAGIC) {
                        Found.push_back(reinterpret_cast<const RustcJitModuleDesc *>(Addr + Off));
                        Off += sizeof(RustcJitModuleDesc) - 8;
                    }
                }
            }
            if (!Found.empty()) {
                std::lock_guard<std::mutex> Lock(RtPtr->Osr.Mu);
                auto &Slot = RtPtr->Osr.PendingByMR[MRKey];
                Slot.insert(Slot.end(), Found.begin(), Found.end());
            }
            return Error::success();
        });
    }

    Error notifyEmitted(MaterializationResponsibility &MR) override {
        std::vector<const RustcJitModuleDesc *> Ready;
        RustcJitRegisterModFn RegFn = nullptr;
        {
            std::lock_guard<std::mutex> Lock(Rt->Osr.Mu);
            auto It = Rt->Osr.PendingByMR.find(&MR);
            if (It == Rt->Osr.PendingByMR.end()) {
                return Error::success();
            }
            Ready = std::move(It->second);
            Rt->Osr.PendingByMR.erase(It);
            for (const RustcJitModuleDesc *Desc : Ready) {
                Rt->Osr.AllMods.push_back(Desc);
                if (Desc && Desc->magic == RUSTC_JIT_MOD_MAGIC) {
                    for (uint32_t i = 0; i < Desc->num_syms; ++i) {
                        const RustcJitSymEntry &SE = Desc->syms[i];
                        const char *SN = jit_desc_str(Desc, SE.name_off);
                        if (SN && SE.addr && std::strncmp(SN, "__rj_", 5) == 0) {
                            Rt->Osr.LocalSymMap.try_emplace(
                                SN, reinterpret_cast<uint64_t>(SE.addr));
                        }
                    }
                }
            }
            if (Rt->Osr.State.load(std::memory_order_acquire) == 1) {
                RegFn = Rt->Osr.RegisterModFn;
            }
        }
        if (RegFn) {
            for (const RustcJitModuleDesc *Desc : Ready) {
                RegFn(Desc);
            }
        }
        return Error::success();
    }

    Error notifyFailed(MaterializationResponsibility &MR) override {
        std::lock_guard<std::mutex> Lock(Rt->Osr.Mu);
        Rt->Osr.PendingByMR.erase(&MR);
        return Error::success();
    }
    Error notifyRemovingResources(JITDylib &JD, ResourceKey K) override {
        (void)JD;
        (void)K;
        return Error::success();
    }
    void notifyTransferringResources(JITDylib &JD, ResourceKey DstKey,
                                     ResourceKey SrcKey) override {
        (void)JD;
        (void)DstKey;
        (void)SrcKey;
    }

private:
    RustcLazyJitRt *Rt;
};

class LazyJitCanonicalFnPlugin : public ObjectLinkingLayer::Plugin {
public:
    explicit LazyJitCanonicalFnPlugin(RustcLazyJitRt *Rt) : Rt(Rt) {}

    void modifyPassConfig(MaterializationResponsibility &MR,
                          jitlink::LinkGraph &G,
                          jitlink::PassConfiguration &Config) override {
        (void)MR;
        (void)G;
        RustcLazyJitRt *RtPtr = Rt;
        /* Insert at front of PostPrunePasses (BEFORE PerGraphGOTAndPLTStubsBuilder!)
         * so intra-object references to a newly-compiled function that ALREADY has a
         * canonical W^X stub redirect to the stub cleanly (with automatic PLT if >2 GiB). */
        Config.PostPrunePasses.insert(
            Config.PostPrunePasses.begin(),
            [RtPtr](jitlink::LinkGraph &LG) -> Error {
                std::unordered_map<jitlink::Symbol *, jitlink::Symbol *> Replacements;
                {
                    std::lock_guard<std::recursive_mutex> Lock(RtPtr->JitMu);
                    if (RtPtr->NameToStub.empty())
                        return Error::success();
                    for (jitlink::Symbol *Sym : LG.defined_symbols()) {
                        if (!Sym->hasName() || Sym->getScope() == jitlink::Scope::Local)
                            continue;
                        StringRef SR = strip_macho_prefix(*Sym->getName());
                        std::string Name(SR.data(), SR.size());
                        auto It = RtPtr->NameToStub.find(Name);
                        if (It != RtPtr->NameToStub.end()) {
                            void *StubAddr = RtPtr->Stubs.stubAddr(It->second);
                            std::string LocalName = "__rljit_canon_" + Name;
                            auto &Abs = LG.addAbsoluteSymbol(
                                LocalName, ExecutorAddr::fromPtr(StubAddr), 0,
                                jitlink::Linkage::Strong, jitlink::Scope::Local, false);
                            Replacements.emplace(Sym, &Abs);
                        }
                    }
                }
                if (Replacements.empty())
                    return Error::success();
                for (auto &Sec : LG.sections()) {
                    StringRef SecName = Sec.getName();
                    if (SecName == ".eh_frame" || SecName == ".gcc_except_table" ||
                        SecName.starts_with(".debug") || SecName == "$__TLSINFO" ||
                        SecName == "__TEXT,__eh_frame" || SecName == "__TEXT,__gcc_except_tab" ||
                        SecName == "__DATA,__thread_vars" || SecName == "__LD,__compact_unwind") {
                        continue;
                    }
                    for (auto *B : Sec.blocks()) {
                        for (auto &E : B->edges()) {
                            auto It = Replacements.find(&E.getTarget());
                            if (It != Replacements.end()) {
                                E.setTarget(*It->second);
                            }
                        }
                    }
                }
                return Error::success();
            });
    }

    Error notifyFailed(MaterializationResponsibility &MR) override {
        (void)MR;
        return Error::success();
    }
    Error notifyRemovingResources(JITDylib &JD, ResourceKey K) override {
        (void)JD;
        (void)K;
        return Error::success();
    }
    void notifyTransferringResources(JITDylib &JD, ResourceKey DstKey,
                                     ResourceKey SrcKey) override {
        (void)JD;
        (void)DstKey;
        (void)SrcKey;
    }

private:
    RustcLazyJitRt *Rt;
};

class LazyJitDefGenerator : public DefinitionGenerator {
public:
    explicit LazyJitDefGenerator(RustcLazyJitRt *Rt) : Rt(Rt) {}

    Error tryToGenerate(LookupState &LS, LookupKind K, JITDylib &JD,
                        JITDylibLookupFlags JDLookupFlags,
                        const SymbolLookupSet &LookupSet) override {
        SymbolMap Added;
        for (const auto &KV : LookupSet) {
            StringRef Name = strip_macho_prefix(*KV.first);
            std::string NameStr(Name.data(), Name.size());

            if (NameStr == "__tls_get_addr") {
                Added[KV.first] = ExecutorSymbolDef(
                    ExecutorAddr::fromPtr(&rustc_lazy_jit_tls_get_addr),
                    JITSymbolFlags::Exported);
                continue;
            }
#ifdef __APPLE__
            if (NameStr == "_tlv_bootstrap") {
                Added[KV.first] = ExecutorSymbolDef(
                    ExecutorAddr::fromPtr(&rustc_lazy_jit_macho_tlv_thunk),
                    JITSymbolFlags::Exported);
                continue;
            }
#endif
            if (NameStr == "__rustc_jit_compile_fn") {
                Added[KV.first] = ExecutorSymbolDef(
                    ExecutorAddr::fromPtr(&rustc_lazy_jit_osr_compile_fn),
                    JITSymbolFlags::Exported);
                continue;
            }
            if (NameStr == "__rustc_osr_enter") {
                Added[KV.first] = ExecutorSymbolDef(
                    ExecutorAddr::fromPtr(&rustc_lazy_jit_osr_enter),
                    JITSymbolFlags::Exported);
                continue;
            }

            /* 1. Canonical stub or already compiled in JIT? */
            {
                std::lock_guard<std::recursive_mutex> Lock(Rt->JitMu);
                auto SIt = Rt->NameToStub.find(NameStr);
                if (SIt != Rt->NameToStub.end()) {
                    void *StubAddr = Rt->Stubs.stubAddr(SIt->second);
                    Added[KV.first] = ExecutorSymbolDef(
                        ExecutorAddr::fromPtr(StubAddr), JITSymbolFlags::Exported);
                    continue;
                }
                auto It = Rt->CompiledSyms.find(NameStr);
                if (It != Rt->CompiledSyms.end() && It->second) {
                    Added[KV.first] = ExecutorSymbolDef(
                        ExecutorAddr::fromPtr(It->second), JITSymbolFlags::Exported);
                    continue;
                }
            }

            /* 2. Already resolved in main executable (std, test, C libs, statics)? */
            if (Rt->HostDlsymCb) {
                if (void *P = Rt->HostDlsymCb(NameStr.c_str())) {
                    Added[KV.first] = ExecutorSymbolDef(
                        ExecutorAddr::fromPtr(P), JITSymbolFlags::Exported);
                    continue;
                }
            }
            if (void *P = dlsym(RTLD_DEFAULT, NameStr.c_str())) {
                Added[KV.first] = ExecutorSymbolDef(
                    ExecutorAddr::fromPtr(P), JITSymbolFlags::Exported);
                continue;
            }

            /* 3. Known lazy Rust function -> return W^X stub address! */
            if (Rt->IsLazySymCb) {
                int Kind = Rt->IsLazySymCb(Rt->CbCtx, NameStr.data(), NameStr.size());
                if (Kind == 1) {
                    uint32_t StubId = 0;
                    void *StubAddr = rustc_lazy_jit_rt_get_or_create_stub(
                        Rt, NameStr.data(), NameStr.size(), &StubId);
                    if (StubAddr) {
                        Added[KV.first] = ExecutorSymbolDef(
                            ExecutorAddr::fromPtr(StubAddr), JITSymbolFlags::Exported);
                        continue;
                    }
                } else if (Kind == 2 && Rt->ResolveStaticCb) {
                    if (void *Addr = Rt->ResolveStaticCb(Rt->CbCtx, NameStr.data(), NameStr.size())) {
                        Added[KV.first] = ExecutorSymbolDef(
                            ExecutorAddr::fromPtr(Addr), JITSymbolFlags::Exported);
                        continue;
                    }
                }
            }

            /* 3.5. Hidden C/assembly symbols in /proc/self/exe .symtab (e.g. ring_core)! */
            if (void *P = lookup_exe_symtab(Rt, NameStr)) {
                Added[KV.first] = ExecutorSymbolDef(
                    ExecutorAddr::fromPtr(P), JITSymbolFlags::Exported);
                continue;
            }

            if (!Rt->IsLazySymCb && Rt->CacheMode) {
                /* Warm cache mode: any known stub name (or unresolved Rust symbol) gets a W^X stub */
                uint32_t StubId = 0;
                void *StubAddr = rustc_lazy_jit_rt_get_or_create_stub(
                    Rt, NameStr.data(), NameStr.size(), &StubId);
                if (StubAddr) {
                    Added[KV.first] = ExecutorSymbolDef(
                        ExecutorAddr::fromPtr(StubAddr), JITSymbolFlags::Exported);
                    continue;
                }
            }
        }
        if (Added.empty())
            return Error::success();
        return JD.define(absoluteSymbols(std::move(Added)));
    }

private:
    RustcLazyJitRt *Rt;
};

static bool ensure_lazy_compiler_attached(RustcLazyJitRt *Rt) {
    if (Rt->ResolveStubCb) return true;
    if (Rt->Finalized.load(std::memory_order_acquire)) return false;
    std::unique_lock<std::mutex> Lock(Rt->Attach.Mu);
    if (!Rt->Attach.Started) {
        Rt->Attach.Started = true;
        std::string DriverPath = Rt->Attach.DriverPath;
        std::string ManifestPath = Rt->Attach.ManifestPath;
        Rt->Attach.CompilerThread = std::thread([Rt, DriverPath, ManifestPath]() {
            void *H = dlopen(DriverPath.c_str(), RTLD_LAZY | RTLD_LOCAL);
            if (!H) {
                fprintf(stderr, "[rustc-jit] lazy dlopen(%s) failed: %s\n",
                        DriverPath.c_str(), dlerror());
                std::lock_guard<std::mutex> L(Rt->Attach.Mu);
                Rt->Attach.Failed = true;
                Rt->Attach.CV.notify_all();
                return;
            }
#ifdef __APPLE__
            macos_arm_launcher_atexit();
#endif
            auto AttachFn = reinterpret_cast<RustcLazyJitAttachCompilerFn>(
                dlsym(H, "rustc_fast_lazy_jit_attach_compiler"));
            if (!AttachFn) {
                fprintf(stderr, "[rustc-jit] missing rustc_fast_lazy_jit_attach_compiler in %s\n",
                        DriverPath.c_str());
                std::lock_guard<std::mutex> L(Rt->Attach.Mu);
                Rt->Attach.Failed = true;
                Rt->Attach.CV.notify_all();
                return;
            }
            AttachFn(ManifestPath.c_str(), Rt, Rt->HostDlsymCb);
        });
    }
    Rt->Attach.CV.wait(Lock, [Rt]() { return Rt->Attach.Ready || Rt->Attach.Failed; });
    return Rt->Attach.Ready && Rt->ResolveStubCb != nullptr;
}

} // namespace

extern "C" void *rustc_lazy_jit_resolve_from_ret_addr(uintptr_t RetAddr) {
    RustcLazyJitRt *Rt = g_active_rt;
    if (!Rt) {
        fprintf(stderr, "[rustc-jit] FATAL: no active runtime in trampoline\n");
        abort();
    }
    uint32_t StubId = 0;
    if (!Rt->Stubs.decodeRetAddr(RetAddr, &StubId)) {
        fprintf(stderr, "[rustc-jit] FATAL: bad trampoline ret_addr %p\n",
                reinterpret_cast<void *>(RetAddr));
        abort();
    }

    void *Cur = Rt->Stubs.loadGot(StubId);
    if (Cur && !Rt->Stubs.isSlowThunk(StubId, Cur)) {
        return Cur;
    }

    std::string Name;
    {
        std::lock_guard<std::recursive_mutex> Lock(Rt->JitMu);
        Cur = Rt->Stubs.loadGot(StubId);
        if (Cur && !Rt->Stubs.isSlowThunk(StubId, Cur)) {
            return Cur;
        }
        if (StubId >= Rt->StubToName.size()) {
            fprintf(stderr, "[rustc-jit] FATAL: unknown stub_id %u\n", StubId);
            abort();
        }
        Name = Rt->StubToName[StubId];
    }

    if (!Rt->ResolveStubCb) {
        if (Rt->Finalized.load(std::memory_order_acquire)) {
            /* Main thread is already exiting; stop this detached background thread cleanly. */
            pthread_exit(nullptr);
        }
        if (!ensure_lazy_compiler_attached(Rt)) {
            if (Rt->Finalized.load(std::memory_order_acquire)) {
                pthread_exit(nullptr);
            }
            fprintf(stderr, "[rustc-jit] FATAL: cache miss for %s and compiler attach failed\n",
                    Name.c_str());
            abort();
        }
    }

    auto T0 = std::chrono::steady_clock::now();
    void *Target = Rt->ResolveStubCb(Rt->CbCtx, StubId, Name.data(), Name.size());
    auto T1 = std::chrono::steady_clock::now();
    Rt->TotalResolveUs.fetch_add(
        std::chrono::duration_cast<std::chrono::microseconds>(T1 - T0).count(),
        std::memory_order_relaxed);
    Rt->StubsResolved.fetch_add(1, std::memory_order_relaxed);

    if (!Target) {
        fprintf(stderr, "[rustc-jit] FATAL: failed to lazily compile symbol: %s\n", Name.c_str());
        abort();
    }
    Rt->Stubs.patch(StubId, Target);
    return Target;
}

extern "C" RustcLazyJitRt *rustc_lazy_jit_rt_create(RustcLazyJitResolveStubCb ResolveStubCb,
                                           RustcLazyJitIsLazySymCb IsLazySymCb,
                                           RustcLazyJitResolveStaticCb ResolveStaticCb,
                                           RustcLazyJitHostDlsymCb HostDlsymCb,
                                           void *Ctx) {
    InitializeNativeTarget();
    InitializeNativeTargetAsmPrinter();
    InitializeNativeTargetAsmParser();

    auto *Rt = new RustcLazyJitRt();
    Rt->StartTime = std::chrono::steady_clock::now();
    if (getenv("RUSTC_FAST_LAZY_JIT_PERF_MAP") && getenv("RUSTC_FAST_LAZY_JIT_PERF_MAP")[0] == '1') {
        std::string PMap = "/tmp/perf-" + std::to_string(getpid()) + ".map";
        Rt->PerfMapFile = fopen(PMap.c_str(), "w");
        Rt->PerfMapEnabled = (Rt->PerfMapFile != nullptr);
    }
    Rt->ResolveStubCb = ResolveStubCb;
    Rt->IsLazySymCb = IsLazySymCb;
    Rt->ResolveStaticCb = ResolveStaticCb;
    Rt->HostDlsymCb = HostDlsymCb;
    Rt->CbCtx = Ctx;

    if (!Rt->Stubs.init()) {
        delete Rt;
        return nullptr;
    }

    auto JitOrErr = LLJITBuilder().create();
    if (!JitOrErr) {
        std::string Err = toString(JitOrErr.takeError());
        fprintf(stderr, "[rustc-jit] LLJITBuilder::create failed: %s\n", Err.c_str());
        delete Rt;
        return nullptr;
    }
    Rt->JIT = std::move(*JitOrErr);
    auto &ObjLayer = static_cast<ObjectLinkingLayer &>(Rt->JIT->getObjLinkingLayer());
    ObjLayer.addPlugin(std::make_unique<LazyJitCanonicalFnPlugin>(Rt));
    ObjLayer.addPlugin(std::make_unique<LazyJitTlsPlugin>(Rt));
    ObjLayer.addPlugin(std::make_unique<LazyJitOsrPlugin>(Rt));

    /* 5-Dylib canonical link order for CodeJD:
     *   1. HooksJD       (__tls_get_addr, __rustc_jit_compile_fn, __rustc_osr_enter)
     *   2. CanonStubsJD  (canonical W^X Stub_F for every stub ever handed out -> fn_addr_eq!)
     *   3. CodeJD        (all compiled Tier-0 ELF .o objects)
     *   4. MainJD        (LLJIT's DynamicLibrarySearchGenerator for libc/std/exe)
     *   5. StubsJD       (LazyJitDefGenerator -> allocates Stub_F + records in CanonStubsJD) */
    auto HooksJDOrErr = Rt->JIT->createJITDylib("rustc_lazy_jit_hooks");
    auto CanonJDOrErr = Rt->JIT->createJITDylib("rustc_lazy_jit_canon_stubs");
    auto CodeJDOrErr = Rt->JIT->createJITDylib("rustc_lazy_jit_code");
    auto StubsJDOrErr = Rt->JIT->createJITDylib("rustc_lazy_jit_stubs");
    if (!HooksJDOrErr || !CanonJDOrErr || !CodeJDOrErr || !StubsJDOrErr) {
        if (!HooksJDOrErr) consumeError(HooksJDOrErr.takeError());
        if (!CanonJDOrErr) consumeError(CanonJDOrErr.takeError());
        if (!CodeJDOrErr) consumeError(CodeJDOrErr.takeError());
        if (!StubsJDOrErr) consumeError(StubsJDOrErr.takeError());
        fprintf(stderr, "[rustc-jit] createJITDylib failed\n");
        delete Rt;
        return nullptr;
    }
    Rt->HooksJD = &(*HooksJDOrErr);
    Rt->CanonStubsJD = &(*CanonJDOrErr);
    Rt->CodeJD = &(*CodeJDOrErr);
    Rt->StubsJD = &(*StubsJDOrErr);

    SymbolMap HookOverrides;
    HookOverrides[Rt->JIT->mangleAndIntern("__tls_get_addr")] = ExecutorSymbolDef(
        ExecutorAddr::fromPtr(&rustc_lazy_jit_tls_get_addr), JITSymbolFlags::Exported);
#ifdef __APPLE__
    HookOverrides[Rt->JIT->mangleAndIntern("_tlv_bootstrap")] = ExecutorSymbolDef(
        ExecutorAddr::fromPtr(&rustc_lazy_jit_macho_tlv_thunk), JITSymbolFlags::Exported);
#endif
    HookOverrides[Rt->JIT->mangleAndIntern("__rustc_jit_compile_fn")] = ExecutorSymbolDef(
        ExecutorAddr::fromPtr(&rustc_lazy_jit_osr_compile_fn), JITSymbolFlags::Exported);
    HookOverrides[Rt->JIT->mangleAndIntern("__rustc_osr_enter")] = ExecutorSymbolDef(
        ExecutorAddr::fromPtr(&rustc_lazy_jit_osr_enter), JITSymbolFlags::Exported);
    if (Error Err = Rt->HooksJD->define(absoluteSymbols(std::move(HookOverrides)))) {
        fprintf(stderr, "[rustc-jit] failed to define HooksJD hooks: %s\n",
                toString(std::move(Err)).c_str());
    }

    Rt->StubsJD->addGenerator(std::make_unique<LazyJitDefGenerator>(Rt));
    Rt->CodeJD->setLinkOrder(
        {
            {Rt->HooksJD, JITDylibLookupFlags::MatchAllSymbols},
            {Rt->CanonStubsJD, JITDylibLookupFlags::MatchAllSymbols},
            {Rt->CodeJD, JITDylibLookupFlags::MatchAllSymbols},
            {&Rt->JIT->getMainJITDylib(), JITDylibLookupFlags::MatchExportedSymbolsOnly},
            {Rt->StubsJD, JITDylibLookupFlags::MatchAllSymbols},
        },
        /*LinkAgainstThisJITDylibFirst=*/false);
    g_active_rt = Rt;
    static std::once_flag AtExitOnce;
    std::call_once(AtExitOnce, []() {
#ifdef __APPLE__
        macos_arm_launcher_atexit();
#else
        atexit([]() {
            if (RustcLazyJitRt *Active = g_active_rt) {
                rustc_lazy_jit_rt_destroy(Active);
            }
        });
#endif
    });
    return Rt;
}

extern "C" void rustc_lazy_jit_rt_set_cache_path(RustcLazyJitRt *Rt, const char *CachePath) {
    if (!Rt || !CachePath) return;
    std::lock_guard<std::recursive_mutex> Lock(Rt->JitMu);
    Rt->CachePath = CachePath;
}

static void merge_so_miss_into_cache(RustcLazyJitRt *Rt, const char *CachePath);

extern "C" void rustc_lazy_jit_rt_destroy(RustcLazyJitRt *Rt) {
    if (!Rt) return;
    if (Rt->Finalized.exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    /* Join Tier-1 OSR worker threads FIRST so all completed Tier-1 -O2 objects
     * are recorded into RecordedTier1Objs before persisting .jit.cache! */
    if (Rt->Osr.State.load(std::memory_order_acquire) == 1 && Rt->Osr.ShutdownFn) {
        Rt->Osr.ShutdownFn();
    }
    if (Rt->SoMissMode && !Rt->RecordedObjs.empty() && !Rt->CachePath.empty()) {
        merge_so_miss_into_cache(Rt, Rt->CachePath.c_str());
    } else if (Rt->CacheDirty && !Rt->CachePath.empty()) {
        bool ShouldSave = !Rt->CacheMode ||
                          Rt->NewTier0Objs.load(std::memory_order_relaxed) > 0 ||
                          Rt->NewTier1Objs.load(std::memory_order_relaxed) >= 16;
        if (ShouldSave) {
            rustc_lazy_jit_rt_save_cache(Rt, Rt->CachePath.c_str());
        }
    }
    if (getenv("RUSTC_FAST_LAZY_JIT_STATS") && getenv("RUSTC_FAST_LAZY_JIT_STATS")[0] == '1') {
        rustc_lazy_jit_rt_print_stats(Rt);
        if (Rt->CacheMode) {
            fprintf(stderr,
                    "[rustc-jit] cache_hit=true cached_objs=%u tier1_cached=%u "
                    "tier1_hits=%llu tier1_misses=%llu | "
                    "cache_read=%.2fms add_objs=%.2fms tier1_link=%.2fms main_exec=%.2fms\n",
                    Rt->CachedObjsCount,
                    Rt->CachedTier1Count,
                    (unsigned long long)Rt->Tier1CacheHits.load(),
                    (unsigned long long)Rt->Tier1CacheMisses.load(),
                    Rt->CacheReadUs.load() / 1000.0,
                    Rt->CacheAddObjsUs.load() / 1000.0,
                    Rt->Tier1LinkUs.load() / 1000.0,
                    Rt->MainExecUs.load() / 1000.0);
        }
    }
    bool AttachStarted = false;
    {
        std::lock_guard<std::mutex> AL(Rt->Attach.Mu);
        AttachStarted = Rt->Attach.Started;
    }
    if (AttachStarted && Rt->Attach.CompilerThread.joinable()) {
        if (Rt->ResolveStubCb) {
            /* Shutdown sentinel: name == nullptr */
            Rt->ResolveStubCb(Rt->CbCtx, 0, nullptr, 0);
            Rt->Attach.CompilerThread.join();
        } else {
            /* Detached background thread (e.g. progress ticker) triggered lazy attach
             * while main() was already exiting; detach so we don't deadlock on join(). */
            Rt->Attach.CompilerThread.detach();
        }
    }
    /* Intentionally keep Rt->JIT mapped until OS process teardown so any
     * atexit() or __cxa_thread_atexit destructors registered by JITted Rust
     * code (e.g. thread_local!) execute safely after main() returns. */
    if (g_active_rt == Rt) g_active_rt = nullptr;
}

extern "C" void rustc_lazy_jit_rt_shutdown_active(void) {
    if (RustcLazyJitRt *Active = g_active_rt) {
        rustc_lazy_jit_rt_destroy(Active);
    }
}

static int add_object_impl(RustcLazyJitRt *Rt,
                           const uint8_t *Buf,
                           size_t Len,
                           const char *Name,
                           bool MarkDirty) {
    if (!Rt || !Buf || Len == 0)
        return -1;
    std::lock_guard<std::recursive_mutex> Lock(Rt->JitMu);
    std::string ObjName = Name ? std::string(Name) : std::string("lazy_jit_obj");
    auto MB = MemoryBuffer::getMemBufferCopy(
        StringRef(reinterpret_cast<const char *>(Buf), Len), ObjName);
    Error Err = Rt->JIT->addObjectFile(*Rt->CodeJD, std::move(MB));
    if (Err) {
        std::string Msg = toString(std::move(Err));
        fprintf(stderr, "[rustc-jit] addObjectFile(%s) failed: %s\n",
                ObjName.c_str(), Msg.c_str());
        return -1;
    }
    Rt->RecordedObjs.push_back(RecordedObj{
        std::move(ObjName),
        std::vector<uint8_t>(Buf, Buf + Len),
    });
    if (MarkDirty) {
        Rt->NewTier0Objs.fetch_add(1, std::memory_order_relaxed);
        Rt->CacheDirty = true;
    }
    Rt->ObjectsAdded.fetch_add(1, std::memory_order_relaxed);
    return 0;
}

extern "C" int rustc_lazy_jit_rt_add_object(RustcLazyJitRt *Rt,
                                       const uint8_t *Buf,
                                       size_t Len,
                                       const char *Name) {
    return add_object_impl(Rt, Buf, Len, Name, /*MarkDirty=*/true);
}

extern "C" int rustc_lazy_jit_rt_is_defined(RustcLazyJitRt *Rt, const char *Name) {
    if (!Rt || !Name)
        return 0;
    std::lock_guard<std::recursive_mutex> Lock(Rt->JitMu);
    if (Rt->CompiledSyms.count(Name))
        return 1;
    auto &ES = Rt->JIT->getExecutionSession();
    auto FlagsOrErr = ES.lookupFlags(
        LookupKind::Static,
        JITDylibSearchOrder{{Rt->CodeJD, JITDylibLookupFlags::MatchAllSymbols}},
        SymbolLookupSet(Rt->JIT->mangleAndIntern(Name),
                        SymbolLookupFlags::WeaklyReferencedSymbol));
    if (!FlagsOrErr) {
        consumeError(FlagsOrErr.takeError());
        return 0;
    }
    return FlagsOrErr->empty() ? 0 : 1;
}

extern "C" void *rustc_lazy_jit_rt_lookup(RustcLazyJitRt *Rt, const char *Name) {
    if (!Rt || !Name)
        return nullptr;
    std::lock_guard<std::recursive_mutex> Lock(Rt->JitMu);
    auto &ES = Rt->JIT->getExecutionSession();
    auto SymOrErr = ES.lookup(
        JITDylibSearchOrder{
            {Rt->CodeJD, JITDylibLookupFlags::MatchAllSymbols},
            {&Rt->JIT->getMainJITDylib(), JITDylibLookupFlags::MatchExportedSymbolsOnly}},
        Rt->JIT->mangleAndIntern(Name));
    if (!SymOrErr) {
        std::string Msg = toString(SymOrErr.takeError());
        fprintf(stderr, "[rustc-jit] lookup(%s) failed: %s\n", Name, Msg.c_str());
        return nullptr;
    }
    void *Addr = SymOrErr->getAddress().toPtr<void *>();
    Rt->CompiledSyms[Name] = Addr;
    static bool Trace = (getenv("RUSTC_FAST_LAZY_JIT_TRACE") && getenv("RUSTC_FAST_LAZY_JIT_TRACE")[0] == '1');
    if (Trace) {
        fprintf(stderr, "[lazy_jit-sym] %p %s\n", Addr, Name);
    }
    return Addr;
}

extern "C" void *rustc_lazy_jit_rt_get_or_create_stub(RustcLazyJitRt *Rt,
                                                 const char *Name,
                                                 size_t Len,
                                                 uint32_t *OutStubId) {
    if (!Rt || !Name)
        return nullptr;
    std::lock_guard<std::recursive_mutex> Lock(Rt->JitMu);
    std::string Key(Name, Len);
    auto It = Rt->NameToStub.find(Key);
    if (It != Rt->NameToStub.end()) {
        uint32_t Id = It->second;
        if (OutStubId) *OutStubId = Id;
        return Rt->Stubs.stubAddr(Id);
    }
    uint32_t Id = 0;
    void *Addr = Rt->Stubs.allocStub(&Id);
    if (!Addr)
        return nullptr;
    if (Id >= Rt->StubToName.size())
        Rt->StubToName.resize(Id + 1);
    Rt->StubToName[Id] = Key;
    Rt->KnownLazyFnSyms.insert(Key);
    if (Rt->CanonStubsJD) {
        SymbolMap CanonSym;
        CanonSym[Rt->JIT->mangleAndIntern(Key)] = ExecutorSymbolDef(
            ExecutorAddr::fromPtr(Addr), JITSymbolFlags::Exported);
        if (Error Err = Rt->CanonStubsJD->define(absoluteSymbols(std::move(CanonSym)))) {
            consumeError(std::move(Err));
        }
    }
    Rt->NameToStub.emplace(std::move(Key), Id);
    Rt->StubsCreated.fetch_add(1, std::memory_order_relaxed);
    if (OutStubId) *OutStubId = Id;
    return Addr;
}

extern "C" void rustc_lazy_jit_rt_patch_stub(RustcLazyJitRt *Rt, uint32_t StubId, void *Addr) {
    if (!Rt) return;
    Rt->Stubs.patch(StubId, Addr);
}

extern "C" void rustc_lazy_jit_rt_patch_stub_by_name(RustcLazyJitRt *Rt,
                                                const char *Name,
                                                size_t Len,
                                                void *Addr) {
    if (!Rt || !Name || !Addr) return;
    std::lock_guard<std::recursive_mutex> Lock(Rt->JitMu);
    std::string Key(Name, Len);
    Rt->CompiledSyms[Key] = Addr;
    auto It = Rt->NameToStub.find(Key);
    if (It != Rt->NameToStub.end()) {
        Rt->Stubs.patch(It->second, Addr);
    }
}

extern "C" void rustc_lazy_jit_rt_register_osr_module(RustcLazyJitRt *Rt, const void *ModDesc) {
    if (!Rt || !ModDesc) return;
    const auto *Desc = static_cast<const RustcJitModuleDesc *>(ModDesc);
    RustcJitRegisterModFn RegFn = nullptr;
    {
        std::lock_guard<std::mutex> Lock(Rt->Osr.Mu);
        Rt->Osr.AllMods.push_back(Desc);
        if (Rt->Osr.State.load(std::memory_order_acquire) == 1) {
            RegFn = Rt->Osr.RegisterModFn;
        }
    }
    if (RegFn) RegFn(Desc);
}

extern "C" void rustc_lazy_jit_rt_set_entry_meta(RustcLazyJitRt *Rt,
                                            const char *StartSym,
                                            const char *MainSym,
                                            uint8_t Sigpipe) {
    if (!Rt) return;
    std::lock_guard<std::recursive_mutex> Lock(Rt->JitMu);
    if (StartSym) Rt->StartSym = StartSym;
    if (MainSym) Rt->MainSym = MainSym;
    Rt->Sigpipe = Sigpipe;
}

extern "C" void rustc_lazy_jit_rt_attach_callbacks(RustcLazyJitRt *Rt,
                                              RustcLazyJitResolveStubCb ResolveStubCb,
                                              RustcLazyJitIsLazySymCb IsLazySymCb,
                                              RustcLazyJitResolveStaticCb ResolveStaticCb,
                                              void *Ctx) {
    if (!Rt) return;
    {
        std::lock_guard<std::recursive_mutex> Lock(Rt->JitMu);
        Rt->ResolveStubCb = ResolveStubCb;
        Rt->IsLazySymCb = IsLazySymCb;
        Rt->ResolveStaticCb = ResolveStaticCb;
        Rt->CbCtx = Ctx;
    }
    {
        std::lock_guard<std::mutex> Lock(Rt->Attach.Mu);
        Rt->Attach.Ready = true;
    }
    Rt->Attach.CV.notify_all();
}

static bool run_cmd_quiet(const char *const *Argv, bool Quiet = true);

#ifdef __APPLE__
static bool weaken_macho_obj(const std::string &InPath, const std::string &OutPath) {
    FILE *InF = fopen(InPath.c_str(), "rb");
    if (!InF) return false;
    fseek(InF, 0, SEEK_END);
    long Sz = ftell(InF);
    fseek(InF, 0, SEEK_SET);
    if (Sz < static_cast<long>(sizeof(struct mach_header_64))) {
        fclose(InF);
        return false;
    }
    std::vector<uint8_t> Buf(static_cast<size_t>(Sz));
    if (fread(Buf.data(), 1, Buf.size(), InF) != Buf.size()) {
        fclose(InF);
        return false;
    }
    fclose(InF);

    auto *MH = reinterpret_cast<struct mach_header_64 *>(Buf.data());
    if (MH->magic != MH_MAGIC_64) return false;
    size_t Off = sizeof(struct mach_header_64);
    for (uint32_t ci = 0; ci < MH->ncmds; ++ci) {
        if (Off + sizeof(struct load_command) > Buf.size()) break;
        auto *LC = reinterpret_cast<struct load_command *>(Buf.data() + Off);
        if (LC->cmdsize < sizeof(struct load_command) || Off + LC->cmdsize > Buf.size()) break;
        if (LC->cmd == LC_SYMTAB && LC->cmdsize >= sizeof(struct symtab_command)) {
            auto *SC = reinterpret_cast<struct symtab_command *>(LC);
            if (static_cast<size_t>(SC->symoff) +
                    static_cast<size_t>(SC->nsyms) * sizeof(struct nlist_64) <= Buf.size()) {
                auto *Syms = reinterpret_cast<struct nlist_64 *>(Buf.data() + SC->symoff);
                for (uint32_t k = 0; k < SC->nsyms; ++k) {
                    if ((Syms[k].n_type & N_STAB) != 0) continue;
                    if ((Syms[k].n_type & N_EXT) != 0 &&
                        (Syms[k].n_type & N_TYPE) == N_SECT) {
                        Syms[k].n_desc |= N_WEAK_DEF;
                    }
                }
            }
        }
        Off += LC->cmdsize;
    }

    FILE *OutF = fopen(OutPath.c_str(), "wb");
    if (!OutF) return false;
    bool Ok = (fwrite(Buf.data(), 1, Buf.size(), OutF) == Buf.size());
    fclose(OutF);
    return Ok;
}
#endif

static bool coalesce_objs_relocatable(const std::vector<RecordedObj> &Objs,
                                      std::vector<uint8_t> &OutMerged) {
    if (Objs.size() <= 1) return false;
    if (getenv("RUSTC_FAST_LAZY_JIT_NO_COALESCE") && getenv("RUSTC_FAST_LAZY_JIT_NO_COALESCE")[0] == '1') {
        return false;
    }

    char DirTmpl[] = "/tmp/rljit_merge_XXXXXX";
    char *Dir = mkdtemp(DirTmpl);
    if (!Dir) return false;
    std::string DirStr(Dir);

    std::string RspPath = DirStr + "/objs.rsp";
    std::string OutPath = DirStr + "/merged.o";
    FILE *Rsp = fopen(RspPath.c_str(), "wb");
    if (!Rsp) {
        rmdir(DirStr.c_str());
        return false;
    }

    bool MergeOntoExisting = (Objs[0].Name == "lazy_jit_merged");
    bool WriteOk = true;
    for (size_t i = 0; i < Objs.size(); ++i) {
        std::string P = DirStr + "/" + std::to_string(i) + ".o";
        FILE *OF = fopen(P.c_str(), "wb");
        if (!OF || fwrite(Objs[i].Bytes.data(), 1, Objs[i].Bytes.size(), OF) != Objs[i].Bytes.size()) {
            if (OF) fclose(OF);
            WriteOk = false;
            break;
        }
        fclose(OF);
        if (MergeOntoExisting && i > 0) {
            std::string WP = DirStr + "/" + std::to_string(i) + ".w.o";
#ifdef __APPLE__
            if (weaken_macho_obj(P, WP)) {
                rename(WP.c_str(), P.c_str());
            } else {
                unlink(WP.c_str());
            }
#else
            const char *Oc1[] = {"llvm-objcopy", "--weaken", P.c_str(), WP.c_str(), nullptr};
            const char *Oc2[] = {"objcopy", "--weaken", P.c_str(), WP.c_str(), nullptr};
            if (run_cmd_quiet(Oc1, true) || run_cmd_quiet(Oc2, true)) {
                rename(WP.c_str(), P.c_str());
            } else {
                unlink(WP.c_str());
            }
#endif
        }
        fprintf(Rsp, "%s\n", P.c_str());
    }
    fclose(Rsp);

    bool MergedOk = false;
    if (WriteOk) {
#ifdef __APPLE__
        const char *Argv[] = {"ld", "-r", "-arch", "arm64", "-filelist", RspPath.c_str(),
                              "-o", OutPath.c_str(), nullptr};
        if (run_cmd_quiet(Argv, true)) {
            struct stat St{};
            if (stat(OutPath.c_str(), &St) == 0 && St.st_size > 0) {
                FILE *MF = fopen(OutPath.c_str(), "rb");
                if (MF) {
                    OutMerged.resize(static_cast<size_t>(St.st_size));
                    if (fread(OutMerged.data(), 1, OutMerged.size(), MF) == OutMerged.size()) {
                        MergedOk = true;
                    } else {
                        OutMerged.clear();
                    }
                    fclose(MF);
                }
            }
        }
#else
        std::string AtRsp = "@" + RspPath;
        const char *Linkers[] = {"ld.lld", "ld", nullptr};
        for (int li = 0; Linkers[li] && !MergedOk; ++li) {
            pid_t Pid = fork();
            if (Pid == 0) {
                FILE *NullF = fopen("/dev/null", "wb");
                if (NullF) {
                    dup2(fileno(NullF), STDOUT_FILENO);
                    dup2(fileno(NullF), STDERR_FILENO);
                    fclose(NullF);
                }
                const char *Argv[] = {
                    Linkers[li], "-r", "-o", OutPath.c_str(), AtRsp.c_str(), nullptr};
                execvp(Linkers[li], const_cast<char *const *>(Argv));
                _exit(127);
            } else if (Pid > 0) {
                int Status = 0;
                if (waitpid(Pid, &Status, 0) == Pid && WIFEXITED(Status) && WEXITSTATUS(Status) == 0) {
                    struct stat St{};
                    if (stat(OutPath.c_str(), &St) == 0 && St.st_size > 0) {
                        FILE *MF = fopen(OutPath.c_str(), "rb");
                        if (MF) {
                            OutMerged.resize(static_cast<size_t>(St.st_size));
                            if (fread(OutMerged.data(), 1, OutMerged.size(), MF) == OutMerged.size()) {
                                MergedOk = true;
                            } else {
                                OutMerged.clear();
                            }
                            fclose(MF);
                        }
                    }
                }
            }
        }
#endif
    }

    for (size_t i = 0; i < Objs.size(); ++i) {
        std::string P = DirStr + "/" + std::to_string(i) + ".o";
        unlink(P.c_str());
    }
    unlink(RspPath.c_str());
    unlink(OutPath.c_str());
    rmdir(DirStr.c_str());
    return MergedOk;
}

static bool run_cmd_quiet(const char *const *Argv, bool Quiet) {
    pid_t Pid = fork();
    if (Pid == 0) {
        if (Quiet) {
            FILE *NullF = fopen("/dev/null", "wb");
            if (NullF) {
                dup2(fileno(NullF), STDOUT_FILENO);
                dup2(fileno(NullF), STDERR_FILENO);
                fclose(NullF);
            }
        }
        execvp(Argv[0], const_cast<char *const *>(Argv));
        _exit(127);
    } else if (Pid > 0) {
        int Status = 0;
        return waitpid(Pid, &Status, 0) == Pid && WIFEXITED(Status) && WEXITSTATUS(Status) == 0;
    }
    return false;
}

static bool scan_elf_obj_syms(const std::string &Path,
                              std::unordered_set<std::string> &Defined,
                              std::unordered_set<std::string> &Undef) {
    auto BinOrErr = object::ObjectFile::createObjectFile(Path);
    if (!BinOrErr) {
        consumeError(BinOrErr.takeError());
        return false;
    }
    auto *Obj = BinOrErr->getBinary();
    bool IsElf = isa<object::ELFObjectFileBase>(Obj);
    for (const object::SymbolRef &Sym : Obj->symbols()) {
        auto FlagsOrErr = Sym.getFlags();
        if (!FlagsOrErr) {
            consumeError(FlagsOrErr.takeError());
            continue;
        }
        uint32_t Flags = *FlagsOrErr;
        auto NameOrErr = Sym.getName();
        if (!NameOrErr) {
            consumeError(NameOrErr.takeError());
            continue;
        }
        StringRef SN = strip_macho_prefix(*NameOrErr);
        if (SN.empty()) continue;
        if (Flags & object::SymbolRef::SF_Undefined) {
            Undef.insert(SN.str());
        } else {
            if (IsElf) {
                object::ELFSymbolRef ESym(Sym);
                if (ESym.getBinding() == STB_LOCAL) continue;
            } else if (!(Flags & object::SymbolRef::SF_Global)) {
                continue;
            }
            Defined.insert(SN.str());
        }
    }
    return true;
}

static void build_native_so_cache(RustcLazyJitRt *Rt,
                                  const char *CachePath,
                                  const struct stat &ExeSt) {
    if (getenv("RUSTC_FAST_LAZY_JIT_NO_SO") && getenv("RUSTC_FAST_LAZY_JIT_NO_SO")[0] == '1') {
        return;
    }
    if (!Rt || Rt->RecordedObjs.empty()) {
        return;
    }
    bool Stats = (getenv("RUSTC_FAST_LAZY_JIT_STATS") && getenv("RUSTC_FAST_LAZY_JIT_STATS")[0] == '1');
    auto T0 = std::chrono::steady_clock::now();

    std::string CacheStr(CachePath);
    std::string BaseStr = CacheStr;
    const std::string Suffix = ".jit.cache";
    if (BaseStr.size() > Suffix.size() &&
        BaseStr.compare(BaseStr.size() - Suffix.size(), Suffix.size(), Suffix) == 0) {
        BaseStr.resize(BaseStr.size() - Suffix.size());
    }
#ifdef __APPLE__
    std::string SoPath = BaseStr + ".jit.dylib";
    std::string SoTmp = SoPath + ".tmp." + std::to_string(getpid());
    std::string MetaPath = BaseStr + ".jit.dylib.meta";
    std::string MetaTmp = MetaPath + ".tmp." + std::to_string(getpid());
#else
    std::string SoPath = BaseStr + ".jit.so";
    std::string SoTmp = SoPath + ".tmp." + std::to_string(getpid());
    std::string MetaPath = BaseStr + ".jit.so.meta";
    std::string MetaTmp = MetaPath + ".tmp." + std::to_string(getpid());
#endif

    char DirTmpl[] = "/tmp/rljit_so_XXXXXX";
    char *Dir = mkdtemp(DirTmpl);
    if (!Dir) return;
    std::string DirStr(Dir);
    std::vector<std::string> TempFiles;

    auto writeBytes = [&](const std::string &P, const uint8_t *Data, size_t Len) -> bool {
        FILE *F = fopen(P.c_str(), "wb");
        if (!F) return false;
        bool Ok = (fwrite(Data, 1, Len, F) == Len);
        fclose(F);
        TempFiles.push_back(P);
        return Ok;
    };

    std::vector<std::string> WeakPaths;
    WeakPaths.reserve(Rt->RecordedObjs.size());
    std::string Tier1Path = DirStr + "/tier1.o";
    std::string StubsSPath = DirStr + "/stubs.S";
    std::string StubsOPath = DirStr + "/stubs.o";

    /* Weaken all Tier-0 symbols across all recorded objects so strong Tier-1 -O2
     * functions override them directly, and mold -z muldefs merges miss objects cleanly! */
    bool Ok = true;
    for (size_t oi = 0; oi < Rt->RecordedObjs.size() && Ok; ++oi) {
        std::string OrigP = DirStr + "/t0_" + std::to_string(oi) + ".o";
        std::string WeakP = DirStr + "/t0w_" + std::to_string(oi) + ".o";
        Ok = writeBytes(OrigP, Rt->RecordedObjs[oi].Bytes.data(), Rt->RecordedObjs[oi].Bytes.size());
        if (Ok) {
#ifdef __APPLE__
            Ok = weaken_macho_obj(OrigP, WeakP);
#else
            const char *ObjCopy1[] = {"llvm-objcopy", "--weaken", OrigP.c_str(), WeakP.c_str(), nullptr};
            const char *ObjCopy2[] = {"objcopy", "--weaken", OrigP.c_str(), WeakP.c_str(), nullptr};
            Ok = run_cmd_quiet(ObjCopy1, !Stats) || run_cmd_quiet(ObjCopy2, !Stats);
#endif
            if (Ok) {
                TempFiles.push_back(WeakP);
                WeakPaths.push_back(std::move(WeakP));
            } else if (Stats) {
                fprintf(stderr, "[rustc-jit] so-cache: weaken failed on obj %zu\n", oi);
            }
        }
    }

    bool HasTier1 = false;
    size_t Tier1Count = 0;
    if (Ok && !Rt->RecordedTier1Objs.empty()) {
        std::string RspPath = DirStr + "/t1.rsp";
        FILE *Rsp = fopen(RspPath.c_str(), "wb");
        if (Rsp) {
            TempFiles.push_back(RspPath);
            std::unordered_set<std::string> SeenT1;
            std::unordered_set<std::string> SeenT1Entry;
            bool T1WriteOk = true;
            for (size_t i = 0; i < Rt->RecordedTier1Objs.size(); ++i) {
                const RecordedTier1Obj &T1 = Rt->RecordedTier1Objs[i];
                std::string K = make_tier1_key(T1.IsOsr != 0, T1.FnName.c_str(), T1.HeaderBBIdx);
                if (!SeenT1.insert(K).second) continue;
                if (!SeenT1Entry.insert(T1.EntryName).second) continue;
                std::string P = DirStr + "/t1_" + std::to_string(i) + ".o";
                if (!writeBytes(P, T1.Bytes.data(), T1.Bytes.size())) {
                    T1WriteOk = false;
                    break;
                }
                fprintf(Rsp, "%s\n", P.c_str());
                ++Tier1Count;
            }
            fclose(Rsp);
            if (T1WriteOk && Tier1Count > 0) {
#ifdef __APPLE__
                const char *LdArgs[] = {"ld", "-r", "-arch", "arm64", "-filelist", RspPath.c_str(),
                                        "-o", Tier1Path.c_str(), nullptr};
                if (run_cmd_quiet(LdArgs, !Stats)) {
#else
                std::string AtRsp = "@" + RspPath;
                const char *LldArgs[] = {"ld.lld", "-r", "-o", Tier1Path.c_str(), AtRsp.c_str(), nullptr};
                const char *LdArgs[] = {"ld", "-r", "-o", Tier1Path.c_str(), AtRsp.c_str(), nullptr};
                if (run_cmd_quiet(LldArgs, !Stats) || run_cmd_quiet(LdArgs, !Stats)) {
#endif
                    HasTier1 = true;
                    TempFiles.push_back(Tier1Path);
                } else {
                    if (Stats) {
                        fprintf(stderr, "[rustc-jit] so-cache: tier1 ld -r failed (count=%zu)\n", Tier1Count);
                    }
                    Ok = false;
                }
            }
        }
    }

    std::unordered_set<std::string> Defined;
    std::unordered_set<std::string> Undef;
    if (Ok) {
        for (const std::string &WP : WeakPaths) {
            if (!scan_elf_obj_syms(WP, Defined, Undef)) {
                Ok = false;
                break;
            }
        }
        if (Ok && HasTier1) {
            Ok = scan_elf_obj_syms(Tier1Path, Defined, Undef);
        }
    }

    size_t ExeSymCount = 0;
    size_t LazySymCount = 0;
    size_t OsrWiredCount = 0;
    if (Ok) {
        std::vector<std::string> ExeSyms;
        std::vector<std::string> LazySyms;
        std::unordered_set<std::string> LazySet;
        bool HasNonFuncExeSym = false;
        for (const std::string &S : Undef) {
            if (Defined.count(S)) continue;
            if (S.empty() || S.rfind("llvm.", 0) == 0 ||
                S.find('@') != std::string::npos || S.find('"') != std::string::npos ||
                S == "_GLOBAL_OFFSET_TABLE_" || S == "__tls_get_addr" ||
                S == "_tlv_bootstrap" || S == "tlv_bootstrap" ||
                S == "__rustc_osr_enter" || S == "__rustc_jit_compile_fn" ||
                S == "__rustc_lazy_jit_so_lazy_trampoline") {
                continue;
            }
            if (!Rt->SoMissMode && Rt->HostDlsymCb && Rt->HostDlsymCb(S.c_str())) continue;
            if (dlsym(RTLD_DEFAULT, S.c_str())) continue;
            if (lookup_exe_symtab(Rt, S)) {
                auto FIt = Rt->ExeSymIsFunc.find(S);
                if (FIt == Rt->ExeSymIsFunc.end() || !FIt->second) {
                    if (Stats) {
                        fprintf(stderr, "[rustc-jit] so-cache: skipping .so due to hidden exe data sym %s\n",
                                S.c_str());
                    }
                    HasNonFuncExeSym = true;
                    break;
                }
                ExeSyms.push_back(S);
            } else {
                LazySyms.push_back(S);
                LazySet.insert(S);
            }
        }
        if (HasNonFuncExeSym) {
            Ok = false;
        }
        if (Ok && !Defined.count(Rt->StartSym) && !LazySet.count(Rt->StartSym)) {
            LazySyms.push_back(Rt->StartSym);
            LazySet.insert(Rt->StartSym);
        }
        if (Ok && !Defined.count(Rt->MainSym) && !LazySet.count(Rt->MainSym)) {
            LazySyms.push_back(Rt->MainSym);
            LazySet.insert(Rt->MainSym);
        }
        ExeSymCount = ExeSyms.size();
        LazySymCount = LazySyms.size();

        if (Ok) {
            FILE *SF = fopen(StubsSPath.c_str(), "wb");
            if (!SF) {
                Ok = false;
            } else {
                TempFiles.push_back(StubsSPath);
#if defined(__APPLE__) && defined(__aarch64__)
                fprintf(SF, ".section __DATA,__data\n.p2align 3\n");
                fprintf(SF, ".globl ___rljit_so_start_ptr\n___rljit_so_start_ptr: .quad _%s\n",
                        Rt->StartSym.c_str());
                fprintf(SF, ".globl ___rljit_so_main_ptr\n___rljit_so_main_ptr: .quad _%s\n",
                        Rt->MainSym.c_str());
                fprintf(SF, ".globl ___rljit_so_exe_count\n___rljit_so_exe_count: .quad %zu\n", ExeSyms.size());
                fprintf(SF, ".globl ___rljit_so_exe_got\n___rljit_so_exe_got:\n");
                for (size_t j = 0; j < ExeSyms.size(); ++j) {
                    fprintf(SF, "Lexe_got_%zu: .quad 0\n", j);
                }
                fprintf(SF, ".globl ___rljit_so_exe_names\n___rljit_so_exe_names:\n");
                for (size_t j = 0; j < ExeSyms.size(); ++j) {
                    fprintf(SF, "  .quad Lexe_s%zu\n", j);
                }

                fprintf(SF, ".globl ___rljit_so_lazy_count\n___rljit_so_lazy_count: .quad %zu\n", LazySyms.size());
                fprintf(SF, ".globl ___rljit_so_lazy_got\n___rljit_so_lazy_got:\n");
                for (size_t i = 0; i < LazySyms.size(); ++i) {
                    fprintf(SF, "Llazy_got_%zu: .quad Llazy_slow_%zu\n", i, i);
                }
                fprintf(SF, ".globl ___rljit_so_lazy_names\n___rljit_so_lazy_names:\n");
                for (size_t i = 0; i < LazySyms.size(); ++i) {
                    fprintf(SF, "  .quad Llazy_s%zu\n", i);
                }

                fprintf(SF, ".section __TEXT,__cstring,cstring_literals\n");
                for (size_t j = 0; j < ExeSyms.size(); ++j) {
                    fprintf(SF, "Lexe_s%zu: .asciz \"%s\"\n", j, ExeSyms[j].c_str());
                }
                for (size_t i = 0; i < LazySyms.size(); ++i) {
                    fprintf(SF, "Llazy_s%zu: .asciz \"%s\"\n", i, LazySyms[i].c_str());
                }

                fprintf(SF, ".section __TEXT,__text,regular,pure_instructions\n.p2align 2\n");
                /* Strong 1-instruction Tier-1 -O2 trampolines override weakened Tier-0 cleanly in ld64! */
                if (HasTier1) {
                    std::unordered_set<std::string> WiredFns;
                    for (const RecordedTier1Obj &T1 : Rt->RecordedTier1Objs) {
                        if (T1.IsOsr) continue;
                        if (!WiredFns.insert(T1.FnName).second) continue;
                        if (Defined.count(T1.EntryName)) {
                            fprintf(SF, ".globl _%s\n_%s:\n  b _%s\n",
                                    T1.FnName.c_str(), T1.FnName.c_str(), T1.EntryName.c_str());
                        }
                    }
                }
                for (size_t j = 0; j < ExeSyms.size(); ++j) {
                    fprintf(SF,
                            ".globl _%s\n_%s:\n"
                            "  adrp x16, Lexe_got_%zu@PAGE\n"
                            "  ldr  x16, [x16, Lexe_got_%zu@PAGEOFF]\n"
                            "  br   x16\n",
                            ExeSyms[j].c_str(), ExeSyms[j].c_str(), j, j);
                }
                for (size_t i = 0; i < LazySyms.size(); ++i) {
                    fprintf(SF,
                            ".globl _%s\n_%s:\n"
                            "  adrp x16, Llazy_got_%zu@PAGE\n"
                            "  ldr  x16, [x16, Llazy_got_%zu@PAGEOFF]\n"
                            "  br   x16\n",
                            LazySyms[i].c_str(), LazySyms[i].c_str(), i, i);
                    uint32_t Lo = static_cast<uint32_t>(i & 0xFFFFu);
                    uint32_t Hi = static_cast<uint32_t>((i >> 16) & 0xFFFFu);
                    fprintf(SF,
                            "Llazy_slow_%zu:\n"
                            "  movz x16, #%u\n",
                            i, Lo);
                    if (Hi != 0) {
                        fprintf(SF, "  movk x16, #%u, lsl #16\n", Hi);
                    }
                    fprintf(SF,
                            "  adrp x17, ___rustc_lazy_jit_so_lazy_trampoline@GOTPAGE\n"
                            "  ldr  x17, [x17, ___rustc_lazy_jit_so_lazy_trampoline@GOTPAGEOFF]\n"
                            "  br   x17\n");
                }

                fprintf(SF, ".p2align 2\nLinit_osr:\n");
                if (HasTier1) {
                    std::unordered_set<std::string> WiredDescs;
                    for (const RecordedTier1Obj &T1 : Rt->RecordedTier1Objs) {
                        if (!T1.IsOsr) continue;
                        std::string DescName = "__rjosr_d_" + std::to_string(T1.HeaderBBIdx) + "_" + T1.FnName;
                        if (!WiredDescs.insert(DescName).second) continue;
                        if (Defined.count(DescName) && Defined.count(T1.EntryName)) {
                            fprintf(SF,
                                    "  adrp x0, _%s@GOTPAGE\n"
                                    "  ldr  x0, [x0, _%s@GOTPAGEOFF]\n"
                                    "  adrp x1, _%s@GOTPAGE\n"
                                    "  ldr  x1, [x1, _%s@GOTPAGEOFF]\n"
                                    "  str  x0, [x1, #0]\n"
                                    "  mov  w2, #1\n"
                                    "  str  w2, [x1, #8]\n"
                                    "  mov  w2, #2\n"
                                    "  str  w2, [x1, #12]\n",
                                    T1.EntryName.c_str(), T1.EntryName.c_str(),
                                    DescName.c_str(), DescName.c_str());
                            ++OsrWiredCount;
                        }
                    }
                }
                fprintf(SF, "  ret\n");
                fprintf(SF, ".section __DATA,__mod_init_func,mod_init_funcs\n.p2align 3\n  .quad Linit_osr\n");
#else
                fprintf(SF, ".section .data\n.p2align 3\n");
                fprintf(SF, ".globl __rljit_so_start_ptr\n__rljit_so_start_ptr: .quad %s\n",
                        Rt->StartSym.c_str());
                fprintf(SF, ".globl __rljit_so_main_ptr\n__rljit_so_main_ptr: .quad %s\n",
                        Rt->MainSym.c_str());
                fprintf(SF, ".globl __rljit_so_exe_count\n__rljit_so_exe_count: .quad %zu\n", ExeSyms.size());
                fprintf(SF, ".globl __rljit_so_exe_got\n__rljit_so_exe_got:\n.Lexe_got:\n");
                if (!ExeSyms.empty()) {
                    fprintf(SF, "  .zero %zu\n", ExeSyms.size() * 8);
                }
                fprintf(SF, ".globl __rljit_so_exe_names\n__rljit_so_exe_names:\n");
                for (size_t j = 0; j < ExeSyms.size(); ++j) {
                    fprintf(SF, "  .quad .Lexe_s%zu\n", j);
                }

                fprintf(SF, ".globl __rljit_so_lazy_count\n__rljit_so_lazy_count: .quad %zu\n", LazySyms.size());
                fprintf(SF, ".globl __rljit_so_lazy_got\n__rljit_so_lazy_got:\n.Llazy_got:\n");
                for (size_t i = 0; i < LazySyms.size(); ++i) {
                    fprintf(SF, "  .quad .Llazy_slow_%zu\n", i);
                }
                fprintf(SF, ".globl __rljit_so_lazy_names\n__rljit_so_lazy_names:\n");
                for (size_t i = 0; i < LazySyms.size(); ++i) {
                    fprintf(SF, "  .quad .Llazy_s%zu\n", i);
                }

                fprintf(SF, ".section .rodata\n");
                for (size_t j = 0; j < ExeSyms.size(); ++j) {
                    fprintf(SF, ".Lexe_s%zu: .asciz \"%s\"\n", j, ExeSyms[j].c_str());
                }
                for (size_t i = 0; i < LazySyms.size(); ++i) {
                    fprintf(SF, ".Llazy_s%zu: .asciz \"%s\"\n", i, LazySyms[i].c_str());
                }

                fprintf(SF, ".section .text\n");
                for (size_t j = 0; j < ExeSyms.size(); ++j) {
                    fprintf(SF, ".globl %s\n.type %s, @function\n%s:\n  jmp *.Lexe_got+%zu(%%rip)\n",
                            ExeSyms[j].c_str(), ExeSyms[j].c_str(), ExeSyms[j].c_str(), j * 8);
                }
                for (size_t i = 0; i < LazySyms.size(); ++i) {
                    fprintf(SF, ".globl %s\n.type %s, @function\n%s:\n  jmp *.Llazy_got+%zu(%%rip)\n",
                            LazySyms[i].c_str(), LazySyms[i].c_str(), LazySyms[i].c_str(), i * 8);
                    fprintf(SF, ".Llazy_slow_%zu:\n  pushq $%zu\n  jmp __rustc_lazy_jit_so_lazy_trampoline@PLT\n", i, i);
                }

                /* Pre-wire all cached Tier-1 OSR loops in .init_array so OSR enters on iter #1! */
                fprintf(SF, ".p2align 4\n.Linit_osr:\n");
                if (HasTier1) {
                    std::unordered_set<std::string> WiredDescs;
                    for (const RecordedTier1Obj &T1 : Rt->RecordedTier1Objs) {
                        if (!T1.IsOsr) continue;
                        std::string DescName = "__rjosr_d_" + std::to_string(T1.HeaderBBIdx) + "_" + T1.FnName;
                        if (!WiredDescs.insert(DescName).second) continue;
                        if (Defined.count(DescName) && Defined.count(T1.EntryName)) {
                            fprintf(SF,
                                    "  movq %s@GOTPCREL(%%rip), %%rax\n"
                                    "  leaq %s(%%rip), %%rcx\n"
                                    "  movq %%rax, 0(%%rcx)\n"
                                    "  movl $1, 8(%%rcx)\n"
                                    "  movl $2, 12(%%rcx)\n",
                                    T1.EntryName.c_str(), DescName.c_str());
                            ++OsrWiredCount;
                        }
                    }
                }
                fprintf(SF, "  ret\n");
                fprintf(SF, ".section .init_array,\"aw\",@init_array\n.p2align 3\n  .quad .Linit_osr\n");
                fprintf(SF, ".section .note.GNU-stack,\"\",@progbits\n");
#endif
                fclose(SF);
            }
        }
    }

    if (Ok) {
#if defined(__APPLE__) && defined(__aarch64__)
        const char *AsArgs[] = {"clang", "-c", "-arch", "arm64", "-o", StubsOPath.c_str(), StubsSPath.c_str(), nullptr};
#else
        const char *AsArgs[] = {"as", "--64", "-o", StubsOPath.c_str(), StubsSPath.c_str(), nullptr};
#endif
        Ok = run_cmd_quiet(AsArgs, !Stats);
        if (Ok) TempFiles.push_back(StubsOPath);
        else if (Stats) fprintf(stderr, "[rustc-jit] so-cache: assemble failed\n");
    }

    if (Ok) {
        std::vector<const char *> LinkArgs;
#if defined(__APPLE__) && defined(__aarch64__)
        LinkArgs.push_back("clang");
        LinkArgs.push_back("-dynamiclib");
        LinkArgs.push_back("-arch");
        LinkArgs.push_back("arm64");
        LinkArgs.push_back("-Wl,-undefined,dynamic_lookup");
        LinkArgs.push_back("-o");
        LinkArgs.push_back(SoTmp.c_str());
        if (HasTier1) LinkArgs.push_back(Tier1Path.c_str());
        for (const std::string &WP : WeakPaths) {
            LinkArgs.push_back(WP.c_str());
        }
        LinkArgs.push_back(StubsOPath.c_str());
        LinkArgs.push_back(nullptr);
        Ok = run_cmd_quiet(LinkArgs.data(), !Stats);
        if (!Ok && Stats) fprintf(stderr, "[rustc-jit] so-cache: clang -dynamiclib failed\n");
#else
        auto tryLink = [&](const char *Linker) -> bool {
            LinkArgs.clear();
            LinkArgs.push_back(Linker);
            LinkArgs.push_back("-shared");
            LinkArgs.push_back("-Bsymbolic");
            LinkArgs.push_back("-z");
            LinkArgs.push_back("muldefs");
            LinkArgs.push_back("--allow-shlib-undefined");
            LinkArgs.push_back("-o");
            LinkArgs.push_back(SoTmp.c_str());
            if (HasTier1) LinkArgs.push_back(Tier1Path.c_str());
            for (const std::string &WP : WeakPaths) {
                LinkArgs.push_back(WP.c_str());
            }
            LinkArgs.push_back(StubsOPath.c_str());
            LinkArgs.push_back(nullptr);
            return run_cmd_quiet(LinkArgs.data(), !Stats);
        };
        Ok = tryLink("mold") || tryLink("ld.lld");
        if (!Ok && Stats) fprintf(stderr, "[rustc-jit] so-cache: mold/ld.lld -shared failed\n");
#endif
    }

    if (Ok) {
        if (rename(SoTmp.c_str(), SoPath.c_str()) == 0) {
            FILE *MF = fopen(MetaTmp.c_str(), "wb");
            if (MF) {
                fprintf(MF, "RJVS0001\n%lld\n%lld\n%u\n%s\n%s\n",
                        static_cast<long long>(ExeSt.st_mtime),
                        static_cast<long long>(ExeSt.st_size),
                        static_cast<unsigned>(Rt->Sigpipe),
                        Rt->StartSym.c_str(),
                        Rt->MainSym.c_str());
                fclose(MF);
                if (rename(MetaTmp.c_str(), MetaPath.c_str()) != 0) {
                    unlink(MetaTmp.c_str());
                }
            }
            if (Stats) {
                auto ElapsedMs = std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - T0).count() / 1000.0;
                fprintf(stderr,
                        "[rustc-jit] so-cache built: %s (tier1=%zu osr_wired=%zu exe_syms=%zu lazy_syms=%zu time=%.1fms)\n",
                        SoPath.c_str(), Tier1Count, OsrWiredCount, ExeSymCount, LazySymCount, ElapsedMs);
            }
        } else {
            unlink(SoTmp.c_str());
        }
    } else {
        unlink(SoTmp.c_str());
    }

    for (const std::string &P : TempFiles) {
        unlink(P.c_str());
    }
    rmdir(DirStr.c_str());
}

extern "C" int rustc_lazy_jit_rt_save_cache(RustcLazyJitRt *Rt, const char *CachePath) {
    if (!Rt || !CachePath || !CachePath[0]) return -1;
    std::lock_guard<std::recursive_mutex> Lock(Rt->JitMu);
    if (!Rt->CacheDirty || Rt->StartSym.empty() || Rt->MainSym.empty() || Rt->RecordedObjs.empty()) {
        return 0;
    }
    char SelfExe[PATH_MAX];
    struct stat ExeSt{};
    if (!get_self_exe_path(SelfExe, sizeof(SelfExe)) || stat(SelfExe, &ExeSt) != 0) {
        return -1;
    }

    /* Coalesce thousands of tiny lazy-compiled .o files into ONE relocatable ELF .o
     * via `ld.lld -r` so Warm runs bypass ORC's O(N^2) WaitingOnGraph completely! */
    if (Rt->RecordedObjs.size() > 1) {
        std::vector<uint8_t> MergedBytes;
        if (coalesce_objs_relocatable(Rt->RecordedObjs, MergedBytes)) {
            Rt->RecordedObjs.clear();
            Rt->RecordedObjs.push_back(RecordedObj{"lazy_jit_merged", std::move(MergedBytes)});
        }
    }

    std::string TmpPath = std::string(CachePath) + ".tmp." + std::to_string(getpid());
    FILE *F = fopen(TmpPath.c_str(), "wb");
    if (!F) return -1;

    std::lock_guard<std::mutex> T1Lock(Rt->Tier1CacheMu);

    CacheHeader Hdr{};
    std::memcpy(Hdr.Magic, CACHE_MAGIC, sizeof(CACHE_MAGIC));
    Hdr.ExeMtimeSec = static_cast<int64_t>(ExeSt.st_mtime);
    Hdr.ExeSize = static_cast<int64_t>(ExeSt.st_size);
    Hdr.Sigpipe = Rt->Sigpipe;
    Hdr.StartSymLen = static_cast<uint32_t>(Rt->StartSym.size());
    Hdr.MainSymLen = static_cast<uint32_t>(Rt->MainSym.size());
    Hdr.NumObjs = static_cast<uint32_t>(Rt->RecordedObjs.size());
    Hdr.NumStubNames = static_cast<uint32_t>(Rt->KnownLazyFnSyms.size());
    Hdr.NumTier1Objs = static_cast<uint32_t>(Rt->RecordedTier1Objs.size());

    bool Ok = fwrite(&Hdr, sizeof(Hdr), 1, F) == 1 &&
              fwrite(Rt->StartSym.data(), 1, Rt->StartSym.size(), F) == Rt->StartSym.size() &&
              fwrite(Rt->MainSym.data(), 1, Rt->MainSym.size(), F) == Rt->MainSym.size();

    for (const std::string &SN : Rt->KnownLazyFnSyms) {
        if (!Ok) break;
        uint32_t Len = static_cast<uint32_t>(SN.size());
        Ok = fwrite(&Len, sizeof(Len), 1, F) == 1 &&
             fwrite(SN.data(), 1, SN.size(), F) == SN.size();
    }

    for (const RecordedObj &Obj : Rt->RecordedObjs) {
        if (!Ok) break;
        uint32_t NLen = static_cast<uint32_t>(Obj.Name.size());
        uint32_t BLen = static_cast<uint32_t>(Obj.Bytes.size());
        Ok = fwrite(&NLen, sizeof(NLen), 1, F) == 1 &&
             fwrite(&BLen, sizeof(BLen), 1, F) == 1 &&
             fwrite(Obj.Name.data(), 1, Obj.Name.size(), F) == Obj.Name.size() &&
             fwrite(Obj.Bytes.data(), 1, Obj.Bytes.size(), F) == Obj.Bytes.size();
    }

    for (const RecordedTier1Obj &T1 : Rt->RecordedTier1Objs) {
        if (!Ok) break;
        uint32_t FNLen = static_cast<uint32_t>(T1.FnName.size());
        uint32_t ENLen = static_cast<uint32_t>(T1.EntryName.size());
        uint32_t BLen = static_cast<uint32_t>(T1.Bytes.size());
        Ok = fwrite(&T1.IsOsr, sizeof(T1.IsOsr), 1, F) == 1 &&
             fwrite(&T1.HeaderBBIdx, sizeof(T1.HeaderBBIdx), 1, F) == 1 &&
             fwrite(&FNLen, sizeof(FNLen), 1, F) == 1 &&
             fwrite(&ENLen, sizeof(ENLen), 1, F) == 1 &&
             fwrite(&BLen, sizeof(BLen), 1, F) == 1 &&
             fwrite(T1.FnName.data(), 1, FNLen, F) == FNLen &&
             fwrite(T1.EntryName.data(), 1, ENLen, F) == ENLen &&
             fwrite(T1.Bytes.data(), 1, BLen, F) == BLen;
    }

    fclose(F);
    if (!Ok) {
        unlink(TmpPath.c_str());
        return -1;
    }
    if (rename(TmpPath.c_str(), CachePath) != 0) {
        unlink(TmpPath.c_str());
        return -1;
    }
    build_native_so_cache(Rt, CachePath, ExeSt);
    Rt->CacheDirty = false;
    return 0;
}

extern "C" int rustc_lazy_jit_rt_run_cached(const char *CachePath,
                                       const char *ManifestPath,
                                       const char *DriverPath,
                                       int Argc,
                                       char **Argv,
                                       RustcLazyJitHostDlsymCb HostDlsym) {
    if (!CachePath || !CachePath[0]) return -2;

    auto TRead0 = std::chrono::steady_clock::now();
    FILE *F = fopen(CachePath, "rb");
    if (!F) return -2;

    CacheHeader Hdr{};
    if (fread(&Hdr, sizeof(Hdr), 1, F) != 1 ||
        std::memcmp(Hdr.Magic, CACHE_MAGIC, sizeof(CACHE_MAGIC)) != 0 ||
        Hdr.NumObjs == 0 || Hdr.StartSymLen == 0 || Hdr.MainSymLen == 0) {
        fclose(F);
        return -2;
    }

    char SelfExe[PATH_MAX];
    struct stat ExeSt{};
    if (!get_self_exe_path(SelfExe, sizeof(SelfExe)) || stat(SelfExe, &ExeSt) != 0 ||
        Hdr.ExeMtimeSec != static_cast<int64_t>(ExeSt.st_mtime) ||
        Hdr.ExeSize != static_cast<int64_t>(ExeSt.st_size)) {
        fclose(F);
        return -2;
    }

    std::string StartSym(Hdr.StartSymLen, '\0');
    std::string MainSym(Hdr.MainSymLen, '\0');
    if (fread(StartSym.data(), 1, Hdr.StartSymLen, F) != Hdr.StartSymLen ||
        fread(MainSym.data(), 1, Hdr.MainSymLen, F) != Hdr.MainSymLen) {
        fclose(F);
        return -2;
    }

    std::vector<std::string> StubNames;
    StubNames.reserve(Hdr.NumStubNames);
    for (uint32_t i = 0; i < Hdr.NumStubNames; ++i) {
        uint32_t Len = 0;
        if (fread(&Len, sizeof(Len), 1, F) != 1 || Len > 65536) {
            fclose(F);
            return -2;
        }
        std::string S(Len, '\0');
        if (fread(S.data(), 1, Len, F) != Len) {
            fclose(F);
            return -2;
        }
        StubNames.push_back(std::move(S));
    }

    std::vector<RecordedObj> Objs;
    Objs.reserve(Hdr.NumObjs);
    for (uint32_t i = 0; i < Hdr.NumObjs; ++i) {
        uint32_t NLen = 0, BLen = 0;
        if (fread(&NLen, sizeof(NLen), 1, F) != 1 ||
            fread(&BLen, sizeof(BLen), 1, F) != 1 ||
            NLen > 4096 || BLen == 0 || BLen > 1024u * 1024u * 1024u) {
            fclose(F);
            return -2;
        }
        RecordedObj Obj;
        Obj.Name.resize(NLen);
        Obj.Bytes.resize(BLen);
        if (fread(Obj.Name.data(), 1, NLen, F) != NLen ||
            fread(Obj.Bytes.data(), 1, BLen, F) != BLen) {
            fclose(F);
            return -2;
        }
        Objs.push_back(std::move(Obj));
    }

    std::vector<RecordedTier1Obj> Tier1Objs;
    Tier1Objs.reserve(Hdr.NumTier1Objs);
    for (uint32_t i = 0; i < Hdr.NumTier1Objs; ++i) {
        RecordedTier1Obj T1;
        uint32_t FNLen = 0, ENLen = 0, BLen = 0;
        if (fread(&T1.IsOsr, sizeof(T1.IsOsr), 1, F) != 1 ||
            fread(&T1.HeaderBBIdx, sizeof(T1.HeaderBBIdx), 1, F) != 1 ||
            fread(&FNLen, sizeof(FNLen), 1, F) != 1 ||
            fread(&ENLen, sizeof(ENLen), 1, F) != 1 ||
            fread(&BLen, sizeof(BLen), 1, F) != 1 ||
            FNLen == 0 || FNLen > 65536 || ENLen == 0 || ENLen > 4096 ||
            BLen == 0 || BLen > 64 * 1024 * 1024) {
            fclose(F);
            return -2;
        }
        T1.FnName.resize(FNLen);
        T1.EntryName.resize(ENLen);
        T1.Bytes.resize(BLen);
        if (fread(T1.FnName.data(), 1, FNLen, F) != FNLen ||
            fread(T1.EntryName.data(), 1, ENLen, F) != ENLen ||
            fread(T1.Bytes.data(), 1, BLen, F) != BLen) {
            fclose(F);
            return -2;
        }
        Tier1Objs.push_back(std::move(T1));
    }
    fclose(F);
    auto TRead1 = std::chrono::steady_clock::now();

    RustcLazyJitRt *Rt = rustc_lazy_jit_rt_create(nullptr, nullptr, nullptr, HostDlsym, nullptr);
    if (!Rt) return -2;
    Rt->CacheReadUs.store(
        std::chrono::duration_cast<std::chrono::microseconds>(TRead1 - TRead0).count(),
        std::memory_order_relaxed);
    Rt->CacheMode = true;
    Rt->CachePath = CachePath;
    Rt->CachedObjsCount = Hdr.NumObjs;
    Rt->CachedTier1Count = static_cast<uint32_t>(Tier1Objs.size());
    Rt->StartSym = StartSym;
    Rt->MainSym = MainSym;
    Rt->Sigpipe = Hdr.Sigpipe;
    if (ManifestPath) Rt->Attach.ManifestPath = ManifestPath;
    if (DriverPath) Rt->Attach.DriverPath = DriverPath;
    for (auto &S : StubNames) {
        Rt->KnownLazyFnSyms.insert(std::move(S));
    }
    for (size_t i = 0; i < Tier1Objs.size(); ++i) {
        std::string K = make_tier1_key(
            Tier1Objs[i].IsOsr != 0, Tier1Objs[i].FnName.c_str(), Tier1Objs[i].HeaderBBIdx);
        Rt->CachedTier1Idx.emplace(std::move(K), i);
    }
    Rt->RecordedTier1Objs = std::move(Tier1Objs);

    auto TAdd0 = std::chrono::steady_clock::now();
    for (const RecordedObj &Obj : Objs) {
        if (add_object_impl(Rt, Obj.Bytes.data(), Obj.Bytes.size(), Obj.Name.c_str(), false) != 0) {
            rustc_lazy_jit_rt_destroy(Rt);
            return -2;
        }
    }
    auto TAdd1 = std::chrono::steady_clock::now();
    Rt->CacheAddObjsUs.store(
        std::chrono::duration_cast<std::chrono::microseconds>(TAdd1 - TAdd0).count(),
        std::memory_order_relaxed);

    auto TMain0 = std::chrono::steady_clock::now();
    void *StartAddr = rustc_lazy_jit_rt_lookup(Rt, StartSym.c_str());
    if (!StartAddr) {
        rustc_lazy_jit_rt_destroy(Rt);
        return -2;
    }

    void *MainAddr = rustc_lazy_jit_rt_lookup(Rt, MainSym.c_str());
    if (!MainAddr) {
        uint32_t MainStubId = 0;
        MainAddr = rustc_lazy_jit_rt_get_or_create_stub(Rt, MainSym.data(), MainSym.size(), &MainStubId);
    }

    typedef intptr_t (*LangStartFn)(const void *, intptr_t, const uint8_t *const *, uint8_t);
    auto StartFn = reinterpret_cast<LangStartFn>(StartAddr);
    intptr_t Rc = StartFn(
        MainAddr,
        static_cast<intptr_t>(Argc),
        reinterpret_cast<const uint8_t *const *>(Argv),
        Hdr.Sigpipe);
    auto TMain1 = std::chrono::steady_clock::now();
    Rt->MainExecUs.store(
        std::chrono::duration_cast<std::chrono::microseconds>(TMain1 - TMain0).count(),
        std::memory_order_relaxed);

    rustc_lazy_jit_rt_destroy(Rt);
    return static_cast<int>(Rc);
}

static void merge_so_miss_into_cache(RustcLazyJitRt *Rt, const char *CachePath) {
    if (!Rt || !CachePath || !CachePath[0] || Rt->RecordedObjs.empty()) return;
    FILE *F = fopen(CachePath, "rb");
    if (!F) return;

    CacheHeader Hdr{};
    if (fread(&Hdr, sizeof(Hdr), 1, F) != 1 ||
        std::memcmp(Hdr.Magic, CACHE_MAGIC, sizeof(CACHE_MAGIC)) != 0 ||
        Hdr.NumObjs == 0 || Hdr.StartSymLen == 0 || Hdr.MainSymLen == 0) {
        fclose(F);
        return;
    }
    char SelfExe[PATH_MAX];
    struct stat ExeSt{};
    if (!get_self_exe_path(SelfExe, sizeof(SelfExe)) || stat(SelfExe, &ExeSt) != 0 ||
        Hdr.ExeMtimeSec != static_cast<int64_t>(ExeSt.st_mtime) ||
        Hdr.ExeSize != static_cast<int64_t>(ExeSt.st_size)) {
        fclose(F);
        return;
    }

    std::string StartSym(Hdr.StartSymLen, '\0');
    std::string MainSym(Hdr.MainSymLen, '\0');
    if (fread(StartSym.data(), 1, Hdr.StartSymLen, F) != Hdr.StartSymLen ||
        fread(MainSym.data(), 1, Hdr.MainSymLen, F) != Hdr.MainSymLen) {
        fclose(F);
        return;
    }

    std::unordered_set<std::string> StubNames;
    for (uint32_t i = 0; i < Hdr.NumStubNames; ++i) {
        uint32_t Len = 0;
        if (fread(&Len, sizeof(Len), 1, F) != 1 || Len > 65536) { fclose(F); return; }
        std::string S(Len, '\0');
        if (fread(S.data(), 1, Len, F) != Len) { fclose(F); return; }
        StubNames.insert(std::move(S));
    }

    std::vector<RecordedObj> OldObjs;
    OldObjs.reserve(Hdr.NumObjs + Rt->RecordedObjs.size());
    for (uint32_t i = 0; i < Hdr.NumObjs; ++i) {
        uint32_t NLen = 0, BLen = 0;
        if (fread(&NLen, sizeof(NLen), 1, F) != 1 ||
            fread(&BLen, sizeof(BLen), 1, F) != 1 ||
            NLen > 4096 || BLen == 0 || BLen > 1024u * 1024u * 1024u) {
            fclose(F);
            return;
        }
        RecordedObj Obj;
        Obj.Name.resize(NLen);
        Obj.Bytes.resize(BLen);
        if (fread(Obj.Name.data(), 1, NLen, F) != NLen ||
            fread(Obj.Bytes.data(), 1, BLen, F) != BLen) {
            fclose(F);
            return;
        }
        OldObjs.push_back(std::move(Obj));
    }

    std::vector<RecordedTier1Obj> OldT1;
    OldT1.reserve(Hdr.NumTier1Objs);
    for (uint32_t i = 0; i < Hdr.NumTier1Objs; ++i) {
        RecordedTier1Obj T1;
        uint32_t FNLen = 0, ENLen = 0, BLen = 0;
        if (fread(&T1.IsOsr, sizeof(T1.IsOsr), 1, F) != 1 ||
            fread(&T1.HeaderBBIdx, sizeof(T1.HeaderBBIdx), 1, F) != 1 ||
            fread(&FNLen, sizeof(FNLen), 1, F) != 1 ||
            fread(&ENLen, sizeof(ENLen), 1, F) != 1 ||
            fread(&BLen, sizeof(BLen), 1, F) != 1 ||
            FNLen == 0 || FNLen > 65536 || ENLen == 0 || ENLen > 4096 ||
            BLen == 0 || BLen > 64 * 1024 * 1024) {
            fclose(F);
            return;
        }
        T1.FnName.resize(FNLen);
        T1.EntryName.resize(ENLen);
        T1.Bytes.resize(BLen);
        if (fread(T1.FnName.data(), 1, FNLen, F) != FNLen ||
            fread(T1.EntryName.data(), 1, ENLen, F) != ENLen ||
            fread(T1.Bytes.data(), 1, BLen, F) != BLen) {
            fclose(F);
            return;
        }
        OldT1.push_back(std::move(T1));
    }
    fclose(F);

    for (auto &NewObj : Rt->RecordedObjs) {
        OldObjs.push_back(std::move(NewObj));
    }
    Rt->RecordedObjs = std::move(OldObjs);
    Rt->StartSym = std::move(StartSym);
    Rt->MainSym = std::move(MainSym);
    Rt->Sigpipe = Hdr.Sigpipe;
    for (auto &S : StubNames) Rt->KnownLazyFnSyms.insert(S);
    {
        std::lock_guard<std::mutex> T1L(Rt->Tier1CacheMu);
        /* Keep all original cached Tier-1 -O2 objects first so their __rjit_fn_<id>
         * names never collide with any new Tier-1 objects compiled during the miss run. */
        Rt->RecordedTier1Objs = std::move(OldT1);
    }
    Rt->CacheDirty = true;
    rustc_lazy_jit_rt_save_cache(Rt, CachePath);
}

static std::mutex g_so_miss_mu;
static RustcLazyJitRt *g_so_miss_rt = nullptr;
static void *g_so_miss_handle = nullptr;
static RustcLazyJitHostDlsymCb g_so_miss_orig_dlsym = nullptr;
static std::unordered_set<std::string> g_so_miss_lazy_set;

static void *so_miss_host_dlsym(const char *Name) {
    if (!Name) return nullptr;
    /* Never return <exe>.jit.so's own unresolved lazy stub back to the compiler
     * (otherwise patching lazy_got[i] to stub_i creates a tight self-jump loop!). */
    if (g_so_miss_handle && !g_so_miss_lazy_set.count(Name)) {
        if (void *P = dlsym(g_so_miss_handle, Name)) {
            return P;
        }
    }
    if (g_so_miss_orig_dlsym) {
        if (void *P = g_so_miss_orig_dlsym(Name)) {
            return P;
        }
    }
    return dlsym(RTLD_DEFAULT, Name);
}

extern "C" void *rustc_lazy_jit_rt_resolve_so_miss(const char *ManifestPath,
                                              const char *DriverPath,
                                              void *SoHandle,
                                              const char *SymName,
                                              RustcLazyJitHostDlsymCb HostDlsym) {
    if (!ManifestPath || !DriverPath || !SymName || !SymName[0]) {
        return nullptr;
    }
    RustcLazyJitRt *Rt = nullptr;
    {
        std::lock_guard<std::mutex> Lock(g_so_miss_mu);
        if (!g_so_miss_rt) {
            g_so_miss_handle = SoHandle;
            g_so_miss_orig_dlsym = HostDlsym;
            g_so_miss_lazy_set.clear();
            if (SoHandle) {
                auto *CntP = static_cast<uint64_t *>(dlsym(SoHandle, "__rljit_so_lazy_count"));
                auto **Names = static_cast<const char **>(dlsym(SoHandle, "__rljit_so_lazy_names"));
                if (CntP && Names) {
                    g_so_miss_lazy_set.reserve(*CntP);
                    for (uint64_t i = 0; i < *CntP; ++i) {
                        if (Names[i]) g_so_miss_lazy_set.insert(Names[i]);
                    }
                }
            }
            g_so_miss_rt = rustc_lazy_jit_rt_create(nullptr, nullptr, nullptr, so_miss_host_dlsym, nullptr);
            if (!g_so_miss_rt) {
                return nullptr;
            }
            g_so_miss_rt->CacheMode = true;
            g_so_miss_rt->SoMissMode = true;
            g_so_miss_rt->Attach.ManifestPath = ManifestPath;
            g_so_miss_rt->Attach.DriverPath = DriverPath;
            if (const char *EnvC = getenv("RUSTC_FAST_LAZY_JIT_CACHE"); EnvC && EnvC[0]) {
                g_so_miss_rt->CachePath = EnvC;
            } else {
                char ExeBuf[PATH_MAX];
                if (get_self_exe_path(ExeBuf, sizeof(ExeBuf))) {
                    g_so_miss_rt->CachePath = std::string(ExeBuf) + ".jit.cache";
                }
            }
        }
        Rt = g_so_miss_rt;
    }
    if (!ensure_lazy_compiler_attached(Rt) || !Rt->ResolveStubCb) {
        return nullptr;
    }
    /* First check if a previous miss already compiled SymName into CodeJD. */
    {
        std::lock_guard<std::recursive_mutex> Lock(Rt->JitMu);
        auto It = Rt->CompiledSyms.find(SymName);
        if (It != Rt->CompiledSyms.end() && It->second) {
            return It->second;
        }
    }
    if (const char *S = getenv("RUSTC_FAST_LAZY_JIT_STATS"); S && S[0] == '1') {
        fprintf(stderr, "[rustc-jit] so_miss: %s\n", SymName);
    }
    void *Addr = Rt->ResolveStubCb(Rt->CbCtx, 0, SymName, std::strlen(SymName));
    if (Addr) {
        std::lock_guard<std::recursive_mutex> Lock(Rt->JitMu);
        Rt->CompiledSyms[SymName] = Addr;
    }
    return Addr;
}

extern "C" void rustc_lazy_jit_rt_print_stats(RustcLazyJitRt *Rt) {
    if (!Rt) return;
    auto ElapsedMs = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - Rt->StartTime).count() / 1000.0;
    fprintf(stderr,
            "[rustc-jit] stubs_created=%llu stubs_resolved=%llu objs=%llu osr_entries=%llu "
            "resolve_time=%.2fms total_rt=%.2fms\n",
            (unsigned long long)Rt->StubsCreated.load(),
            (unsigned long long)Rt->StubsResolved.load(),
            (unsigned long long)Rt->ObjectsAdded.load(),
            (unsigned long long)Rt->OsrEntries.load(),
            Rt->TotalResolveUs.load() / 1000.0,
            ElapsedMs);
}
