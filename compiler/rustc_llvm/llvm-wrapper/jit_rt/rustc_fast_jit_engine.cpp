#include "rustc_fast_jit_abi.h"
#include "rustc_fast_osr_common.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Analysis/CaptureTracking.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/Bitcode/BitcodeReader.h"
#include "llvm/ExecutionEngine/Orc/CompileUtils.h"
#include "llvm/ExecutionEngine/Orc/Core.h"
#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/ExecutionEngine/Orc/ThreadSafeModule.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Linker/IRMover.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/Compression.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/TargetParser/Host.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/ValueMapper.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <dlfcn.h>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace llvm;
using namespace llvm::orc;
using namespace rustc_fast_jit;

namespace {

struct WorkItem {
    bool IsOsr;
    void *Desc;
};

struct EngineState {
    std::mutex JitMu;      /* protects LLJIT addIRModule/lookup */
    std::mutex SymMu;      /* protects SymMap & DefFnMap during dynamic LAZY_JIT registration */
    std::mutex CacheMu;    /* protects UncompCache */
    std::mutex QueueMu;    /* protects WorkQueue, ActiveWorkers & Exiting */
    std::condition_variable QueueCV;
    std::condition_variable DrainCV;
    std::deque<WorkItem> WorkQueue;
    size_t ActiveWorkers = 0;
    std::vector<std::thread> Workers;
    std::atomic<bool> Exiting{false};

    bool Initialized = false;
    bool StatsEnabled = false;
    bool VerifyIR = false;
    uint32_t MaxCompiles = 2048;
    uint32_t MaxOsrCompiles = 512;
    OptimizationLevel OptLevel = OptimizationLevel::O2;

    std::unique_ptr<LLJIT> JIT;
    std::optional<JITTargetMachineBuilder> JTMB;
    StringMap<bool> HostCPUFeatures;
    StringMap<uint64_t> SymMap;
    StringMap<const RustcJitModuleDesc *> DefFnMap;
    std::unordered_map<const RustcJitModuleDesc *, std::vector<uint8_t>> UncompCache;

    RustcJitFallbackSymFn FallbackSym = nullptr;
    RustcJitOnFnCompiledFn OnFnCompiled = nullptr;
    void *FallbackCtx = nullptr;
    RustcJitOnTier1ObjFn OnTier1Obj = nullptr;
    void *Tier1ObjCtx = nullptr;

    std::atomic<uint64_t> NextCompileId{1};
    std::atomic<uint64_t> TotalAttempts{0};
    std::atomic<uint64_t> OsrAttempts{0};
    std::atomic<uint64_t> FnCompiles{0};
    std::atomic<uint64_t> FnCompileFails{0};
    std::atomic<uint64_t> OsrCompiles{0};
    std::atomic<uint64_t> OsrCompileFails{0};
    std::atomic<uint64_t> OsrEntries{0};
    std::atomic<uint64_t> TotalCompileUs{0};
    uint64_t InitUs = 0;
    uint32_t NumModules = 0;
};

static EngineState *g_engine = nullptr;

static inline const char *descStr(const RustcJitModuleDesc *Mod, uint32_t Off) {
    if (!Mod || !Mod->strtab || Off >= Mod->strtab_len)
        return nullptr;
    return Mod->strtab + Off;
}

class SymMapGenerator : public DefinitionGenerator {
public:
    explicit SymMapGenerator(EngineState &E) : E(E) {}

    Error tryToGenerate(LookupState &LS, LookupKind K, JITDylib &JD,
                        JITDylibLookupFlags JDLookupFlags,
                        const SymbolLookupSet &LookupSet) override {
        SymbolMap Added;
        for (const auto &KV : LookupSet) {
            StringRef Name = *KV.first;
#ifdef __APPLE__
            if (Name.size() > 1 && Name[0] == '_') {
                Name = Name.drop_front(1);
            }
#endif
            uint64_t FoundAddr = 0;
            {
                std::lock_guard<std::mutex> Lock(E.SymMu);
                auto It = E.SymMap.find(Name);
                if (It != E.SymMap.end()) {
                    FoundAddr = It->second;
                }
            }
            if (FoundAddr != 0) {
                Added[KV.first] = ExecutorSymbolDef(
                    ExecutorAddr(FoundAddr), JITSymbolFlags::Exported);
                continue;
            }
            std::string NullTerm(Name.data(), Name.size());
            if (E.FallbackSym) {
                if (void *P = E.FallbackSym(E.FallbackCtx, NullTerm.c_str())) {
                    Added[KV.first] = ExecutorSymbolDef(
                        ExecutorAddr::fromPtr(P), JITSymbolFlags::Exported);
                    continue;
                }
            }
            if (void *P = dlsym(RTLD_DEFAULT, NullTerm.c_str())) {
                Added[KV.first] = ExecutorSymbolDef(
                    ExecutorAddr::fromPtr(P), JITSymbolFlags::Exported);
            }
        }
        if (Added.empty())
            return Error::success();
        return JD.define(absoluteSymbols(std::move(Added)));
    }

private:
    EngineState &E;
};

static ArrayRef<uint8_t> getUncompressedBC(EngineState &E,
                                           const RustcJitModuleDesc *Desc) {
    if (Desc->bc_raw_len == 0) {
        return ArrayRef<uint8_t>(Desc->bc_data, Desc->bc_len);
    }
    {
        std::lock_guard<std::mutex> Lock(E.CacheMu);
        auto It = E.UncompCache.find(Desc);
        if (It != E.UncompCache.end()) {
            return ArrayRef<uint8_t>(It->second.data(), It->second.size());
        }
    }
    SmallVector<uint8_t, 0> Out;
    Error Err = compression::zstd::decompress(
        ArrayRef<uint8_t>(Desc->bc_data, Desc->bc_len), Out, Desc->bc_raw_len);
    if (Err) {
        consumeError(std::move(Err));
        return {};
    }
    std::lock_guard<std::mutex> Lock(E.CacheMu);
    auto &Slot = E.UncompCache[Desc];
    if (Slot.empty()) {
        Slot.assign(Out.begin(), Out.end());
    }
    return ArrayRef<uint8_t>(Slot.data(), Slot.size());
}

static std::unique_ptr<Module> parseModuleFromDesc(EngineState &E,
                                                   LLVMContext &Ctx,
                                                   const RustcJitModuleDesc *Desc) {
    ArrayRef<uint8_t> BC = getUncompressedBC(E, Desc);
    if (BC.empty())
        return nullptr;
    StringRef BufStr(reinterpret_cast<const char *>(BC.data()), BC.size());
    auto MB = MemoryBuffer::getMemBuffer(BufStr, "jit_bc",
                                         /*RequiresNullTerminator=*/false);
    auto ModOrErr = parseBitcodeFile(MB->getMemBufferRef(), Ctx);
    if (!ModOrErr) {
        consumeError(ModOrErr.takeError());
        return nullptr;
    }
    return std::move(*ModOrErr);
}

static uint32_t countInstructions(const Function &F, uint32_t Limit) {
    uint32_t N = 0;
    for (const BasicBlock &BB : F) {
        N += BB.size();
        if (N > Limit)
            return N;
    }
    return N;
}

static void externalizeSharedGlobals(EngineState &E, Module &M) {
    std::lock_guard<std::mutex> Lock(E.SymMu);
    for (GlobalVariable &GV : M.globals()) {
        if (GV.isDeclaration() || GV.getName().starts_with("llvm."))
            continue;
        if (GV.isThreadLocal()) {
            GV.setInitializer(nullptr);
            GV.setComdat(nullptr);
            GV.setLinkage(GlobalValue::ExternalLinkage);
            GV.setVisibility(GlobalValue::DefaultVisibility);
            GV.setDSOLocal(false);
            continue;
        }
        bool SafeToDuplicate =
            GV.isConstant() && GV.hasGlobalUnnamedAddr() && !GV.hasSection();
        if (!SafeToDuplicate && E.SymMap.count(GV.getName())) {
            GV.setInitializer(nullptr);
            GV.setComdat(nullptr);
            GV.setLinkage(GlobalValue::ExternalLinkage);
            GV.setVisibility(GlobalValue::DefaultVisibility);
            GV.setDSOLocal(false);
        } else {
            GV.setComdat(nullptr);
            GV.setLinkage(GlobalValue::InternalLinkage);
            GV.setVisibility(GlobalValue::DefaultVisibility);
        }
    }

    SmallVector<GlobalAlias *, 8> AliasesToClean;
    for (GlobalAlias &GA : M.aliases()) {
        if (E.SymMap.count(GA.getName())) {
            AliasesToClean.push_back(&GA);
        } else {
            GA.setLinkage(GlobalValue::InternalLinkage);
            GA.setVisibility(GlobalValue::DefaultVisibility);
        }
    }
    for (GlobalAlias *GA : AliasesToClean) {
        std::string Name = GA->getName().str();
        Type *ValTy = GA->getValueType();
        if (auto *FTy = dyn_cast<FunctionType>(ValTy)) {
            GA->setName("");
            auto *Decl =
                Function::Create(FTy, GlobalValue::ExternalLinkage, Name, &M);
            GA->replaceAllUsesWith(Decl);
            GA->eraseFromParent();
        } else {
            GA->setName("");
            auto *Decl = new GlobalVariable(M, ValTy, /*isConstant=*/false,
                                            GlobalValue::ExternalLinkage,
                                            nullptr, Name);
            GA->replaceAllUsesWith(Decl);
            GA->eraseFromParent();
        }
    }
}

static bool isColdOrPanicName(StringRef Name) {
    return Name.contains("panic") || Name.contains("expect_failed") ||
           Name.contains("unwrap_failed") || Name.contains("slice_index_fail") ||
           Name.contains("begin_unwind") || Name.contains("throw_");
}

static uint32_t maxCalleeInstsForDepth(uint32_t Depth) {
    if (Depth <= 1) return 350;
    if (Depth <= 3) return 150;
    return 65;
}

static bool hasCompatibleTargetFeatures(const EngineState &E,
                                        const Function &Caller,
                                        const Function &Callee) {
    Attribute CalleeTF = Callee.getFnAttribute("target-features");
    if (!CalleeTF.isValid())
        return true;
    StringRef CalleeStr = CalleeTF.getValueAsString();
    if (CalleeStr.empty())
        return true;
    Attribute CallerTF = Caller.getFnAttribute("target-features");
    StringRef CallerStr = CallerTF.isValid() ? CallerTF.getValueAsString() : StringRef();
    /* Every enabled "+feat" on Callee must either already be on Caller OR be
     * natively supported on this host CPU (so we can safely propagate it onto Caller
     * and inline AVX2/SSE4.2 intrinsics like _mm256_movemask_epi8!). */
    SmallVector<StringRef, 16> CalleeFeats;
    CalleeStr.split(CalleeFeats, ',', -1, /*KeepEmpty=*/false);
    SmallVector<StringRef, 16> CallerFeats;
    CallerStr.split(CallerFeats, ',', -1, /*KeepEmpty=*/false);
    for (StringRef CF : CalleeFeats) {
        if (!CF.starts_with("+"))
            continue;
        if (CF == "+sse" || CF == "+sse2" || CF == "+x87" || CF == "+fxsr" || CF == "+mmx" ||
            CF == "+neon" || CF == "+fp-armv8")
            continue;
        bool Found = false;
        for (StringRef RF : CallerFeats) {
            if (RF == CF) {
                Found = true;
                break;
            }
        }
        if (Found)
            continue;
        if (E.HostCPUFeatures.lookup(CF.drop_front(1)))
            continue;
        return false;
    }
    return true;
}

static void propagateHostTargetFeatures(const EngineState &E,
                                        Function *RootFn,
                                        const SmallPtrSetImpl<Function *> &KeepFns) {
    /* Collect union of all enabled +feats across KeepFns that are either already
     * on RootFn or supported by this host CPU, and apply uniformly to KeepFns so
     * LLVM's inliner and SelectionDAG inline SIMD intrinsics cleanly! */
    std::vector<std::string> OrderedFeats;
    std::unordered_set<std::string> Seen;
    bool AnyAddedToRoot = false;

    auto collectFrom = [&](const Function &F, bool IsRoot) {
        Attribute TF = F.getFnAttribute("target-features");
        if (!TF.isValid())
            return;
        SmallVector<StringRef, 16> Parts;
        TF.getValueAsString().split(Parts, ',', -1, /*KeepEmpty=*/false);
        for (StringRef P : Parts) {
            if (P.empty())
                continue;
            if (IsRoot) {
                if (Seen.insert(P.str()).second)
                    OrderedFeats.push_back(P.str());
            } else if (P.starts_with("+")) {
                if (Seen.count(P.str()))
                    continue;
                StringRef Name = P.drop_front(1);
                if (P == "+sse" || P == "+sse2" || P == "+x87" || P == "+fxsr" || P == "+mmx" ||
                    P == "+neon" || P == "+fp-armv8" || E.HostCPUFeatures.lookup(Name)) {
                    Seen.insert(P.str());
                    OrderedFeats.push_back(P.str());
                    AnyAddedToRoot = true;
                }
            }
        }
    };

    collectFrom(*RootFn, /*IsRoot=*/true);
    for (Function *F : KeepFns) {
        if (F && F != RootFn)
            collectFrom(*F, /*IsRoot=*/false);
    }
    if (!AnyAddedToRoot)
        return;

    std::string Merged;
    for (size_t i = 0; i < OrderedFeats.size(); ++i) {
        if (i > 0)
            Merged.push_back(',');
        Merged.append(OrderedFeats[i]);
    }
    for (Function *F : KeepFns) {
        if (!F)
            continue;
        F->addFnAttr("target-features", Merged);
    }
}

static void importCrossCguCallees(EngineState &E,
                                  LLVMContext &Ctx,
                                  Module &TargetMod,
                                  Function *RootFn,
                                  const RustcJitModuleDesc *RootModDesc) {
    constexpr uint32_t MAX_DEPTH = 10;
    constexpr uint32_t MAX_IMPORTS = 400;
    constexpr size_t MAX_KEEP_FNS = 512;
    static bool TraceInline = (getenv("RUSTC_FAST_JIT_TRACE_INLINE") != nullptr);

    SmallPtrSet<Function *, 32> KeepFns;
    KeepFns.insert(RootFn);

    struct QueueEntry {
        Function *F;
        uint32_t Depth;
    };
    SmallVector<QueueEntry, 128> Queue;
    Queue.push_back({RootFn, 0});

    std::unordered_map<const RustcJitModuleDesc *, std::vector<std::pair<std::string, uint32_t>>>
        PendingImports;
    std::unordered_set<std::string> SeenImportNames;
    SmallPtrSet<const Function *, 32> Visited;
    Visited.insert(RootFn);

    uint32_t ImportedCount = 0;

    auto enqueueCallees = [&](Function *Cur, uint32_t Depth) {
        if (Depth >= MAX_DEPTH)
            return;
        uint32_t MaxInsts = maxCalleeInstsForDepth(Depth);
        for (BasicBlock &BB : *Cur) {
            for (Instruction &I : BB) {
                auto *CB = dyn_cast<CallBase>(&I);
                if (!CB)
                    continue;
                Function *Callee = CB->getCalledFunction();
                if (!Callee || Callee->isIntrinsic())
                    continue;
                if (CB->hasFnAttr(Attribute::Cold) || Callee->hasFnAttribute(Attribute::Cold) ||
                    isColdOrPanicName(Callee->getName()))
                    continue;
                if (!Callee->isDeclaration()) {
                    if (KeepFns.size() < MAX_KEEP_FNS &&
                        hasCompatibleTargetFeatures(E, *RootFn, *Callee) &&
                        isFunctionJitEligible(*Callee) &&
                        countInstructions(*Callee, MaxInsts) <= MaxInsts) {
                        if (KeepFns.insert(Callee).second && Visited.insert(Callee).second) {
                            Queue.push_back({Callee, Depth + 1});
                        }
                    }
                    continue;
                }
                if (ImportedCount >= MAX_IMPORTS)
                    continue;
                std::string CalleeName = Callee->getName().str();
                if (!SeenImportNames.insert(CalleeName).second)
                    continue;
                const RustcJitModuleDesc *DefMod = nullptr;
                {
                    std::lock_guard<std::mutex> Lock(E.SymMu);
                    auto DefIt = E.DefFnMap.find(CalleeName);
                    if (DefIt != E.DefFnMap.end()) {
                        DefMod = DefIt->second;
                    }
                }
                if (DefMod && DefMod != RootModDesc) {
                    PendingImports[DefMod].push_back({std::move(CalleeName), Depth + 1});
                    ++ImportedCount;
                } else if (TraceInline && Depth <= 2 &&
                           (CalleeName.find("movemask") != std::string::npos ||
                            CalleeName.find("inner_ptr") != std::string::npos ||
                            CalleeName.find("splat") != std::string::npos)) {
                    fprintf(stderr, "[jit-inl] MISS DefFnMap: %s (in %s, defmod=%p root=%p)\n",
                            CalleeName.c_str(), RootFn->getName().str().c_str(),
                            (const void *)DefMod, (const void *)RootModDesc);
                }
            }
        }
    };

    size_t QIdx = 0;
    auto drainQueue = [&]() {
        while (QIdx < Queue.size()) {
            QueueEntry WI = Queue[QIdx++];
            enqueueCallees(WI.F, WI.Depth);
        }
    };
    drainQueue();

    for (int Round = 0; Round < 10 && !PendingImports.empty(); ++Round) {
        auto Batch = std::move(PendingImports);
        PendingImports.clear();

        for (auto &KV : Batch) {
            const RustcJitModuleDesc *SrcDesc = KV.first;
            std::unique_ptr<Module> SrcMod = parseModuleFromDesc(E, Ctx, SrcDesc);
            if (!SrcMod)
                continue;

            externalizeSharedGlobals(E, *SrcMod);

            SetVector<GlobalValue *> ValuesToLink;
            SmallVector<std::pair<std::string, uint32_t>, 16> ImportedNames;
            for (const auto &Entry : KV.second) {
                const std::string &FnName = Entry.first;
                uint32_t CalleeDepth = Entry.second;
                if (Function *Existing = TargetMod.getFunction(FnName)) {
                    if (!Existing->isDeclaration())
                        continue;
                }
                Function *SrcF = SrcMod->getFunction(FnName);
                if (!SrcF || SrcF->isDeclaration())
                    continue;
                if (!hasCompatibleTargetFeatures(E, *RootFn, *SrcF)) {
                    if (TraceInline && (FnName.find("movemask") != std::string::npos ||
                                        FnName.find("splat") != std::string::npos)) {
                        fprintf(stderr, "[jit-inl] TF-MISMATCH %s: root='%s' callee='%s'\n",
                                FnName.c_str(),
                                RootFn->getFnAttribute("target-features").getValueAsString().str().c_str(),
                                SrcF->getFnAttribute("target-features").getValueAsString().str().c_str());
                    }
                    continue;
                }
                if (!isFunctionJitEligible(*SrcF)) {
                    if (TraceInline && (FnName.find("movemask") != std::string::npos ||
                                        FnName.find("inner_ptr") != std::string::npos ||
                                        FnName.find("splat") != std::string::npos)) {
                        fprintf(stderr, "[jit-inl] NOT-ELIGIBLE %s\n", FnName.c_str());
                    }
                    continue;
                }
                uint32_t MaxInsts = maxCalleeInstsForDepth(CalleeDepth > 0 ? CalleeDepth - 1 : 0);
                if (countInstructions(*SrcF, MaxInsts) > MaxInsts)
                    continue;
                ValuesToLink.insert(SrcF);
                ImportedNames.push_back({FnName, CalleeDepth});
            }
            if (ValuesToLink.empty())
                continue;

            IRMover Mover(TargetMod);
            Error MoveErr = Mover.move(
                std::move(SrcMod), ValuesToLink.getArrayRef(),
                [](GlobalValue &, IRMover::ValueAdder) {},
                /*IsPerformingImport=*/true);
            if (MoveErr) {
                consumeError(std::move(MoveErr));
                continue;
            }

            for (const auto &Entry : ImportedNames) {
                if (Function *Moved = TargetMod.getFunction(Entry.first)) {
                    if (!Moved->isDeclaration()) {
                        KeepFns.insert(Moved);
                        if (Visited.insert(Moved).second) {
                            Queue.push_back({Moved, Entry.second});
                        }
                    }
                }
            }
        }
        drainQueue();
    }

    propagateHostTargetFeatures(E, RootFn, KeepFns);

    for (Function &F : TargetMod) {
        if (F.isDeclaration() || F.isIntrinsic())
            continue;
        if (!KeepFns.count(&F)) {
            F.deleteBody();
            F.setComdat(nullptr);
            F.setLinkage(GlobalValue::ExternalLinkage);
            F.setVisibility(GlobalValue::DefaultVisibility);
            F.setDSOLocal(false);
        } else if (&F != RootFn) {
            F.setComdat(nullptr);
            F.setLinkage(GlobalValue::InternalLinkage);
            if (!F.hasFnAttribute(Attribute::NoInline) &&
                hasCompatibleTargetFeatures(E, *RootFn, F) &&
                countInstructions(F, 45) <= 45) {
                F.addFnAttr(Attribute::AlwaysInline);
            }
        }
    }

    if (GlobalVariable *Used = TargetMod.getGlobalVariable("llvm.used"))
        Used->eraseFromParent();
    if (GlobalVariable *CUsed = TargetMod.getGlobalVariable("llvm.compiler.used"))
        CUsed->eraseFromParent();

    externalizeSharedGlobals(E, TargetMod);
}

static void *optimizeAndCompile(EngineState &E,
                                std::unique_ptr<LLVMContext> Ctx,
                                std::unique_ptr<Module> M,
                                const std::string &EntryName,
                                bool IsOsr,
                                const char *OrigFnName,
                                uint32_t HeaderBBIdx) {
    /* Ensure M is ALWAYS destroyed before Ctx on any early return (GCC destroys
     * function parameters left-to-right, which would otherwise free Ctx before M!). */
    struct ModuleFirstCleanup {
        std::unique_ptr<Module> &M;
        ~ModuleFirstCleanup() { M.reset(); }
    } Cleanup{M};

    if (E.VerifyIR) {
        std::string VerMsg;
        raw_string_ostream VerOS(VerMsg);
        if (verifyModule(*M, &VerOS)) {
            fprintf(stderr, "[rustc-fast-jit] IR verify failed for %s:\n%s\n",
                    EntryName.c_str(), VerMsg.c_str());
            return nullptr;
        }
    }

    std::unique_ptr<TargetMachine> TM;
    if (E.JTMB) {
        auto TMOrErr = E.JTMB->createTargetMachine();
        if (!TMOrErr) {
            consumeError(TMOrErr.takeError());
            return nullptr;
        }
        TM = std::move(*TMOrErr);
    }

    // LLVM IR optimization AND machine-code emission run lock-free in parallel across workers!
    LoopAnalysisManager LAM;
    FunctionAnalysisManager FAM;
    CGSCCAnalysisManager CGAM;
    ModuleAnalysisManager MAM;

    PassBuilder PB(TM.get());
    if (TM) {
        FAM.registerPass([&] { return TM->getTargetIRAnalysis(); });
    }
    PB.registerModuleAnalyses(MAM);
    PB.registerCGSCCAnalyses(CGAM);
    PB.registerFunctionAnalyses(FAM);
    PB.registerLoopAnalyses(LAM);
    PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);

    ModulePassManager MPM = PB.buildPerModuleDefaultPipeline(E.OptLevel);
    MPM.run(*M, MAM);

    if (E.Exiting.load(std::memory_order_acquire))
        return nullptr;

    std::unique_ptr<MemoryBuffer> ObjBuf;
    if (TM) {
        SimpleCompiler Compiler(*TM);
        auto ObjOrErr = Compiler(*M);
        if (!ObjOrErr) {
            consumeError(ObjOrErr.takeError());
            return nullptr;
        }
        ObjBuf = std::move(*ObjOrErr);
    }

    if (E.Exiting.load(std::memory_order_acquire))
        return nullptr;

    std::vector<uint8_t> SavedObj;
    if (ObjBuf && E.OnTier1Obj && OrigFnName) {
        const auto *Ptr = reinterpret_cast<const uint8_t *>(ObjBuf->getBufferStart());
        SavedObj.assign(Ptr, Ptr + ObjBuf->getBufferSize());
    }

    uint64_t Id = E.NextCompileId.fetch_add(1, std::memory_order_relaxed);
    std::string JDName = "rjit_jd_" + std::to_string(Id);

    std::lock_guard<std::mutex> Lock(E.JitMu);
    if (E.Exiting.load(std::memory_order_acquire))
        return nullptr;

    auto JDOrErr = E.JIT->createJITDylib(JDName);
    if (!JDOrErr) {
        consumeError(JDOrErr.takeError());
        return nullptr;
    }
    JITDylib &JD = *JDOrErr;
    JD.addGenerator(std::make_unique<SymMapGenerator>(E));
    JD.addToLinkOrder(E.JIT->getMainJITDylib());

    if (ObjBuf) {
        if (Error Err = E.JIT->addObjectFile(JD, std::move(ObjBuf))) {
            consumeError(std::move(Err));
            return nullptr;
        }
    } else {
        ThreadSafeModule TSM(std::move(M), std::move(Ctx));
        if (Error Err = E.JIT->addIRModule(JD, std::move(TSM))) {
            consumeError(std::move(Err));
            return nullptr;
        }
    }

    auto SymOrErr = E.JIT->lookup(JD, EntryName);
    if (!SymOrErr) {
        if (E.StatsEnabled) {
            std::string ErrStr = toString(SymOrErr.takeError());
            fprintf(stderr, "[rustc-fast-jit] lookup(%s) failed: %s\n",
                    EntryName.c_str(), ErrStr.c_str());
        } else {
            consumeError(SymOrErr.takeError());
        }
        return nullptr;
    }

    if (!SavedObj.empty() && E.OnTier1Obj && OrigFnName) {
        E.OnTier1Obj(E.Tier1ObjCtx, IsOsr ? 1 : 0, OrigFnName, HeaderBBIdx,
                     EntryName.c_str(), SavedObj.data(), SavedObj.size());
    }

    return SymOrErr->toPtr<void *>();
}

static void *compileFnInternal(EngineState &E, RustcJitFnDesc *Desc) {
    const char *FnName = descStr(Desc->mod, Desc->fn_name_off);
    if (!FnName)
        return nullptr;

    auto T0 = std::chrono::steady_clock::now();
    void *Result = nullptr;
    auto Ctx = std::make_unique<LLVMContext>();
    std::unique_ptr<Module> M = parseModuleFromDesc(E, *Ctx, Desc->mod);
    if (M) {
        if (Function *F = M->getFunction(FnName)) {
            if (!F->isDeclaration()) {
                uint64_t Id = E.NextCompileId.fetch_add(1, std::memory_order_relaxed);
                std::string EntryName = "__rjit_fn_" + std::to_string(Id);
                F->setName(EntryName);
                F->setComdat(nullptr);
                F->setLinkage(GlobalValue::ExternalLinkage);
                F->setVisibility(GlobalValue::DefaultVisibility);
                F->setDSOLocal(false);

                importCrossCguCallees(E, *Ctx, *M, F, Desc->mod);
                /* Also export original FnName as a strong alias to EntryName so linking
                 * Tier-1 -O2 objects over weakened Tier-0 into <exe>.jit.so directly
                 * replaces Tier-0 with zero prologue overhead (on Mach-O, stubs.S emits
                 * a strong direct branch thunk to avoid ld64 alias-atom issues). */
#ifndef __APPLE__
                if (GlobalValue *Existing = M->getNamedValue(FnName)) {
                    if (auto *DeclF = dyn_cast<Function>(Existing)) {
                        if (DeclF->isDeclaration() && DeclF->getFunctionType() == F->getFunctionType()) {
                            DeclF->replaceAllUsesWith(F);
                            DeclF->eraseFromParent();
                        }
                    }
                }
                if (!M->getNamedValue(FnName)) {
                    GlobalAlias::create(F->getValueType(), 0, GlobalValue::ExternalLinkage,
                                        FnName, F, M.get());
                }
#endif
                Result = optimizeAndCompile(E, std::move(Ctx), std::move(M), EntryName,
                                            /*IsOsr=*/false, FnName, 0);
            }
        }
    }
    auto T1 = std::chrono::steady_clock::now();
    E.TotalCompileUs.fetch_add(
        std::chrono::duration_cast<std::chrono::microseconds>(T1 - T0).count(),
        std::memory_order_relaxed);

    if (Result) {
        __atomic_store_n(&Desc->compiled_fn, Result, __ATOMIC_RELEASE);
        __atomic_store_n(&Desc->state, 2, __ATOMIC_RELEASE);
        if (E.OnFnCompiled) {
            E.OnFnCompiled(E.FallbackCtx, FnName, Result);
        }
        E.FnCompiles.fetch_add(1, std::memory_order_relaxed);
    } else {
        Desc->counter = 0x3fffffff;
        __atomic_store_n(&Desc->state, 3, __ATOMIC_RELEASE);
        E.FnCompileFails.fetch_add(1, std::memory_order_relaxed);
    }
    return Result;
}

static void *compileOsrInternal(EngineState &E, RustcOsrLoopDesc *Desc) {
    const char *FnName = descStr(Desc->mod, Desc->fn_name_off);
    if (!FnName)
        return nullptr;

    auto T0 = std::chrono::steady_clock::now();
    void *Result = nullptr;
    auto Ctx = std::make_unique<LLVMContext>();
    std::unique_ptr<Module> M = parseModuleFromDesc(E, *Ctx, Desc->mod);
    if (M) {
        Function *F = M->getFunction(FnName);
        BasicBlock *H = nullptr;
        if (F && !F->isDeclaration()) {
            uint32_t bi = 0;
            for (BasicBlock &BB : *F) {
                if (bi == Desc->header_bb_idx) {
                    H = &BB;
                    break;
                }
                ++bi;
            }
        }
        if (F && H) {
            DominatorTree DT(*F);
            LoopInfo LI(DT);
            Loop *L = LI.getLoopFor(H);
            DenseMap<BasicBlock *, uint32_t> BBIdx;
            uint32_t bi = 0;
            for (BasicBlock &BB : *F)
                BBIdx[&BB] = bi++;

            OsrLoopLayout Layout;
            if (L && L->getHeader() == H &&
                collectOsrLoopLayout(*F, L, BBIdx, Layout,
                                     /*RequireNoExitPhis=*/true) &&
                Layout.LiveIns.size() == Desc->num_live_ins &&
                Layout.ExitBlocks.size() == Desc->num_exits) {
                uint64_t Id = E.NextCompileId.fetch_add(1, std::memory_order_relaxed);
                std::string OsrName = "__rjit_osr_" + std::to_string(Id);
                Type *I32Ty = Type::getInt32Ty(*Ctx);
                PointerType *PtrTy = PointerType::getUnqual(*Ctx);
                FunctionType *OsrFTy = FunctionType::get(I32Ty, {PtrTy}, false);
                Function *OsrFn = Function::Create(
                    OsrFTy, GlobalValue::ExternalLinkage, OsrName, M.get());
                OsrFn->setCallingConv(CallingConv::C);
                if (!Layout.OrderedUnwindBlocks.empty() && F->hasPersonalityFn()) {
                    OsrFn->setPersonalityFn(F->getPersonalityFn());
                }

                BasicBlock *EntryBB =
                    BasicBlock::Create(*Ctx, "osr.entry", OsrFn);
                IRBuilder<> EB(EntryBB);

                StructType *StateTy = buildOsrStateStructType(*Ctx, Layout);
                Value *StatePtr = OsrFn->getArg(0);

                const DataLayout &DL = M->getDataLayout();
                ValueToValueMapTy VMap;

                struct PromotedAlloca {
                    AllocaInst *LocalAI;
                    Value *OrigPtr;
                    Type *AllocTy;
                    Align Alignment;
                };
                SmallVector<PromotedAlloca, 16> Promoted;
                SmallVector<Value *, 32> UnpackedLiveIns;
                UnpackedLiveIns.reserve(Layout.LiveIns.size());

                auto usedInUnwind = [&](const Value *V) -> bool {
                    if (Layout.UnwindBlocks.empty())
                        return false;
                    for (const User *U : V->users()) {
                        if (const auto *UI = dyn_cast<Instruction>(U)) {
                            if (Layout.UnwindBlocks.count(UI->getParent()))
                                return true;
                        }
                    }
                    return false;
                };

                auto canSafelyPromoteAlloca = [&](const AllocaInst *AI) -> bool {
                    if (!AI->isStaticAlloca() || usedInUnwind(AI))
                        return false;
                    TypeSize Sz = DL.getTypeAllocSize(AI->getAllocatedType());
                    if (Sz.isScalable() || Sz.getFixedValue() == 0 || Sz.getFixedValue() > 256)
                        return false;
                    if (PointerMayBeCaptured(AI, /*ReturnCaptures=*/true))
                        return false;
                    /* Ensure NO derived pointer (GEP/bitcast/PHI/Select/Call) to AI
                     * exists outside the loop that could alias OrigPtr via another LiveIn! */
                    for (const Use &U : AI->uses()) {
                        const auto *UI = dyn_cast<Instruction>(U.getUser());
                        if (!UI)
                            return false;
                        if (Layout.LoopBlocks.count(UI->getParent()))
                            continue;
                        if (const auto *LI = dyn_cast<LoadInst>(UI)) {
                            if (LI->getPointerOperand() == AI)
                                continue;
                            return false;
                        }
                        if (const auto *SI = dyn_cast<StoreInst>(UI)) {
                            if (SI->getPointerOperand() == AI && SI->getValueOperand() != AI)
                                continue;
                            return false;
                        }
                        if (const auto *II = dyn_cast<IntrinsicInst>(UI)) {
                            if (II->isLifetimeStartOrEnd())
                                continue;
                        }
                        return false;
                    }
                    return true;
                };

                for (uint32_t i = 0; i < Layout.LiveIns.size(); ++i) {
                    Value *OrigV = Layout.LiveIns[i];
                    Value *FieldPtr = EB.CreateStructGEP(StateTy, StatePtr, i);
                    Value *Loaded = EB.CreateLoad(OrigV->getType(), FieldPtr);
                    UnpackedLiveIns.push_back(Loaded);

                    if (i >= Layout.HeaderPhis.size()) {
                        if (auto *AI = dyn_cast<AllocaInst>(OrigV)) {
                            if (canSafelyPromoteAlloca(AI)) {
                                TypeSize Sz = DL.getTypeAllocSize(AI->getAllocatedType());
                                AllocaInst *LocalAI = EB.CreateAlloca(
                                    AI->getAllocatedType(), nullptr, "osr.loc");
                                LocalAI->setAlignment(AI->getAlign());
                                EB.CreateMemCpy(LocalAI, AI->getAlign(),
                                                Loaded, AI->getAlign(),
                                                Sz.getFixedValue());
                                Promoted.push_back(
                                    {LocalAI, Loaded, AI->getAllocatedType(),
                                     AI->getAlign()});
                                VMap[OrigV] = LocalAI;
                                continue;
                            }
                        }
                        VMap[OrigV] = Loaded;
                    }
                }

                SmallVector<BasicBlock *, 16> ClonedBlocks;
                ClonedBlocks.reserve(Layout.OrderedLoopBlocks.size() +
                                     Layout.OrderedUnwindBlocks.size());
                for (BasicBlock *BB : Layout.OrderedLoopBlocks) {
                    BasicBlock *CBB = CloneBasicBlock(BB, VMap, ".osr", OsrFn);
                    VMap[BB] = CBB;
                    ClonedBlocks.push_back(CBB);
                }
                for (BasicBlock *UBB : Layout.OrderedUnwindBlocks) {
                    BasicBlock *CUBB =
                        CloneBasicBlock(UBB, VMap, ".osr.unw", OsrFn);
                    VMap[UBB] = CUBB;
                    ClonedBlocks.push_back(CUBB);
                }
                BasicBlock *ClonedH = cast<BasicBlock>(VMap[H]);

                for (uint32_t j = 0; j < Layout.ExitBlocks.size(); ++j) {
                    BasicBlock *ExBB = BasicBlock::Create(
                        *Ctx, "osr.exit." + std::to_string(j), OsrFn);
                    IRBuilder<> XB(ExBB);
                    for (const PromotedAlloca &PA : Promoted) {
                        TypeSize Sz = DL.getTypeAllocSize(PA.AllocTy);
                        XB.CreateMemCpy(PA.OrigPtr, PA.Alignment,
                                        PA.LocalAI, PA.Alignment,
                                        Sz.getFixedValue());
                    }
                    XB.CreateRet(ConstantInt::get(I32Ty, j));
                    VMap[Layout.ExitBlocks[j]] = ExBB;
                }

                uint32_t PhiIdx = 0;
                for (PHINode &CPN : ClonedH->phis()) {
                    SmallVector<std::pair<Value *, BasicBlock *>, 4> BackEdges;
                    for (unsigned k = 0, ke = CPN.getNumIncomingValues(); k < ke; ++k) {
                        BasicBlock *InBB = CPN.getIncomingBlock(k);
                        if (Layout.LoopBlocks.count(InBB)) {
                            BackEdges.push_back({CPN.getIncomingValue(k), InBB});
                        }
                    }
                    while (CPN.getNumIncomingValues() > 0)
                        CPN.removeIncomingValue(0u, /*DeletePHIIfEmpty=*/false);
                    CPN.addIncoming(UnpackedLiveIns[PhiIdx], EntryBB);
                    for (auto &BE : BackEdges)
                        CPN.addIncoming(BE.first, BE.second);
                    ++PhiIdx;
                }

                for (BasicBlock *CBB : ClonedBlocks) {
                    SmallVector<Instruction *, 8> BadLifetimes;
                    for (Instruction &I : *CBB) {
                        RemapInstruction(&I, VMap,
                                         RF_NoModuleLevelChanges |
                                             RF_IgnoreMissingLocals);
                        if (auto *II = dyn_cast<IntrinsicInst>(&I)) {
                            if (II->isLifetimeStartOrEnd() && II->arg_size() >= 1) {
                                Value *Ptr = II->getArgOperand(II->arg_size() - 1);
                                auto *AI = dyn_cast<AllocaInst>(Ptr);
                                if (!AI || AI->getFunction() != OsrFn) {
                                    BadLifetimes.push_back(&I);
                                }
                            }
                        }
                    }
                    for (Instruction *Dead : BadLifetimes) {
                        Dead->eraseFromParent();
                    }
                }

                EB.CreateBr(ClonedH);

                importCrossCguCallees(E, *Ctx, *M, OsrFn, Desc->mod);
                Result = optimizeAndCompile(E, std::move(Ctx), std::move(M), OsrName,
                                            /*IsOsr=*/true, FnName, Desc->header_bb_idx);
            }
        }
    }
    auto T1 = std::chrono::steady_clock::now();
    E.TotalCompileUs.fetch_add(
        std::chrono::duration_cast<std::chrono::microseconds>(T1 - T0).count(),
        std::memory_order_relaxed);

    if (Result) {
        __atomic_store_n(&Desc->compiled_fn, Result, __ATOMIC_RELEASE);
        __atomic_store_n(&Desc->state, 2, __ATOMIC_RELEASE);
        Desc->counter = 1;
        E.OsrCompiles.fetch_add(1, std::memory_order_relaxed);
    } else {
        Desc->counter = 0x3fffffff;
        __atomic_store_n(&Desc->state, 3, __ATOMIC_RELEASE);
        E.OsrCompileFails.fetch_add(1, std::memory_order_relaxed);
    }
    return Result;
}

static void workerLoop(EngineState *E) {
    while (true) {
        WorkItem Item;
        {
            std::unique_lock<std::mutex> Lock(E->QueueMu);
            E->QueueCV.wait(Lock, [&] {
                return E->Exiting.load(std::memory_order_acquire) ||
                       !E->WorkQueue.empty();
            });
            if (E->Exiting.load(std::memory_order_acquire))
                return;
            Item = E->WorkQueue.front();
            E->WorkQueue.pop_front();
            ++E->ActiveWorkers;
        }
        if (!E->Exiting.load(std::memory_order_acquire)) {
            if (Item.IsOsr) {
                compileOsrInternal(*E, static_cast<RustcOsrLoopDesc *>(Item.Desc));
            } else {
                compileFnInternal(*E, static_cast<RustcJitFnDesc *>(Item.Desc));
            }
        }
        {
            std::lock_guard<std::mutex> Lock(E->QueueMu);
            --E->ActiveWorkers;
            if (E->WorkQueue.empty() && E->ActiveWorkers == 0) {
                E->DrainCV.notify_all();
            }
        }
    }
}

static void onProcessExit() {
    if (!g_engine)
        return;
    static std::atomic<bool> ShutdownStarted{false};
    if (ShutdownStarted.exchange(true, std::memory_order_acq_rel))
        return;
    /* Briefly drain already-queued hot Tier-1 jobs (default up to 1.5s) before
     * saving <exe>.jit.so so short-lived CLIs (e.g. gix, rg) persist all hot -O2 code. */
    if (g_engine->OnTier1Obj && !g_engine->Workers.empty()) {
        int DrainMs = 1500;
        if (const char *D = getenv("RUSTC_FAST_JIT_DRAIN_MS")) {
            DrainMs = std::atoi(D);
        }
        if (DrainMs > 0) {
            std::unique_lock<std::mutex> Lock(g_engine->QueueMu);
            g_engine->DrainCV.wait_for(
                Lock, std::chrono::milliseconds(DrainMs), [&] {
                    return g_engine->WorkQueue.empty() && g_engine->ActiveWorkers == 0;
                });
        }
    }
    g_engine->Exiting.store(true, std::memory_order_release);
    g_engine->QueueCV.notify_all();
    for (std::thread &T : g_engine->Workers) {
        if (T.joinable())
            T.join();
    }
    if (g_engine->StatsEnabled) {
        std::lock_guard<std::mutex> Lock(g_engine->SymMu);
        fprintf(stderr,
                "[rustc-fast-jit] mods=%u syms=%zu defs=%zu init=%.2fms | "
                "fn_compiles=%llu (fail=%llu) osr_compiles=%llu (fail=%llu) "
                "osr_entries=%llu | jit_compile=%.2fms\n",
                g_engine->NumModules,
                static_cast<size_t>(g_engine->SymMap.size()),
                static_cast<size_t>(g_engine->DefFnMap.size()),
                g_engine->InitUs / 1000.0,
                static_cast<unsigned long long>(g_engine->FnCompiles.load()),
                static_cast<unsigned long long>(g_engine->FnCompileFails.load()),
                static_cast<unsigned long long>(g_engine->OsrCompiles.load()),
                static_cast<unsigned long long>(g_engine->OsrCompileFails.load()),
                static_cast<unsigned long long>(g_engine->OsrEntries.load()),
                g_engine->TotalCompileUs.load() / 1000.0);
    }
}

} // namespace

extern "C" void rustc_fast_jit_engine_shutdown(void) {
    onProcessExit();
}

extern "C" void rustc_fast_jit_engine_init(const RustcJitModuleDesc *Start,
                                           const RustcJitModuleDesc *Stop) {
    if (g_engine && g_engine->Initialized)
        return;

    auto T0 = std::chrono::steady_clock::now();
    auto *E = new EngineState();
    E->StatsEnabled = (getenv("RUSTC_FAST_JIT_STATS") != nullptr);
    E->VerifyIR = (getenv("RUSTC_FAST_JIT_VERIFY") != nullptr);
    if (const char *MaxC = getenv("RUSTC_FAST_JIT_MAX_COMPILES")) {
        int v = std::atoi(MaxC);
        if (v > 0)
            E->MaxCompiles = static_cast<uint32_t>(v);
    }
    if (const char *Opt = getenv("RUSTC_FAST_JIT_OPT")) {
        if (std::strcmp(Opt, "O1") == 0)
            E->OptLevel = OptimizationLevel::O1;
        else if (std::strcmp(Opt, "O3") == 0)
            E->OptLevel = OptimizationLevel::O3;
    }

    InitializeNativeTarget();
    InitializeNativeTargetAsmPrinter();
    InitializeNativeTargetAsmParser();
    E->HostCPUFeatures = sys::getHostCPUFeatures();

    auto JTMBOrErr = JITTargetMachineBuilder::detectHost();
    if (!JTMBOrErr) {
        consumeError(JTMBOrErr.takeError());
        return;
    }
    JTMBOrErr->setCodeGenOptLevel(CodeGenOptLevel::Default);
    JTMBOrErr->setRelocationModel(Reloc::PIC_);
    JTMBOrErr->setCodeModel(CodeModel::Small);
    JTMBOrErr->getOptions().EmulatedTLS = false;
    E->JTMB = *JTMBOrErr;

    auto JITOrErr = LLJITBuilder()
                        .setJITTargetMachineBuilder(std::move(*JTMBOrErr))
                        .create();
    if (!JITOrErr) {
        consumeError(JITOrErr.takeError());
        return;
    }
    E->JIT = std::move(*JITOrErr);

    if (Start && Stop && Start < Stop) {
        const uint8_t *Cur = reinterpret_cast<const uint8_t *>(Start);
        const uint8_t *End = reinterpret_cast<const uint8_t *>(Stop);
        while (Cur + sizeof(RustcJitModuleDesc) <= End) {
            const auto *Desc = reinterpret_cast<const RustcJitModuleDesc *>(Cur);
            if (Desc->magic != RUSTC_JIT_MOD_MAGIC) {
                Cur += 8;
                continue;
            }
            ++E->NumModules;
            for (uint32_t i = 0; i < Desc->num_syms; ++i) {
                const RustcJitSymEntry &SE = Desc->syms[i];
                const char *Name = descStr(Desc, SE.name_off);
                if (Name && SE.addr) {
                    E->SymMap.try_emplace(Name,
                                          reinterpret_cast<uint64_t>(SE.addr));
                }
            }
            for (uint32_t i = 0; i < Desc->num_def_fns; ++i) {
                const char *FN = descStr(Desc, Desc->def_fn_offs[i]);
                if (FN) {
                    E->DefFnMap.try_emplace(FN, Desc);
                }
            }
            Cur += sizeof(RustcJitModuleDesc);
        }
    }

    E->JIT->getMainJITDylib().addGenerator(
        std::make_unique<SymMapGenerator>(*E));

    // Spawn 4 background JIT worker threads (parallel LLVM O2 optimization!).
    int NumWorkers = 4;
    if (const char *W = getenv("RUSTC_FAST_JIT_WORKERS")) {
        int v = std::atoi(W);
        if (v >= 1 && v <= 8)
            NumWorkers = v;
    }
    if (!getenv("RUSTC_FAST_JIT_SYNC")) {
        for (int i = 0; i < NumWorkers; ++i) {
            E->Workers.emplace_back(workerLoop, E);
        }
    }

    auto T1 = std::chrono::steady_clock::now();
    E->InitUs = std::chrono::duration_cast<std::chrono::microseconds>(T1 - T0).count();
    E->Initialized = true;
    g_engine = E;
}

extern "C" void rustc_fast_jit_set_lazy_jit_hooks(RustcJitFallbackSymFn FallbackSym,
                                             RustcJitOnFnCompiledFn OnFnCompiled,
                                             void *Ctx) {
    if (!g_engine || !g_engine->Initialized)
        return;
    g_engine->FallbackSym = FallbackSym;
    g_engine->OnFnCompiled = OnFnCompiled;
    g_engine->FallbackCtx = Ctx;
}

extern "C" void rustc_fast_jit_set_tier1_obj_cb(RustcJitOnTier1ObjFn Cb, void *Ctx) {
    if (!g_engine || !g_engine->Initialized)
        return;
    g_engine->OnTier1Obj = Cb;
    g_engine->Tier1ObjCtx = Ctx;
}

extern "C" void rustc_fast_jit_register_module(const RustcJitModuleDesc *Desc) {
    if (!g_engine || !g_engine->Initialized || !Desc || Desc->magic != RUSTC_JIT_MOD_MAGIC)
        return;
    std::lock_guard<std::mutex> Lock(g_engine->SymMu);
    ++g_engine->NumModules;
    for (uint32_t i = 0; i < Desc->num_syms; ++i) {
        const RustcJitSymEntry &SE = Desc->syms[i];
        const char *Name = descStr(Desc, SE.name_off);
        if (Name && SE.addr) {
            g_engine->SymMap.try_emplace(Name, reinterpret_cast<uint64_t>(SE.addr));
        }
    }
    for (uint32_t i = 0; i < Desc->num_def_fns; ++i) {
        const char *FN = descStr(Desc, Desc->def_fn_offs[i]);
        if (FN) {
            g_engine->DefFnMap.try_emplace(FN, Desc);
        }
    }
}

extern "C" void rustc_fast_jit_enqueue_fn(RustcJitFnDesc *Desc) {
    if (!g_engine || !g_engine->Initialized || !Desc)
        return;
    if (g_engine->Exiting.load(std::memory_order_acquire) ||
        g_engine->TotalAttempts.fetch_add(1, std::memory_order_relaxed) >= g_engine->MaxCompiles) {
        __atomic_store_n(&Desc->state, 3, __ATOMIC_RELEASE);
        Desc->counter = 0x3fffffff;
        return;
    }
    {
        std::lock_guard<std::mutex> Lock(g_engine->QueueMu);
        g_engine->WorkQueue.push_back({false, Desc});
    }
    g_engine->QueueCV.notify_one();
}

extern "C" void rustc_fast_jit_enqueue_osr(RustcOsrLoopDesc *Desc) {
    if (!g_engine || !g_engine->Initialized || !Desc)
        return;
    if (g_engine->Exiting.load(std::memory_order_acquire) ||
        g_engine->OsrAttempts.fetch_add(1, std::memory_order_relaxed) >= g_engine->MaxOsrCompiles) {
        __atomic_store_n(&Desc->state, 3, __ATOMIC_RELEASE);
        Desc->counter = 0x3fffffff;
        return;
    }
    {
        std::lock_guard<std::mutex> Lock(g_engine->QueueMu);
        // Prioritize OSR loops at the front of the queue!
        g_engine->WorkQueue.push_front({true, Desc});
    }
    g_engine->QueueCV.notify_one();
}

extern "C" void *rustc_fast_jit_compile_fn_impl(RustcJitFnDesc *Desc) {
    if (!g_engine || !g_engine->Initialized || !Desc || !Desc->mod)
        return nullptr;

    void *Existing = __atomic_load_n(&Desc->compiled_fn, __ATOMIC_ACQUIRE);
    if (Existing)
        return Existing;

    int32_t Expected = 0;
    if (!__atomic_compare_exchange_n(&Desc->state, &Expected, 1, false,
                                     __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        return __atomic_load_n(&Desc->compiled_fn, __ATOMIC_ACQUIRE);
    }

    if (g_engine->TotalAttempts.fetch_add(1, std::memory_order_relaxed) >= g_engine->MaxCompiles) {
        Desc->counter = 0x3fffffff;
        __atomic_store_n(&Desc->state, 3, __ATOMIC_RELEASE);
        return nullptr;
    }

    return compileFnInternal(*g_engine, Desc);
}

extern "C" int32_t rustc_fast_osr_enter_impl(RustcOsrLoopDesc *Desc,
                                             void *OsrState) {
    if (!g_engine || !g_engine->Initialized || !Desc || !Desc->mod)
        return -1;

    typedef int32_t (*OsrFnTy)(void *);
    if (void *Existing = __atomic_load_n(&Desc->compiled_fn, __ATOMIC_ACQUIRE)) {
        g_engine->OsrEntries.fetch_add(1, std::memory_order_relaxed);
        return reinterpret_cast<OsrFnTy>(Existing)(OsrState);
    }

    int32_t Expected = 0;
    if (!__atomic_compare_exchange_n(&Desc->state, &Expected, 1, false,
                                     __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        if (void *Ready = __atomic_load_n(&Desc->compiled_fn, __ATOMIC_ACQUIRE)) {
            g_engine->OsrEntries.fetch_add(1, std::memory_order_relaxed);
            return reinterpret_cast<OsrFnTy>(Ready)(OsrState);
        }
        return -1;
    }

    if (g_engine->TotalAttempts.fetch_add(1, std::memory_order_relaxed) >= g_engine->MaxCompiles) {
        Desc->counter = 0x3fffffff;
        __atomic_store_n(&Desc->state, 3, __ATOMIC_RELEASE);
        return -1;
    }

    void *Result = compileOsrInternal(*g_engine, Desc);
    if (Result) {
        g_engine->OsrEntries.fetch_add(1, std::memory_order_relaxed);
        return reinterpret_cast<OsrFnTy>(Result)(OsrState);
    }
    return -1;
}
