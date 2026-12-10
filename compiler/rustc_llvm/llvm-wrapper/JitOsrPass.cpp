#include "LLVMWrapper.h"
#include "jit_rt/rustc_fast_jit_abi.h"
#include "jit_rt/rustc_fast_osr_common.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Bitcode/BitcodeWriter.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/Compression.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Support/xxhash.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/ModuleUtils.h"

#include <cstdio>
#include <string>
#include <vector>

using namespace llvm;
using namespace rustc_fast_jit;

namespace {

struct JitStrTabBuilder {
    std::string Data;
    StringMap<uint32_t> Offsets;

    uint32_t intern(StringRef S) {
        auto It = Offsets.find(S);
        if (It != Offsets.end())
            return It->second;
        uint32_t Off = static_cast<uint32_t>(Data.size());
        Data.append(S.data(), S.size());
        Data.push_back('\0');
        Offsets.try_emplace(S, Off);
        return Off;
    }
};

void collectLoopsRecursive(Loop *L, SmallVectorImpl<Loop *> &Out) {
    Out.push_back(L);
    for (Loop *Sub : L->getSubLoops()) {
        collectLoopsRecursive(Sub, Out);
    }
}

void copyAbiCallAttrs(Function &F, CallInst *CI) {
    LLVMContext &Ctx = F.getContext();
    AttributeList FnAttrs = F.getAttributes();
    SmallVector<AttributeSet, 8> ArgAttrSets;
    ArgAttrSets.reserve(F.arg_size());
    for (unsigned i = 0; i < F.arg_size(); ++i) {
        AttrBuilder AB(Ctx);
        AttributeSet AS = FnAttrs.getParamAttrs(i);
        for (Attribute A : AS) {
            if (A.isEnumAttribute()) {
                switch (A.getKindAsEnum()) {
                case Attribute::InReg:
                case Attribute::SExt:
                case Attribute::ZExt:
                case Attribute::NoUndef:
                case Attribute::NonNull:
                case Attribute::Nest:
                    AB.addAttribute(A);
                    break;
                default:
                    break;
                }
            } else if (A.isIntAttribute()) {
                switch (A.getKindAsEnum()) {
                case Attribute::Alignment:
                case Attribute::Dereferenceable:
                case Attribute::DereferenceableOrNull:
                    AB.addAttribute(A);
                    break;
                default:
                    break;
                }
            } else if (A.isTypeAttribute()) {
                switch (A.getKindAsEnum()) {
                case Attribute::StructRet:
                case Attribute::ByVal:
                case Attribute::ByRef:
                case Attribute::ElementType:
                    AB.addAttribute(A);
                    break;
                default:
                    break;
                }
            }
        }
        ArgAttrSets.push_back(AttributeSet::get(Ctx, AB));
    }

    AttrBuilder RetAB(Ctx);
    for (Attribute A : FnAttrs.getRetAttrs()) {
        if (A.isEnumAttribute()) {
            switch (A.getKindAsEnum()) {
            case Attribute::InReg:
            case Attribute::SExt:
            case Attribute::ZExt:
            case Attribute::NoUndef:
                RetAB.addAttribute(A);
                break;
            default:
                break;
            }
        }
    }

    CI->setAttributes(AttributeList::get(
        Ctx, AttributeSet(), AttributeSet::get(Ctx, RetAB), ArgAttrSets));
    CI->setCallingConv(F.getCallingConv());
}

struct OsrPlan {
    Function *F;
    OsrLoopLayout Layout;
};

} // namespace

static void prepareJitOsrImpl(LLVMModuleRef ModRef,
                              uint32_t CallThreshold,
                              uint32_t OsrThreshold,
                              bool CompressBitcode) {
    Module &M = *unwrap(ModRef);
    LLVMContext &Ctx = M.getContext();

    // 1. Collect eligible defined functions.
    //    Keep all eligible defined functions in bitcode/def_fns for Tier-1 inlining,
    //    but only instrument non-trivial functions (>= 20 insts or containing a loop)
    //    to minimize Tier-0 overhead and compile time.
    SmallVector<Function *, 64> AllDefinedFns;
    SmallVector<Function *, 64> InstrumentFns;
    for (Function &F : M) {
        if (F.isDeclaration() || F.isIntrinsic())
            continue;
        if (isFunctionJitEligible(F)) {
            AllDefinedFns.push_back(&F);
            uint32_t InstCount = 0;
            uint32_t BBCount = 0;
            for (BasicBlock &BB : F) {
                ++BBCount;
                InstCount += BB.size();
                if (InstCount >= 20)
                    break;
            }
            if (InstCount >= 20 || BBCount >= 3)
                InstrumentFns.push_back(&F);
        }
    }
    if (AllDefinedFns.empty())
        return;

    // 2. Rename all local (internal/private) globals & functions to globally
    //    unique per-CGU names so cross-CGU bitcode merging never collides.
    std::string HashInput = M.getModuleIdentifier();
    HashInput.append(AllDefinedFns.front()->getName().str());
    uint64_t CguHash = xxh3_64bits(HashInput);
    char PrefixBuf[32];
    std::snprintf(PrefixBuf, sizeof(PrefixBuf), "__rj_%016llx_",
                  static_cast<unsigned long long>(CguHash));
    std::string Prefix(PrefixBuf);

    uint32_t LocalIdx = 0;
    bool IsMachO = Triple(M.getTargetTriple()).isOSBinFormatMachO();
    auto LocalVis = IsMachO ? GlobalValue::DefaultVisibility : GlobalValue::HiddenVisibility;
    for (GlobalVariable &GV : M.globals()) {
        if (GV.hasLocalLinkage() && !GV.isThreadLocal() && !GV.getName().starts_with("llvm.")) {
            GV.setName(Prefix + "g" + std::to_string(LocalIdx++));
            GV.setLinkage(GlobalValue::ExternalLinkage);
            GV.setVisibility(LocalVis);
        }
    }
    for (Function &F : M) {
        if (!F.isIntrinsic() && F.hasLocalLinkage() &&
            !F.getName().starts_with("llvm.")) {
            F.setName(Prefix + "f" + std::to_string(LocalIdx++));
            F.setLinkage(GlobalValue::ExternalLinkage);
            F.setVisibility(LocalVis);
        }
    }
    for (GlobalAlias &GA : M.aliases()) {
        if (GA.hasLocalLinkage()) {
            GA.setName(Prefix + "a" + std::to_string(LocalIdx++));
            GA.setLinkage(GlobalValue::ExternalLinkage);
            GA.setVisibility(LocalVis);
        }
    }

    // 3. Prepare OSR loops BEFORE snapshotting bitcode.
    std::vector<OsrPlan> OsrPlans;
    if (OsrThreshold > 0) {
        for (Function *F : InstrumentFns) {
            if (F->size() < 2)
                continue;
            DominatorTree DT(*F);
            LoopInfo LI(DT);
            SmallVector<Loop *, 16> Loops;
            for (Loop *Top : LI)
                collectLoopsRecursive(Top, Loops);
            if (Loops.empty())
                continue;
            if (Loops.size() > 16)
                Loops.resize(16);

            DenseMap<BasicBlock *, uint32_t> TmpBBIdx;
            uint32_t bi = 0;
            for (BasicBlock &BB : *F)
                TmpBBIdx[&BB] = bi++;

            SmallVector<Loop *, 16> DemotedLoops;
            for (Loop *L : Loops) {
                OsrLoopLayout Pre;
                if (!collectOsrLoopLayout(*F, L, TmpBBIdx, Pre,
                                          /*RequireNoExitPhis=*/false)) {
                    continue;
                }
                SmallVector<Instruction *, 16> LiveOuts;
                for (BasicBlock *BB : Pre.OrderedLoopBlocks) {
                    for (Instruction &I : *BB) {
                        bool UsedOutside = false;
                        for (User *U : I.users()) {
                            if (auto *UI = dyn_cast<Instruction>(U)) {
                                if (!Pre.LoopBlocks.count(UI->getParent())) {
                                    UsedOutside = true;
                                    break;
                                }
                            }
                        }
                        if (UsedOutside) {
                            if (!isOsrSupportedType(I.getType())) {
                                LiveOuts.clear();
                                goto skip_loop;
                            }
                            LiveOuts.push_back(&I);
                        }
                    }
                }
                {
                    BasicBlock::iterator InsertPt = F->getEntryBlock().begin();
                    for (Instruction *I : LiveOuts)
                        DemoteRegToStack(*I, /*VolatileLoads=*/false, InsertPt);
                    for (BasicBlock *ExitBB : Pre.ExitBlocks) {
                        SmallVector<PHINode *, 8> ExitPhis;
                        for (PHINode &PN : ExitBB->phis()) {
                            if (!isOsrSupportedType(PN.getType()))
                                goto skip_loop;
                            ExitPhis.push_back(&PN);
                        }
                        for (PHINode *PN : ExitPhis)
                            DemotePHIToStack(PN, InsertPt);
                    }
                }
                DemotedLoops.push_back(L);
            skip_loop:;
            }

            if (DemotedLoops.empty())
                continue;

            DenseMap<BasicBlock *, uint32_t> CleanBBIdx;
            bi = 0;
            for (BasicBlock &BB : *F)
                CleanBBIdx[&BB] = bi++;

            for (Loop *L : DemotedLoops) {
                OsrLoopLayout Layout;
                if (collectOsrLoopLayout(*F, L, CleanBBIdx, Layout,
                                         /*RequireNoExitPhis=*/true)) {
                    OsrPlans.push_back(OsrPlan{F, std::move(Layout)});
                }
            }
        }
    }

    // 4. Snapshot clean pre-instrumentation LLVM bitcode for this CGU.
    SmallVector<char, 0> RawBC;
    {
        raw_svector_ostream BCOS(RawBC);
        WriteBitcodeToFile(M, BCOS);
    }

    uint32_t RawLen = static_cast<uint32_t>(RawBC.size());
    uint32_t EncLen = RawLen;
    uint32_t StoredRawLen = 0;
    SmallVector<uint8_t, 0> CompBC;
    ArrayRef<uint8_t> FinalBC(
        reinterpret_cast<const uint8_t *>(RawBC.data()), RawBC.size());

    if (CompressBitcode && compression::zstd::isAvailable() && RawLen > 512) {
        // Fast negative zstd level (-1) compresses ~2x at ~1 GB/s.
        compression::zstd::compress(FinalBC, CompBC, -1);
        if (!CompBC.empty() && CompBC.size() < RawLen) {
            FinalBC = CompBC;
            EncLen = static_cast<uint32_t>(CompBC.size());
            StoredRawLen = RawLen;
        }
    }

    // 5. Build compact relocation-minimal strtab, syms, def_fn_offs, and
    //    RustcJitModuleDesc in section "rustc_jit_mods".
    IntegerType *I32Ty = Type::getInt32Ty(Ctx);
    PointerType *PtrTy = PointerType::getUnqual(Ctx);

    JitStrTabBuilder StrTab;

    // Collect snapshot of existing GVs BEFORE creating metadata GVs.
    SmallVector<GlobalValue *, 128> SnapshotGVs;
    for (Function &F : M) {
        if (!F.isIntrinsic())
            SnapshotGVs.push_back(&F);
    }
    for (GlobalVariable &GV : M.globals()) {
        SnapshotGVs.push_back(&GV);
    }
    for (GlobalAlias &GA : M.aliases()) {
        SnapshotGVs.push_back(&GA);
    }

    // RustcJitSymEntry = { ptr addr, i32 name_off, i32 pad }
    StructType *SymEntryTy = StructType::get(Ctx, {PtrTy, I32Ty, I32Ty});
    SmallVector<Constant *, 128> SymEntries;
    SmallPtrSet<const GlobalValue *, 32> SeenSyms;
    for (GlobalValue *GV : SnapshotGVs) {
        if (!SeenSyms.insert(GV).second)
            continue;
        if (GV->isThreadLocal() || GV->hasAvailableExternallyLinkage())
            continue;
        StringRef Name = GV->getName();
        if (Name.empty() || Name.starts_with("llvm.") ||
            Name.starts_with("__rustc_jit_") || Name.starts_with("__rustc_osr_"))
            continue;
        if (GV->isDeclaration() && GV->use_empty())
            continue;
        if (auto *GO = dyn_cast<GlobalObject>(GV)) {
            if (GO->hasMetadata(LLVMContext::MD_associated))
                continue;
        }
        uint32_t Off = StrTab.intern(Name);
        Constant *SymFields[] = {
            GV, ConstantInt::get(I32Ty, Off), ConstantInt::get(I32Ty, 0)};
        SymEntries.push_back(ConstantStruct::get(SymEntryTy, SymFields));
    }

    SmallVector<uint32_t, 64> DefFnOffs;
    DefFnOffs.reserve(AllDefinedFns.size());
    for (Function *F : AllDefinedFns) {
        DefFnOffs.push_back(StrTab.intern(F->getName()));
    }

    // Also pre-intern all names needed by OSR and FnDesc so strtab is complete!
    SmallVector<uint32_t, 32> OsrFnNameOffs;
    OsrFnNameOffs.reserve(OsrPlans.size());
    for (const OsrPlan &Plan : OsrPlans)
        OsrFnNameOffs.push_back(StrTab.intern(Plan.F->getName()));

    SmallVector<uint32_t, 64> InstFnNameOffs;
    InstFnNameOffs.reserve(InstrumentFns.size());
    for (Function *F : InstrumentFns)
        InstFnNameOffs.push_back(StrTab.intern(F->getName()));

    // Emit single bitcode blob & single strtab blob (ZERO per-string relocations!).
    Constant *BCInit = ConstantDataArray::get(Ctx, FinalBC);
    auto *BCGV = new GlobalVariable(M, BCInit->getType(), /*isConstant=*/true,
                                    GlobalValue::PrivateLinkage, BCInit, "");
    BCGV->setUnnamedAddr(GlobalValue::UnnamedAddr::Global);

    if (StrTab.Data.empty())
        StrTab.Data.push_back('\0');
    ArrayRef<uint8_t> StrBytes(
        reinterpret_cast<const uint8_t *>(StrTab.Data.data()),
        StrTab.Data.size());
    Constant *StrInit = ConstantDataArray::get(Ctx, StrBytes);
    auto *StrTabGV = new GlobalVariable(M, StrInit->getType(), /*isConstant=*/true,
                                        GlobalValue::PrivateLinkage, StrInit, "");
    StrTabGV->setUnnamedAddr(GlobalValue::UnnamedAddr::Global);

    Constant *SymsPtr = ConstantPointerNull::get(PtrTy);
    if (!SymEntries.empty()) {
        ArrayType *SymsArrTy = ArrayType::get(SymEntryTy, SymEntries.size());
        auto *SymsGV = new GlobalVariable(
            M, SymsArrTy, /*isConstant=*/true, GlobalValue::PrivateLinkage,
            ConstantArray::get(SymsArrTy, SymEntries), "");
        SymsPtr = SymsGV;
    }

    Constant *DefFnsPtr = ConstantPointerNull::get(PtrTy);
    if (!DefFnOffs.empty()) {
        Constant *DefInit =
            ConstantDataArray::get(Ctx, ArrayRef<uint32_t>(DefFnOffs));
        auto *DefFnsGV = new GlobalVariable(
            M, DefInit->getType(), /*isConstant=*/true,
            GlobalValue::PrivateLinkage, DefInit, "");
        DefFnsGV->setUnnamedAddr(GlobalValue::UnnamedAddr::Global);
        DefFnsPtr = DefFnsGV;
    }

    // RustcJitModuleDesc:
    // { i32 magic, i32 bc_len, i32 bc_raw_len, i32 num_syms, i32 num_def_fns,
    //   i32 strtab_len, ptr bc_data, ptr strtab, ptr syms, ptr def_fn_offs }
    StructType *ModDescTy = StructType::get(
        Ctx,
        {I32Ty, I32Ty, I32Ty, I32Ty, I32Ty, I32Ty, PtrTy, PtrTy, PtrTy, PtrTy});
    Constant *ModDescFields[] = {
        ConstantInt::get(I32Ty, RUSTC_JIT_MOD_MAGIC),
        ConstantInt::get(I32Ty, EncLen),
        ConstantInt::get(I32Ty, StoredRawLen),
        ConstantInt::get(I32Ty, static_cast<uint32_t>(SymEntries.size())),
        ConstantInt::get(I32Ty, static_cast<uint32_t>(DefFnOffs.size())),
        ConstantInt::get(I32Ty, static_cast<uint32_t>(StrTab.Data.size())),
        BCGV,
        StrTabGV,
        SymsPtr,
        DefFnsPtr};
    Constant *ModDescInit = ConstantStruct::get(ModDescTy, ModDescFields);
    auto *ModDescGV = new GlobalVariable(
        M, ModDescTy, /*isConstant=*/true, GlobalValue::PrivateLinkage,
        ModDescInit, Prefix + "mod_desc");
    ModDescGV->setSection(Triple(M.getTargetTriple()).isOSBinFormatMachO()
                              ? "__DATA,rustc_jit_mods"
                              : "rustc_jit_mods");
    ModDescGV->setAlignment(Align(8));
    appendToUsed(M, {ModDescGV});

    FunctionCallee CompileFnHelper = M.getOrInsertFunction(
        "__rustc_jit_compile_fn", FunctionType::get(PtrTy, {PtrTy}, false));
    FunctionCallee OsrEnterHelper = M.getOrInsertFunction(
        "__rustc_osr_enter",
        FunctionType::get(I32Ty, {PtrTy, PtrTy}, false));

    // 6. Insert Tier-0 OSR loop backedge checks.
    // RustcOsrLoopDesc:
    // { ptr compiled_fn, i32 counter, i32 state, ptr mod,
    //   i32 fn_name_off, i32 header_bb_idx, i32 num_live_ins, i32 num_exits }
    StructType *OsrDescTy = StructType::get(
        Ctx, {PtrTy, I32Ty, I32Ty, PtrTy, I32Ty, I32Ty, I32Ty, I32Ty});

    for (size_t idx = 0; idx < OsrPlans.size(); ++idx) {
        OsrPlan &Plan = OsrPlans[idx];
        Function *F = Plan.F;
        OsrLoopLayout &Layout = Plan.Layout;
        BasicBlock *H = Layout.Header;

        StructType *StateTy = buildOsrStateStructType(Ctx, Layout);
        IRBuilder<> EntryB(&F->getEntryBlock(), F->getEntryBlock().begin());
        AllocaInst *StateAlloca =
            EntryB.CreateAlloca(StateTy, nullptr, "osr.state");

        Constant *OsrDescFields[] = {
            ConstantPointerNull::get(PtrTy),
            ConstantInt::get(I32Ty, OsrThreshold),
            ConstantInt::get(I32Ty, 0),
            ModDescGV,
            ConstantInt::get(I32Ty, OsrFnNameOffs[idx]),
            ConstantInt::get(I32Ty, Layout.HeaderBBIdx),
            ConstantInt::get(I32Ty, static_cast<uint32_t>(Layout.LiveIns.size())),
            ConstantInt::get(I32Ty, static_cast<uint32_t>(Layout.ExitBlocks.size()))};
        Constant *OsrDescInit = ConstantStruct::get(OsrDescTy, OsrDescFields);
        std::string OsrDescName =
            "__rjosr_d_" + std::to_string(Layout.HeaderBBIdx) + "_" + F->getName().str();
        auto *OsrDescGV = new GlobalVariable(
            M, OsrDescTy, /*isConstant=*/false, GlobalValue::ExternalLinkage,
            OsrDescInit, OsrDescName);
        OsrDescGV->setVisibility(LocalVis);
        OsrDescGV->setAlignment(Align(8));

        BasicBlock *HBody =
            H->splitBasicBlock(H->getFirstNonPHIIt(), "osr.b");
        BasicBlock *HSlow = BasicBlock::Create(Ctx, "osr.s", F, HBody);

        H->getTerminator()->eraseFromParent();
        IRBuilder<> HB(H);
        Value *CntPtr = HB.CreateStructGEP(OsrDescTy, OsrDescGV, 1);
        Value *Cnt = HB.CreateLoad(I32Ty, CntPtr);
        Value *CntDec = HB.CreateSub(Cnt, ConstantInt::get(I32Ty, 1));
        HB.CreateStore(CntDec, CntPtr);
        Value *Hit = HB.CreateICmpSLE(CntDec, ConstantInt::get(I32Ty, 0));
        HB.CreateCondBr(Hit, HSlow, HBody);

        IRBuilder<> SB(HSlow);
        for (uint32_t i = 0; i < Layout.LiveIns.size(); ++i) {
            Value *FieldPtr = SB.CreateStructGEP(StateTy, StateAlloca, i);
            SB.CreateStore(Layout.LiveIns[i], FieldPtr);
        }
        Value *ExitId =
            SB.CreateCall(OsrEnterHelper, {OsrDescGV, StateAlloca});
        SwitchInst *SW =
            SB.CreateSwitch(ExitId, HBody, Layout.ExitBlocks.size());
        for (uint32_t j = 0; j < Layout.ExitBlocks.size(); ++j) {
            SW->addCase(ConstantInt::get(I32Ty, j), Layout.ExitBlocks[j]);
        }
    }

    // 7. Insert Tier-0 function-entry dispatch checks.
    // RustcJitFnDesc: { ptr compiled_fn, i32 counter, i32 state, ptr mod, i32 fn_name_off, i32 pad }
    if (CallThreshold > 0) {
        StructType *FnDescTy =
            StructType::get(Ctx, {PtrTy, I32Ty, I32Ty, PtrTy, I32Ty, I32Ty});
        for (size_t idx = 0; idx < InstrumentFns.size(); ++idx) {
            Function *F = InstrumentFns[idx];
            BasicBlock &EntryBB = F->getEntryBlock();
            BasicBlock::iterator SplitIt = EntryBB.begin();
            while (SplitIt != EntryBB.end()) {
                if (auto *AI = dyn_cast<AllocaInst>(&*SplitIt)) {
                    if (AI->isStaticAlloca()) {
                        ++SplitIt;
                        continue;
                    }
                }
                break;
            }
            if (SplitIt == EntryBB.end())
                continue;

            Constant *FnDescFields[] = {
                ConstantPointerNull::get(PtrTy),
                ConstantInt::get(I32Ty, CallThreshold),
                ConstantInt::get(I32Ty, 0),
                ModDescGV,
                ConstantInt::get(I32Ty, InstFnNameOffs[idx]),
                ConstantInt::get(I32Ty, 0)};
            Constant *FnDescInit = ConstantStruct::get(FnDescTy, FnDescFields);
            auto *FnDescGV = new GlobalVariable(
                M, FnDescTy, /*isConstant=*/false, GlobalValue::InternalLinkage,
                FnDescInit, "");
            FnDescGV->setAlignment(Align(8));

            BasicBlock *Tier0Body = EntryBB.splitBasicBlock(SplitIt, "j.t0");
            BasicBlock *CallTier1 = BasicBlock::Create(Ctx, "j.t1", F, Tier0Body);
            BasicBlock *CheckCnt = BasicBlock::Create(Ctx, "j.ck", F, Tier0Body);
            BasicBlock *DoCompile = BasicBlock::Create(Ctx, "j.cp", F, Tier0Body);
            BasicBlock *CallTier1New =
                BasicBlock::Create(Ctx, "j.t1n", F, Tier0Body);

            EntryBB.getTerminator()->eraseFromParent();
            IRBuilder<> EB(&EntryBB);
            Value *OptPtrSlot = EB.CreateStructGEP(FnDescTy, FnDescGV, 0);
            LoadInst *OptPtr = EB.CreateLoad(PtrTy, OptPtrSlot);
            OptPtr->setAtomic(AtomicOrdering::Acquire);
            OptPtr->setAlignment(Align(8));
            Value *HasOpt =
                EB.CreateICmpNE(OptPtr, ConstantPointerNull::get(PtrTy));
            EB.CreateCondBr(HasOpt, CallTier1, CheckCnt);

            IRBuilder<> CB(CheckCnt);
            Value *CntSlot = CB.CreateStructGEP(FnDescTy, FnDescGV, 1);
            Value *Cnt = CB.CreateLoad(I32Ty, CntSlot);
            Value *CntDec = CB.CreateSub(Cnt, ConstantInt::get(I32Ty, 1));
            CB.CreateStore(CntDec, CntSlot);
            Value *Hit = CB.CreateICmpSLE(CntDec, ConstantInt::get(I32Ty, 0));
            CB.CreateCondBr(Hit, DoCompile, Tier0Body);

            IRBuilder<> DB(DoCompile);
            Value *NewOpt = DB.CreateCall(CompileFnHelper, {FnDescGV});
            Value *Ok =
                DB.CreateICmpNE(NewOpt, ConstantPointerNull::get(PtrTy));
            DB.CreateCondBr(Ok, CallTier1New, Tier0Body);

            auto emitForwardCall = [&](BasicBlock *BB, Value *TargetPtr) {
                IRBuilder<> FB(BB);
                SmallVector<Value *, 8> Args;
                for (Argument &Arg : F->args())
                    Args.push_back(&Arg);
                CallInst *CI = FB.CreateCall(F->getFunctionType(), TargetPtr, Args);
                copyAbiCallAttrs(*F, CI);
                if (F->getReturnType()->isVoidTy())
                    FB.CreateRetVoid();
                else
                    FB.CreateRet(CI);
            };
            emitForwardCall(CallTier1, OptPtr);
            emitForwardCall(CallTier1New, NewOpt);
        }
    }
}

extern "C" void LLVMRustPrepareJitOsr(LLVMModuleRef ModRef,
                                      uint32_t CallThreshold,
                                      uint32_t OsrThreshold) {
    prepareJitOsrImpl(ModRef, CallThreshold, OsrThreshold, /*CompressBitcode=*/true);
}

extern "C" void LLVMRustPrepareLazyJitOsr(LLVMModuleRef ModRef,
                                         uint32_t CallThreshold,
                                         uint32_t OsrThreshold) {
    prepareJitOsrImpl(ModRef, CallThreshold, OsrThreshold, /*CompressBitcode=*/false);
}
