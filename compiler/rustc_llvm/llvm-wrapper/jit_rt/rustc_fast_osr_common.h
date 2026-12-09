#ifndef RUSTC_FAST_OSR_COMMON_H
#define RUSTC_FAST_OSR_COMMON_H

/*
 * Deterministic OSR loop analysis shared verbatim between:
 *  - Compile-time IR instrumentation (JitOsrPass.cpp)
 *  - Runtime OSR loop compiler (rustc_fast_jit_engine.cpp)
 *
 * Sharing this exact code guarantees identical OsrState struct layout and
 * identical exit block numbering at compile time and runtime.
 */

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Type.h"

#include <algorithm>
#include <tuple>

namespace rustc_fast_jit {

struct OsrLoopLayout {
    llvm::BasicBlock *Header = nullptr;
    uint32_t HeaderBBIdx = 0;
    llvm::SmallPtrSet<llvm::BasicBlock *, 32> LoopBlocks;
    llvm::SmallVector<llvm::BasicBlock *, 16> OrderedLoopBlocks;
    llvm::SmallPtrSet<llvm::BasicBlock *, 16> UnwindBlocks;
    llvm::SmallVector<llvm::BasicBlock *, 8> OrderedUnwindBlocks;
    llvm::SmallVector<llvm::BasicBlock *, 8> ExitBlocks;
    llvm::SmallVector<llvm::PHINode *, 16> HeaderPhis;
    llvm::SmallVector<llvm::Value *, 32> LiveIns; /* HeaderPhis first, then sorted external defs */
};

static inline bool isOsrSupportedType(llvm::Type *Ty) {
    if (!Ty || Ty->isVoidTy() || Ty->isTokenTy() || Ty->isLabelTy() ||
        Ty->isMetadataTy() || Ty->isScalableTy()) {
        return false;
    }
    return Ty->isSized();
}

static inline bool constantHasTlsOrBlockAddr(const llvm::Constant *C,
                                             llvm::SmallPtrSetImpl<const llvm::Constant *> &Vis) {
    if (!C || !Vis.insert(C).second)
        return false;
    if (llvm::isa<llvm::BlockAddress>(C))
        return true;
    if (const auto *GV = llvm::dyn_cast<llvm::GlobalValue>(C)) {
        if (GV->isThreadLocal())
            return true;
        return false;
    }
    for (const llvm::Use &U : C->operands()) {
        if (const auto *Sub = llvm::dyn_cast<llvm::Constant>(U.get())) {
            if (constantHasTlsOrBlockAddr(Sub, Vis))
                return true;
        }
    }
    return false;
}

static inline bool isFunctionJitEligible(const llvm::Function &F) {
    if (F.isDeclaration() || F.isIntrinsic() || F.isVarArg())
        return false;
    if (F.hasFnAttribute(llvm::Attribute::Naked) || F.hasSection())
        return false;
    if (F.hasAvailableExternallyLinkage())
        return false;
    llvm::StringRef Name = F.getName();
    if (Name == "main" || Name.starts_with("__rustc_jit_") ||
        Name.starts_with("__rustc_osr_") || Name.starts_with("__rust_alloc") ||
        Name.starts_with("__rust_dealloc") || Name.starts_with("__rust_realloc") ||
        Name.starts_with("__rust_alloc_zeroed") || Name.starts_with("__rust_no_alloc") ||
        Name.starts_with("_ZN3std2rt10lang_start")) {
        return false;
    }
    for (const llvm::Argument &Arg : F.args()) {
        if (Arg.hasAttribute(llvm::Attribute::InAlloca) ||
            Arg.hasAttribute(llvm::Attribute::Preallocated) ||
            Arg.hasAttribute(llvm::Attribute::SwiftError) ||
            Arg.hasAttribute(llvm::Attribute::SwiftSelf) ||
            Arg.hasAttribute(llvm::Attribute::SwiftAsync)) {
            return false;
        }
    }
    llvm::SmallPtrSet<const llvm::Constant *, 32> Vis;
    for (const llvm::BasicBlock &BB : F) {
        for (const llvm::Instruction &I : BB) {
            if (llvm::isa<llvm::IndirectBrInst>(&I) ||
                llvm::isa<llvm::VAArgInst>(&I) ||
                llvm::isa<llvm::CallBrInst>(&I) ||
                llvm::isa<llvm::CatchSwitchInst>(&I) ||
                llvm::isa<llvm::CatchPadInst>(&I) ||
                llvm::isa<llvm::CleanupPadInst>(&I)) {
                return false;
            }
            if (const auto *CB = llvm::dyn_cast<llvm::CallBase>(&I)) {
                if (CB->isInlineAsm() || CB->isMustTailCall())
                    return false;
                if (const llvm::Function *Callee = CB->getCalledFunction()) {
                    if (Callee->getIntrinsicID() == llvm::Intrinsic::vastart ||
                        Callee->getIntrinsicID() == llvm::Intrinsic::vacopy ||
                        Callee->getIntrinsicID() == llvm::Intrinsic::vaend ||
                        Callee->getIntrinsicID() == llvm::Intrinsic::localaddress ||
                        Callee->getIntrinsicID() == llvm::Intrinsic::localescape ||
                        Callee->getIntrinsicID() == llvm::Intrinsic::localrecover) {
                        return false;
                    }
                }
            }
            for (const llvm::Use &U : I.operands()) {
                if (const auto *C = llvm::dyn_cast<llvm::Constant>(U.get())) {
                    if (constantHasTlsOrBlockAddr(C, Vis))
                        return false;
                }
            }
        }
    }
    return true;
}

static inline bool collectOsrLoopLayout(llvm::Function &F,
                                        llvm::Loop *L,
                                        const llvm::DenseMap<llvm::BasicBlock *, uint32_t> &BBIdx,
                                        OsrLoopLayout &Out,
                                        bool RequireNoExitPhis) {
    Out = OsrLoopLayout{};
    llvm::BasicBlock *H = L->getHeader();
    if (!H)
        return false;
    auto HIt = BBIdx.find(H);
    if (HIt == BBIdx.end())
        return false;

    Out.Header = H;
    Out.HeaderBBIdx = HIt->second;

    for (llvm::BasicBlock *BB : L->blocks()) {
        Out.LoopBlocks.insert(BB);
    }

    // Deterministic order of loop blocks matching F's BB order.
    for (llvm::BasicBlock &BB : F) {
        if (Out.LoopBlocks.count(&BB))
            Out.OrderedLoopBlocks.push_back(&BB);
    }

    // Validate instructions inside the loop & collect cleanup unwind subgraphs.
    uint32_t LoopInsts = 0;
    llvm::SmallVector<llvm::BasicBlock *, 8> UnwindRoots;
    for (llvm::BasicBlock *BB : Out.OrderedLoopBlocks) {
        for (llvm::Instruction &I : *BB) {
            ++LoopInsts;
            if (llvm::isa<llvm::AllocaInst>(&I) ||
                llvm::isa<llvm::LandingPadInst>(&I) ||
                llvm::isa<llvm::ResumeInst>(&I) ||
                llvm::isa<llvm::IndirectBrInst>(&I) ||
                llvm::isa<llvm::CallBrInst>(&I) ||
                llvm::isa<llvm::VAArgInst>(&I)) {
                return false;
            }
            if (auto *II = llvm::dyn_cast<llvm::InvokeInst>(&I)) {
                llvm::BasicBlock *Unw = II->getUnwindDest();
                if (!Out.LoopBlocks.count(Unw)) {
                    UnwindRoots.push_back(Unw);
                }
            }
            if (auto *CB = llvm::dyn_cast<llvm::CallBase>(&I)) {
                if (CB->isInlineAsm() || CB->isMustTailCall())
                    return false;
            }
            // No live-out SSA values allowed after DemoteRegToStack (when RequireNoExitPhis=true).
            if (RequireNoExitPhis) {
                for (llvm::User *U : I.users()) {
                    if (auto *UI = llvm::dyn_cast<llvm::Instruction>(U)) {
                        if (!Out.LoopBlocks.count(UI->getParent()))
                            return false;
                    }
                }
            }
        }
    }
    if (LoopInsts < 3)
        return false;

    // Collect pure cleanup-only unwind blocks reachable from loop invoke unwind edges.
    if (!UnwindRoots.empty()) {
        if (!F.hasPersonalityFn())
            return false;
        llvm::SmallVector<llvm::BasicBlock *, 16> Work;
        for (llvm::BasicBlock *R : UnwindRoots) {
            auto *LP = llvm::dyn_cast<llvm::LandingPadInst>(&*R->getFirstNonPHIIt());
            if (!LP || !LP->isCleanup() || LP->getNumClauses() != 0)
                return false;
            if (Out.UnwindBlocks.insert(R).second)
                Work.push_back(R);
        }
        size_t Wi = 0;
        while (Wi < Work.size()) {
            llvm::BasicBlock *UBB = Work[Wi++];
            if (Out.LoopBlocks.count(UBB))
                return false;
            for (llvm::Instruction &I : *UBB) {
                if (llvm::isa<llvm::AllocaInst>(&I) ||
                    llvm::isa<llvm::IndirectBrInst>(&I) ||
                    llvm::isa<llvm::CallBrInst>(&I) ||
                    llvm::isa<llvm::VAArgInst>(&I) ||
                    llvm::isa<llvm::ReturnInst>(&I)) {
                    return false;
                }
                if (auto *CB = llvm::dyn_cast<llvm::CallBase>(&I)) {
                    if (CB->isInlineAsm() || CB->isMustTailCall())
                        return false;
                }
                if (auto *LP = llvm::dyn_cast<llvm::LandingPadInst>(&I)) {
                    if (!LP->isCleanup() || LP->getNumClauses() != 0)
                        return false;
                }
            }
            llvm::Instruction *Term = UBB->getTerminator();
            for (unsigned s = 0, e = Term->getNumSuccessors(); s < e; ++s) {
                llvm::BasicBlock *Succ = Term->getSuccessor(s);
                if (Out.LoopBlocks.count(Succ))
                    return false;
                if (Out.UnwindBlocks.insert(Succ).second)
                    Work.push_back(Succ);
            }
            if (Out.UnwindBlocks.size() > 64)
                return false;
        }
        for (llvm::BasicBlock &BB : F) {
            if (Out.UnwindBlocks.count(&BB))
                Out.OrderedUnwindBlocks.push_back(&BB);
        }
        // Reject if any cleanup block has a PHI whose incoming block is outside UnwindBlocks
        // (simplifies cloning: cleanup pads in Rust only receive unwind edges from loop/cleanup).
        for (llvm::BasicBlock *UBB : Out.OrderedUnwindBlocks) {
            for (llvm::PHINode &PN : UBB->phis()) {
                for (unsigned k = 0, ke = PN.getNumIncomingValues(); k < ke; ++k) {
                    llvm::BasicBlock *InBB = PN.getIncomingBlock(k);
                    if (!Out.UnwindBlocks.count(InBB) && !Out.LoopBlocks.count(InBB))
                        return false;
                }
            }
        }
    }

    // Collect normal ExitBlocks in F's deterministic BB order (excluding UnwindBlocks).
    llvm::SmallPtrSet<llvm::BasicBlock *, 8> ExitSet;
    for (llvm::BasicBlock *BB : Out.OrderedLoopBlocks) {
        llvm::Instruction *Term = BB->getTerminator();
        if (auto *II = llvm::dyn_cast<llvm::InvokeInst>(Term)) {
            llvm::BasicBlock *Norm = II->getNormalDest();
            if (!Out.LoopBlocks.count(Norm) && !Out.UnwindBlocks.count(Norm))
                ExitSet.insert(Norm);
        } else {
            for (unsigned s = 0, e = Term->getNumSuccessors(); s < e; ++s) {
                llvm::BasicBlock *Succ = Term->getSuccessor(s);
                if (!Out.LoopBlocks.count(Succ) && !Out.UnwindBlocks.count(Succ))
                    ExitSet.insert(Succ);
            }
        }
    }
    for (llvm::BasicBlock &BB : F) {
        if (ExitSet.count(&BB)) {
            if (RequireNoExitPhis && llvm::isa<llvm::PHINode>(BB.front()))
                return false;
            Out.ExitBlocks.push_back(&BB);
        }
    }

    // Header PHIs (in IR order).
    for (llvm::PHINode &PN : H->phis()) {
        if (!isOsrSupportedType(PN.getType()))
            return false;
        Out.HeaderPhis.push_back(&PN);
        Out.LiveIns.push_back(&PN);
    }

    // Build deterministic inst index map for instructions outside the loop + unwind subgraph.
    llvm::DenseMap<const llvm::Instruction *, std::pair<uint32_t, uint32_t>> InstOrd;
    uint32_t bi = 0;
    for (llvm::BasicBlock &BB : F) {
        if (!Out.LoopBlocks.count(&BB) && !Out.UnwindBlocks.count(&BB)) {
            uint32_t ii = 0;
            for (llvm::Instruction &I : BB) {
                InstOrd[&I] = {bi, ii++};
            }
        }
        ++bi;
    }

    // Collect external SSA values used inside the loop or its cloned unwind subgraph.
    llvm::SmallPtrSet<llvm::Value *, 32> ExtSet;
    llvm::SmallVector<llvm::Value *, 32> ExtVals;
    auto considerVal = [&](llvm::Value *V) -> bool {
        if (!V || llvm::isa<llvm::Constant>(V) || llvm::isa<llvm::BasicBlock>(V) ||
            llvm::isa<llvm::MetadataAsValue>(V) || llvm::isa<llvm::InlineAsm>(V)) {
            return true;
        }
        if (auto *Arg = llvm::dyn_cast<llvm::Argument>(V)) {
            if (!isOsrSupportedType(Arg->getType()))
                return false;
            if (ExtSet.insert(Arg).second)
                ExtVals.push_back(Arg);
            return true;
        }
        if (auto *I = llvm::dyn_cast<llvm::Instruction>(V)) {
            if (!Out.LoopBlocks.count(I->getParent()) && !Out.UnwindBlocks.count(I->getParent())) {
                if (!isOsrSupportedType(I->getType()))
                    return false;
                if (ExtSet.insert(I).second)
                    ExtVals.push_back(I);
            }
            return true;
        }
        return false;
    };

    for (llvm::BasicBlock *BB : Out.OrderedLoopBlocks) {
        for (llvm::Instruction &I : *BB) {
            if (auto *PN = llvm::dyn_cast<llvm::PHINode>(&I)) {
                if (BB == H) {
                    // Only consider backedge incoming values (from inside LoopBlocks).
                    for (unsigned k = 0, ke = PN->getNumIncomingValues(); k < ke; ++k) {
                        if (Out.LoopBlocks.count(PN->getIncomingBlock(k))) {
                            if (!considerVal(PN->getIncomingValue(k)))
                                return false;
                        }
                    }
                    continue;
                }
            }
            for (llvm::Use &U : I.operands()) {
                if (!considerVal(U.get()))
                    return false;
            }
        }
    }
    for (llvm::BasicBlock *UBB : Out.OrderedUnwindBlocks) {
        for (llvm::Instruction &I : *UBB) {
            for (llvm::Use &U : I.operands()) {
                if (!considerVal(U.get()))
                    return false;
            }
        }
    }

    // Sort external live-ins deterministically: Arguments by argNo, then Instructions by (bbIdx, instIdx).
    std::sort(ExtVals.begin(), ExtVals.end(), [&](llvm::Value *A, llvm::Value *B) {
        auto key = [&](llvm::Value *V) -> std::tuple<uint32_t, uint32_t, uint32_t> {
            if (auto *Arg = llvm::dyn_cast<llvm::Argument>(V))
                return {0u, Arg->getArgNo(), 0u};
            auto It = InstOrd.find(llvm::cast<llvm::Instruction>(V));
            return {1u, It->second.first, It->second.second};
        };
        return key(A) < key(B);
    });

    for (llvm::Value *V : ExtVals)
        Out.LiveIns.push_back(V);

    if (Out.LiveIns.size() > 128)
        return false;

    return true;
}

static inline llvm::StructType *buildOsrStateStructType(llvm::LLVMContext &Ctx,
                                                        const OsrLoopLayout &Layout) {
    llvm::SmallVector<llvm::Type *, 32> Fields;
    Fields.reserve(Layout.LiveIns.size());
    for (llvm::Value *V : Layout.LiveIns)
        Fields.push_back(V->getType());
    if (Fields.empty())
        Fields.push_back(llvm::Type::getInt8Ty(Ctx));
    return llvm::StructType::get(Ctx, Fields, /*isPacked=*/false);
}

} // namespace rustc_fast_jit

#endif /* RUSTC_FAST_OSR_COMMON_H */
