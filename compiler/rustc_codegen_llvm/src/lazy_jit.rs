//! Runtime deferred-monomorphization + TPDE Tier-0 JIT engine.
//!
//! Each Rust function/monomorphization starts as an uncompiled lazy trampoline stub.
//! On first execution, the stub invokes `resolve_stub_cb`, which lowers ONLY that
//! `Instance<'tcx>` from generic MIR -> LLVM IR -> TPDE in-memory ELF object -> ORC LLJIT,
//! patches the stub's atomic GOT slot, and tail-jumps into the native machine code.

use std::cell::Cell;
use std::collections::VecDeque;
use std::ffi::{CString, c_char, c_int, c_void};
use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use rustc_attr_ir::Linkage;
use rustc_attr_ir::lang_items::LangItem;
use rustc_codegen_ssa::back::write::TargetMachineFactoryConfig;
use rustc_codegen_ssa::mono_item::MonoItemExt;
use rustc_data_structures::fx::{FxHashMap, FxHashSet};
use rustc_hir::def_id::DefId;
use rustc_middle::middle::codegen_fn_attrs::CodegenFnAttrFlags;
use rustc_middle::mono::{CodegenUnit, MonoItem, MonoItemData, Visibility};
use rustc_middle::ty::{self, Instance, TyCtxt, Unnormalized};
use rustc_session::config::{self, EntryFnType};
use rustc_span::{DUMMY_SP, Symbol};

use crate::back::llvm_backend::{
    create_context_and_set_fewer_names, with_ephemeral_module_in_context,
};
use crate::back::owned_target_machine::OwnedTargetMachine;
use crate::back::write::target_machine_factory;
use crate::builder::Builder;
use crate::context::CodegenCx;
use crate::llvm::tpde_ffi::TpdeWrapper;
use crate::llvm;

pub(crate) type HostDlsymCb = unsafe extern "C" fn(*const c_char) -> *mut c_void;
type IsLazySymCb = unsafe extern "C" fn(*mut c_void, *const c_char, usize) -> c_int;
type ResolveStubCb = unsafe extern "C" fn(*mut c_void, u32, *const c_char, usize) -> *mut c_void;
type ResolveStaticCb = unsafe extern "C" fn(*mut c_void, *const c_char, usize) -> *mut c_void;

#[repr(C)]
struct RustcLazyJitRt {
    _opaque: [u8; 0],
}

type RtCreateFn = unsafe extern "C" fn(
    ResolveStubCb,
    IsLazySymCb,
    ResolveStaticCb,
    HostDlsymCb,
    *mut c_void,
) -> *mut RustcLazyJitRt;
type RtDestroyFn = unsafe extern "C" fn(*mut RustcLazyJitRt);
type RtAddObjectFn =
    unsafe extern "C" fn(*mut RustcLazyJitRt, *const u8, usize, *const c_char) -> c_int;
type RtLookupFn = unsafe extern "C" fn(*mut RustcLazyJitRt, *const c_char) -> *mut c_void;
type RtIsDefinedFn = unsafe extern "C" fn(*mut RustcLazyJitRt, *const c_char) -> c_int;
type RtGetOrCreateStubFn =
    unsafe extern "C" fn(*mut RustcLazyJitRt, *const c_char, usize, *mut u32) -> *mut c_void;
type RtPatchStubByNameFn =
    unsafe extern "C" fn(*mut RustcLazyJitRt, *const c_char, usize, *mut c_void);
type RtSetEntryMetaFn =
    unsafe extern "C" fn(*mut RustcLazyJitRt, *const c_char, *const c_char, u8);
type RtSetCachePathFn = unsafe extern "C" fn(*mut RustcLazyJitRt, *const c_char);
type RtSaveCacheFn = unsafe extern "C" fn(*mut RustcLazyJitRt, *const c_char) -> c_int;
type RtAttachCallbacksFn = unsafe extern "C" fn(
    *mut RustcLazyJitRt,
    ResolveStubCb,
    IsLazySymCb,
    ResolveStaticCb,
    *mut c_void,
);
type RtPrintStatsFn = unsafe extern "C" fn(*mut RustcLazyJitRt);

struct RtApi {
    _lib: libloading::Library,
    create: RtCreateFn,
    destroy: RtDestroyFn,
    add_object: RtAddObjectFn,
    lookup: RtLookupFn,
    is_defined: RtIsDefinedFn,
    get_or_create_stub: RtGetOrCreateStubFn,
    patch_stub_by_name: RtPatchStubByNameFn,
    set_entry_meta: RtSetEntryMetaFn,
    set_cache_path: RtSetCachePathFn,
    _save_cache: RtSaveCacheFn,
    attach_callbacks: RtAttachCallbacksFn,
    _print_stats: RtPrintStatsFn,
}

impl RtApi {
    fn load(path: &Path) -> Self {
        unsafe {
            let lib = libloading::Library::new(path).unwrap_or_else(|e| {
                panic!("[rustc-jit] failed to load {}: {e}", path.display());
            });
            let create = *lib.get::<RtCreateFn>(b"rustc_lazy_jit_rt_create\0").unwrap();
            let destroy = *lib.get::<RtDestroyFn>(b"rustc_lazy_jit_rt_destroy\0").unwrap();
            let add_object = *lib.get::<RtAddObjectFn>(b"rustc_lazy_jit_rt_add_object\0").unwrap();
            let lookup = *lib.get::<RtLookupFn>(b"rustc_lazy_jit_rt_lookup\0").unwrap();
            let is_defined = *lib.get::<RtIsDefinedFn>(b"rustc_lazy_jit_rt_is_defined\0").unwrap();
            let get_or_create_stub =
                *lib.get::<RtGetOrCreateStubFn>(b"rustc_lazy_jit_rt_get_or_create_stub\0").unwrap();
            let patch_stub_by_name =
                *lib.get::<RtPatchStubByNameFn>(b"rustc_lazy_jit_rt_patch_stub_by_name\0").unwrap();
            let set_entry_meta =
                *lib.get::<RtSetEntryMetaFn>(b"rustc_lazy_jit_rt_set_entry_meta\0").unwrap();
            let set_cache_path =
                *lib.get::<RtSetCachePathFn>(b"rustc_lazy_jit_rt_set_cache_path\0").unwrap();
            let save_cache = *lib.get::<RtSaveCacheFn>(b"rustc_lazy_jit_rt_save_cache\0").unwrap();
            let attach_callbacks =
                *lib.get::<RtAttachCallbacksFn>(b"rustc_lazy_jit_rt_attach_callbacks\0").unwrap();
            let print_stats = *lib.get::<RtPrintStatsFn>(b"rustc_lazy_jit_rt_print_stats\0").unwrap();
            Self {
                _lib: lib,
                create,
                destroy,
                add_object,
                lookup,
                is_defined,
                get_or_create_stub,
                patch_stub_by_name,
                set_entry_meta,
                set_cache_path,
                _save_cache: save_cache,
                attach_callbacks,
                _print_stats: print_stats,
            }
        }
    }
}

// Active session pointer stored per-thread during MIR->LLVM lowering so
// `callee::get_fn` and `consts::get_static_inner` can record discovered instances.
thread_local! {
    static ACTIVE_SESSION: Cell<*mut c_void> = const { Cell::new(ptr::null_mut()) };
}

#[inline]
pub(crate) fn is_lazy_jit_active() -> bool {
    ACTIVE_SESSION.with(|c| !c.get().is_null())
}

pub(crate) fn record_lazy_fn_instance<'tcx>(sym: &str, instance: Instance<'tcx>) {
    ACTIVE_SESSION.with(|c| {
        let p = c.get();
        if p.is_null() {
            return;
        }
        unsafe {
            let sess = &*(p as *const LazyJitSession<'tcx>);
            let mut reg = sess.registry.lock().unwrap();
            if !reg.fns.contains_key(sym) {
                reg.fns.insert(sym.to_owned(), instance);
            }
            if !reg.compiled.contains_key(sym) {
                reg.recent_fns.push((sym.to_owned(), instance));
            }
        }
    });
}

pub(crate) fn record_lazy_static(sym: &str, def_id: DefId) {
    ACTIVE_SESSION.with(|c| {
        let p = c.get();
        if p.is_null() {
            return;
        }
        unsafe {
            let sess = &*(p as *const LazyJitSession<'_>);
            let mut reg = sess.registry.lock().unwrap();
            if !reg.statics.contains_key(sym) {
                reg.statics.insert(sym.to_owned(), def_id);
                reg.recent_statics.push((sym.to_owned(), def_id));
            }
        }
    });
}

struct ActiveSessionGuard {
    prev: *mut c_void,
}

impl ActiveSessionGuard {
    fn enter(ptr: *mut c_void) -> Self {
        let prev = ACTIVE_SESSION.with(|c| {
            let old = c.get();
            c.set(ptr);
            old
        });
        Self { prev }
    }
}

impl Drop for ActiveSessionGuard {
    fn drop(&mut self) {
        ACTIVE_SESSION.with(|c| c.set(self.prev));
    }
}

struct LazyRegistry<'tcx> {
    fns: FxHashMap<String, Instance<'tcx>>,
    statics: FxHashMap<String, DefId>,
    compiled: FxHashMap<String, usize>,
    host_cache: FxHashMap<String, usize>,
    recent_fns: Vec<(String, Instance<'tcx>)>,
    recent_statics: Vec<(String, DefId)>,
    slowest_mir: Vec<(u64, String)>,
}

enum CompileReqKind {
    Fn(String),
    Static(String),
    Shutdown(isize),
}

struct CompileReply {
    mu: Mutex<Option<usize>>,
    cv: Condvar,
}

struct CompileReq {
    kind: CompileReqKind,
    reply: Option<Arc<CompileReply>>,
}

struct CompileQueue {
    mu: Mutex<VecDeque<CompileReq>>,
    cv: Condvar,
}

impl CompileQueue {
    fn new() -> Self {
        Self { mu: Mutex::new(VecDeque::new()), cv: Condvar::new() }
    }

    fn call(&self, kind: CompileReqKind) -> *mut c_void {
        let reply = Arc::new(CompileReply { mu: Mutex::new(None), cv: Condvar::new() });
        {
            let mut q = self.mu.lock().unwrap();
            q.push_back(CompileReq { kind, reply: Some(Arc::clone(&reply)) });
        }
        self.cv.notify_one();
        let mut guard = reply.mu.lock().unwrap();
        while guard.is_none() {
            guard = reply.cv.wait(guard).unwrap();
        }
        guard.unwrap() as *mut c_void
    }

    fn shutdown(&self, exit_code: isize) {
        {
            let mut q = self.mu.lock().unwrap();
            q.push_back(CompileReq { kind: CompileReqKind::Shutdown(exit_code), reply: None });
        }
        self.cv.notify_one();
    }

    fn recv(&self) -> CompileReq {
        let mut q = self.mu.lock().unwrap();
        while q.is_empty() {
            q = self.cv.wait(q).unwrap();
        }
        q.pop_front().unwrap()
    }
}

struct LazyJitSession<'tcx> {
    tcx: TyCtxt<'tcx>,
    api: RtApi,
    rt: *mut RustcLazyJitRt,
    tm: OwnedTargetMachine,
    llcx_raw: ptr::NonNull<llvm::ContextRaw>,
    tpde: &'static TpdeWrapper,
    host_dlsym: HostDlsymCb,
    compile_lock: Mutex<()>,
    queue: CompileQueue,
    registry: Mutex<LazyRegistry<'tcx>>,
    next_mod_id: AtomicU64,
    mir_lower_us: AtomicU64,
    codegen_us: AtomicU64,
    orc_link_us: AtomicU64,
    total_fns_compiled: AtomicU64,
    stats_enabled: bool,
    osr_enabled: bool,
    osr_call_thresh: u32,
    osr_loop_thresh: u32,
}

impl Drop for LazyJitSession<'_> {
    fn drop(&mut self) {
        unsafe {
            llvm::LLVMContextDispose(self.llcx_raw);
        }
    }
}

unsafe impl Sync for LazyJitSession<'_> {}
unsafe impl Send for LazyJitSession<'_> {}

impl<'tcx> LazyJitSession<'tcx> {
    fn lookup_host_sym(&self, sym: &str) -> Option<*mut c_void> {
        {
            let reg = self.registry.lock().unwrap();
            if let Some(&cached) = reg.host_cache.get(sym) {
                return if cached == 0 { None } else { Some(cached as *mut c_void) };
            }
        }
        let cstr = CString::new(sym).ok()?;
        let p = unsafe { (self.host_dlsym)(cstr.as_ptr()) };
        self.registry.lock().unwrap().host_cache.insert(sym.to_owned(), p as usize);
        if p.is_null() { None } else { Some(p) }
    }

    fn is_defined_in_rt(&self, sym: &str) -> bool {
        let Ok(cstr) = CString::new(sym) else {
            return false;
        };
        unsafe { (self.api.is_defined)(self.rt, cstr.as_ptr()) != 0 }
    }

    fn compile_single_mono_item(
        &self,
        sym: &str,
        mono_item: MonoItem<'tcx>,
    ) -> Option<*mut c_void> {
        if let Some(&addr) = self.registry.lock().unwrap().compiled.get(sym) {
            return Some(addr as *mut c_void);
        }

        if self.is_defined_in_rt(sym) {
            let c_sym = CString::new(sym).ok()?;
            let addr = unsafe { (self.api.lookup)(self.rt, c_sym.as_ptr()) };
            if !addr.is_null() {
                self.registry.lock().unwrap().compiled.insert(sym.to_owned(), addr as usize);
                unsafe {
                    (self.api.patch_stub_by_name)(self.rt, sym.as_ptr().cast(), sym.len(), addr);
                }
                return Some(addr);
            }
        }

        // If the host binary already linked this symbol (e.g. libstd / C / compiled static),
        // reuse it directly instead of recompiling — EXCEPT #[thread_local] statics, because
        // dlsym on a host STT_TLS symbol returns the caller thread's live address rather than
        // a TLS template!
        let is_tls_static = matches!(
            mono_item,
            MonoItem::Static(did)
                if self
                    .tcx
                    .codegen_fn_attrs(did)
                    .flags
                    .contains(CodegenFnAttrFlags::THREAD_LOCAL)
        );
        if !is_tls_static && let Some(host_addr) = self.lookup_host_sym(sym) {
            self.registry.lock().unwrap().compiled.insert(sym.to_owned(), host_addr as usize);
            unsafe {
                (self.api.patch_stub_by_name)(self.rt, sym.as_ptr().cast(), sym.len(), host_addr);
            }
            return Some(host_addr);
        }

        let mod_id = self.next_mod_id.fetch_add(1, Ordering::Relaxed);
        let mod_name_str = format!("lazy_jit_m{mod_id}");
        let mod_name_sym = Symbol::intern(&mod_name_str);

        let mut cgu = CodegenUnit::new(mod_name_sym);
        let item_data = MonoItemData {
            linkage: Linkage::External,
            visibility: Visibility::Default,
            inlined: false,
            size_estimate: 1,
        };
        cgu.items_mut().insert(mono_item, item_data);
        let cgu_ref: &'tcx CodegenUnit<'tcx> = self.tcx.arena.alloc(cgu);

        let _active = ActiveSessionGuard::enter(self as *const Self as *mut c_void);
        let mut buf_ptr: *mut u8 = ptr::null_mut();
        let mut buf_len: usize = 0;
        let tpde_opts = self.tpde.options().clone();
        let mut emitted_fns: Vec<String> = Vec::new();
        let mut emitted_statics: Vec<(String, DefId)> = Vec::new();
        let t_mir0 = std::time::Instant::now();
        let mut t_cg_us: u64 = 0;
        let res = {
            let _compile_guard = self.compile_lock.lock().unwrap();
            with_ephemeral_module_in_context(
                self.tcx,
                self.llcx_raw,
                &self.tm,
                &mod_name_str,
                |module_refs| {
                    let mut cx = CodegenCx::new(self.tcx, cgu_ref, module_refs, false);
                    let mut static_cursor = {
                        let mut reg = self.registry.lock().unwrap();
                        reg.recent_fns.clear();
                        reg.recent_statics.len()
                    };
                    mono_item.predefine::<Builder<'_, '_, '_>>(
                        &mut cx,
                        &mod_name_str,
                        item_data.linkage,
                        item_data.visibility,
                    );
                    mono_item.define::<Builder<'_, '_, '_>>(&mut cx, &mod_name_str, item_data);

                    // Micro-batch uncompiled non-cold callees into the same mini-module:
                    // - depth 1: up to 96 direct callees so large dispatchers keep their helpers.
                    // - depth 2: up to 32 general callees to cut ORC ELF object count ~10x.
                    // - depth <= 4: closures & PartialEq/equivalent helpers up to 128 total so
                    //   RandomState hash-collision paths (hashbrown/clru) are already compiled
                    //   into `<exe>.jit.so` on cold run instead of triggering warm lazy misses.
                    const BATCH_LIMIT: usize = 32;
                    const DEPTH1_LIMIT: usize = 96;
                    const CLOSURE_HARD_LIMIT: usize = 128;
                    let is_closure_or_eq = |inst: Instance<'tcx>, sym_name: &str| -> bool {
                        matches!(
                            inst.def,
                            ty::InstanceKind::Shim(ty::ShimKind::ClosureOnce { .. })
                        ) || self.tcx.is_closure_like(inst.def_id())
                            || sym_name.contains("closure")
                            || sym_name.contains("9PartialEq")
                            || sym_name.contains("10equivalent")
                            || sym_name.contains("6Borrow")
                            || sym_name.contains("4Hash")
                    };
                    let mut bfs: VecDeque<(String, Instance<'tcx>, u8)> = VecDeque::new();
                    {
                        let mut reg = self.registry.lock().unwrap();
                        for (c_sym, c_inst) in std::mem::take(&mut reg.recent_fns) {
                            bfs.push_back((c_sym, c_inst, 1));
                        }
                    }
                    let mut seen_fns: FxHashSet<Instance<'tcx>> = FxHashSet::default();
                    if let MonoItem::Fn(inst) = mono_item {
                        seen_fns.insert(inst);
                    }
                    while let Some((c_sym, c_inst, depth)) = bfs.pop_front() {
                        if emitted_fns.len() >= CLOSURE_HARD_LIMIT {
                            break;
                        }
                        let closure_eq = is_closure_or_eq(c_inst, &c_sym);
                        let limit = if closure_eq {
                            CLOSURE_HARD_LIMIT
                        } else if depth == 1 {
                            DEPTH1_LIMIT
                        } else {
                            BATCH_LIMIT
                        };
                        if emitted_fns.len() >= limit {
                            continue;
                        }
                        if !seen_fns.insert(c_inst) {
                            continue;
                        }
                        if self.registry.lock().unwrap().compiled.contains_key(&c_sym)
                            || self.is_defined_in_rt(&c_sym)
                        {
                            continue;
                        }
                        if self.lookup_host_sym(&c_sym).is_some() {
                            continue;
                        }
                        if self
                            .tcx
                            .codegen_instance_attrs(c_inst.def)
                            .flags
                            .contains(CodegenFnAttrFlags::COLD)
                        {
                            continue;
                        }
                        let c_item = MonoItem::Fn(c_inst);
                        if !cx.instances.borrow().contains_key(&c_inst) {
                            c_item.predefine::<Builder<'_, '_, '_>>(
                                &mut cx,
                                &mod_name_str,
                                Linkage::External,
                                Visibility::Default,
                            );
                        }
                        self.registry.lock().unwrap().recent_fns.clear();
                        c_item.define::<Builder<'_, '_, '_>>(&mut cx, &mod_name_str, item_data);
                        emitted_fns.push(c_sym);
                        if emitted_fns.len() < CLOSURE_HARD_LIMIT
                            && (depth <= 2 || (depth == 3 && closure_eq))
                        {
                            let next_hop = {
                                let mut reg = self.registry.lock().unwrap();
                                std::mem::take(&mut reg.recent_fns)
                            };
                            let closures_only = depth >= 2;
                            for (n_sym, n_inst) in next_hop {
                                if seen_fns.contains(&n_inst) {
                                    continue;
                                }
                                if closures_only && !is_closure_or_eq(n_inst, &n_sym) {
                                    continue;
                                }
                                bfs.push_back((n_sym, n_inst, depth + 1));
                            }
                        }
                    }

                    // Emit ONLY newly-discovered uncompiled statics (O(1) via static_cursor,
                    // NOT scanning all prior statics!) into this same mini-module.
                    let mut seen_statics: FxHashSet<DefId> = FxHashSet::default();
                    if let MonoItem::Static(did) = mono_item {
                        seen_statics.insert(did);
                    }
                    loop {
                        let newly_seen: Vec<(String, DefId)> = {
                            let reg = self.registry.lock().unwrap();
                            let slice = &reg.recent_statics[static_cursor..];
                            static_cursor = reg.recent_statics.len();
                            slice.to_vec()
                        };
                        if newly_seen.is_empty() {
                            break;
                        }
                        for (s_name, did) in newly_seen {
                            if !seen_statics.insert(did) {
                                continue;
                            }
                            if self.registry.lock().unwrap().compiled.contains_key(&s_name)
                                || self.is_defined_in_rt(&s_name)
                            {
                                continue;
                            }
                            let is_tls = self
                                .tcx
                                .codegen_fn_attrs(did)
                                .flags
                                .contains(CodegenFnAttrFlags::THREAD_LOCAL);
                            if !is_tls && self.lookup_host_sym(&s_name).is_some() {
                                continue;
                            }
                            let s_item = MonoItem::Static(did);
                            let s_inst = Instance::mono(self.tcx, did);
                            if !cx.instances.borrow().contains_key(&s_inst) {
                                s_item.predefine::<Builder<'_, '_, '_>>(
                                    &mut cx,
                                    &mod_name_str,
                                    Linkage::External,
                                    Visibility::Default,
                                );
                            }
                            s_item.define::<Builder<'_, '_, '_>>(&mut cx, &mod_name_str, item_data);
                            emitted_statics.push((s_name, did));
                        }
                    }

                    // Run replace-all-uses-with for statics whose initializer type differed
                    // from their declaration type (fixes undefined `__unnamed_N` globals!).
                    for &(old_g, new_g) in cx.statics_to_rauw().borrow().iter() {
                        unsafe {
                            llvm::LLVMReplaceAllUsesWith(old_g, new_g);
                            llvm::LLVMDeleteGlobal(old_g);
                        }
                    }

                    if cx.tcx.sess.opts.debuginfo != config::DebugInfo::None {
                        cx.debuginfo_finalize();
                    }

                    if self.osr_enabled {
                        unsafe {
                            llvm::LLVMRustPrepareLazyJitOsr(
                                module_refs.llmod,
                                self.osr_call_thresh,
                                self.osr_loop_thresh,
                            );
                        }
                    }

                    let t_cg0 = std::time::Instant::now();
                    let r = unsafe {
                        llvm::LLVMRustCompileModuleToBuffer(
                            self.tm.raw(),
                            module_refs.llmod,
                            false,
                            false,
                            tpde_opts,
                            &mut buf_ptr,
                            &mut buf_len,
                        )
                    };
                    t_cg_us = t_cg0.elapsed().as_micros() as u64;
                    r
                },
            )
        };
        let total_lower_cg_us = t_mir0.elapsed().as_micros() as u64;
        let mir_us = total_lower_cg_us.saturating_sub(t_cg_us);
        self.mir_lower_us.fetch_add(mir_us, Ordering::Relaxed);
        if self.stats_enabled && mir_us > 10_000 {
            self.registry.lock().unwrap().slowest_mir.push((mir_us, sym.to_owned()));
        }
        self.codegen_us.fetch_add(t_cg_us, Ordering::Relaxed);
        self.total_fns_compiled.fetch_add(1 + emitted_fns.len() as u64, Ordering::Relaxed);
        let t_orc0 = std::time::Instant::now();
        if res != llvm::LLVMRustResult::Success || buf_ptr.is_null() || buf_len == 0 {
            eprintln!("[rustc-jit] failed to compile {sym} to object buffer");
            if !buf_ptr.is_null() {
                unsafe { llvm::LLVMRustFreeBuffer(buf_ptr) };
            }
            return None;
        }

        let c_mod_name = CString::new(mod_name_str).unwrap();
        let add_rc = unsafe { (self.api.add_object)(self.rt, buf_ptr, buf_len, c_mod_name.as_ptr()) };
        unsafe { llvm::LLVMRustFreeBuffer(buf_ptr) };
        if add_rc != 0 {
            return None;
        }

        let c_sym = CString::new(sym).unwrap();
        let addr = unsafe { (self.api.lookup)(self.rt, c_sym.as_ptr()) };
        if addr.is_null() {
            return None;
        }

        {
            let mut reg = self.registry.lock().unwrap();
            reg.compiled.insert(sym.to_owned(), addr as usize);
        }
        unsafe {
            (self.api.patch_stub_by_name)(self.rt, sym.as_ptr().cast(), sym.len(), addr);
        }
        for f_name in emitted_fns {
            if let Ok(c_f) = CString::new(f_name.as_str()) {
                let f_addr = unsafe { (self.api.lookup)(self.rt, c_f.as_ptr()) };
                if !f_addr.is_null() {
                    self.registry.lock().unwrap().compiled.insert(f_name.clone(), f_addr as usize);
                    unsafe {
                        (self.api.patch_stub_by_name)(
                            self.rt,
                            f_name.as_ptr().cast(),
                            f_name.len(),
                            f_addr,
                        );
                    }
                }
            }
        }
        for (s_name, _) in emitted_statics {
            if let Ok(c_s) = CString::new(s_name.as_str()) {
                let s_addr = unsafe { (self.api.lookup)(self.rt, c_s.as_ptr()) };
                if !s_addr.is_null() {
                    self.registry.lock().unwrap().compiled.insert(s_name, s_addr as usize);
                }
            }
        }
        self.orc_link_us.fetch_add(t_orc0.elapsed().as_micros() as u64, Ordering::Relaxed);
        Some(addr)
    }

    fn resolve_fn_by_name(&self, sym: &str) -> *mut c_void {
        let inst = {
            let reg = self.registry.lock().unwrap();
            if let Some(&addr) = reg.compiled.get(sym) {
                return addr as *mut c_void;
            }
            reg.fns.get(sym).copied()
        };
        let Some(instance) = inst else {
            if let Some(p) = self.lookup_host_sym(sym) {
                return p;
            }
            eprintln!("[rustc-jit] FATAL: no Instance registered for symbol {sym}");
            return ptr::null_mut();
        };
        self.compile_single_mono_item(sym, MonoItem::Fn(instance)).unwrap_or(ptr::null_mut())
    }

    fn resolve_static_by_name(&self, sym: &str) -> *mut c_void {
        let def_id = {
            let reg = self.registry.lock().unwrap();
            if let Some(&addr) = reg.compiled.get(sym) {
                return addr as *mut c_void;
            }
            reg.statics.get(sym).copied()
        };
        let Some(def_id) = def_id else {
            return self.lookup_host_sym(sym).unwrap_or(ptr::null_mut());
        };
        self.compile_single_mono_item(sym, MonoItem::Static(def_id)).unwrap_or(ptr::null_mut())
    }
}

unsafe extern "C" fn is_lazy_sym_trampoline(
    ctx: *mut c_void,
    name: *const c_char,
    len: usize,
) -> c_int {
    if ctx.is_null() || name.is_null() {
        return 0;
    }
    let slice = unsafe { std::slice::from_raw_parts(name as *const u8, len) };
    let Ok(sym) = std::str::from_utf8(slice) else {
        return 0;
    };
    let sess = unsafe { &*(ctx as *const LazyJitSession<'_>) };
    let reg = sess.registry.lock().unwrap();
    if reg.fns.contains_key(sym) {
        1
    } else if reg.statics.contains_key(sym) {
        2
    } else {
        0
    }
}

thread_local! {
    static IN_COMPILER_THREAD: Cell<bool> = const { Cell::new(false) };
}

unsafe extern "C" fn resolve_stub_trampoline(
    ctx: *mut c_void,
    _stub_id: u32,
    name: *const c_char,
    len: usize,
) -> *mut c_void {
    if ctx.is_null() {
        return ptr::null_mut();
    }
    let sess = unsafe { &*(ctx as *const LazyJitSession<'_>) };
    if name.is_null() {
        /* Shutdown sentinel from attached warm-cache runtime */
        sess.queue.shutdown(0);
        return ptr::null_mut();
    }
    let slice = unsafe { std::slice::from_raw_parts(name as *const u8, len) };
    let Ok(sym) = std::str::from_utf8(slice) else {
        return ptr::null_mut();
    };
    // Fast path: already compiled?
    if let Some(&addr) = sess.registry.lock().unwrap().compiled.get(sym) {
        return addr as *mut c_void;
    }
    if IN_COMPILER_THREAD.with(|c| c.get()) {
        return sess.resolve_fn_by_name(sym);
    }
    sess.queue.call(CompileReqKind::Fn(sym.to_owned()))
}

unsafe extern "C" fn resolve_static_trampoline(
    ctx: *mut c_void,
    name: *const c_char,
    len: usize,
) -> *mut c_void {
    if ctx.is_null() || name.is_null() {
        return ptr::null_mut();
    }
    let slice = unsafe { std::slice::from_raw_parts(name as *const u8, len) };
    let Ok(sym) = std::str::from_utf8(slice) else {
        return ptr::null_mut();
    };
    let sess = unsafe { &*(ctx as *const LazyJitSession<'_>) };
    if let Some(&addr) = sess.registry.lock().unwrap().compiled.get(sym) {
        return addr as *mut c_void;
    }
    if IN_COMPILER_THREAD.with(|c| c.get()) {
        return sess.resolve_static_by_name(sym);
    }
    sess.queue.call(CompileReqKind::Static(sym.to_owned()))
}

/// Entry point invoked inside `rustc_driver_impl::rustc_fast_lazy_jit_run_main` once `TyCtxt` is ready.
pub(crate) fn run_lazy_jit_main<'tcx>(
    tcx: TyCtxt<'tcx>,
    rt_so_path: &Path,
    argc: c_int,
    argv: *const *const c_char,
    host_dlsym: HostDlsymCb,
) -> c_int {
    rustc_session::config::LAZY_JIT_RUNTIME_ACTIVE.store(true, Ordering::Relaxed);
    let Some((main_def_id, entry_type)) = tcx.entry_fn(()) else {
        eprintln!("[rustc-jit] crate has no entry_fn");
        return 101;
    };

    let api = RtApi::load(rt_so_path);
    let tpde = TpdeWrapper::get_or_init_soft(&tcx.sess.opts.sysroot);
    let tm_factory = target_machine_factory(tcx.sess, config::OptLevel::No);
    let tm = tm_factory(
        tcx.dcx(),
        TargetMachineFactoryConfig { split_dwarf_file: None, output_obj_file: None },
    );

    let llcx_raw = create_context_and_set_fewer_names(tcx.sess.fewer_names());
    let stats_enabled = std::env::var("RUSTC_FAST_LAZY_JIT_STATS").as_deref() == Ok("1");
    let osr_enabled = std::env::var("RUSTC_FAST_JIT_RUNTIME_DISABLE").as_deref() != Ok("1");
    let osr_call_thresh = std::env::var("RUSTC_FAST_JIT_CALL_THRESH")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(1500);
    let osr_loop_thresh = std::env::var("RUSTC_FAST_JIT_OSR_THRESH")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(3000);

    let mut session = Box::new(LazyJitSession {
        tcx,
        api,
        rt: ptr::null_mut(),
        tm,
        llcx_raw,
        tpde,
        host_dlsym,
        compile_lock: Mutex::new(()),
        queue: CompileQueue::new(),
        registry: Mutex::new(LazyRegistry {
            fns: FxHashMap::default(),
            statics: FxHashMap::default(),
            compiled: FxHashMap::default(),
            host_cache: FxHashMap::default(),
            recent_fns: Vec::new(),
            recent_statics: Vec::new(),
            slowest_mir: Vec::new(),
        }),
        next_mod_id: AtomicU64::new(1),
        mir_lower_us: AtomicU64::new(0),
        codegen_us: AtomicU64::new(0),
        orc_link_us: AtomicU64::new(0),
        total_fns_compiled: AtomicU64::new(0),
        stats_enabled,
        osr_enabled,
        osr_call_thresh,
        osr_loop_thresh,
    });

    let ctx_ptr = &*session as *const LazyJitSession<'tcx> as *mut c_void;
    let rt = unsafe {
        (session.api.create)(
            resolve_stub_trampoline,
            is_lazy_sym_trampoline,
            resolve_static_trampoline,
            host_dlsym,
            ctx_ptr,
        )
    };
    if rt.is_null() {
        eprintln!("[rustc-jit] rustc_lazy_jit_rt_create failed");
        return 101;
    }
    session.rt = rt;

    // Resolve `main` and `std::rt::lang_start::<MainRet>`.
    let main_instance = Instance::mono(tcx, main_def_id);
    let main_sym = tcx.symbol_name(main_instance).name.to_owned();
    session.registry.lock().unwrap().fns.insert(main_sym.clone(), main_instance);

    let mut main_stub_id: u32 = 0;
    let main_stub_ptr = unsafe {
        (session.api.get_or_create_stub)(
            session.rt,
            main_sym.as_ptr().cast(),
            main_sym.len(),
            &mut main_stub_id,
        )
    };

    let EntryFnType::Main { sigpipe } = entry_type;
    let main_ret_ty = tcx.fn_sig(main_def_id).no_bound_vars().unwrap().output();
    let main_ret_ty = tcx.normalize_erasing_regions(
        ty::TypingEnv::fully_monomorphized(),
        Unnormalized::new_wip(main_ret_ty.no_bound_vars().unwrap()),
    );
    let start_def_id = tcx.require_lang_item(LangItem::Start, DUMMY_SP);
    let start_instance = Instance::expect_resolve(
        tcx,
        ty::TypingEnv::fully_monomorphized(),
        start_def_id,
        tcx.mk_args(&[main_ret_ty.into()]),
        DUMMY_SP,
    );
    let start_sym = tcx.symbol_name(start_instance).name.to_owned();
    session.registry.lock().unwrap().fns.insert(start_sym.clone(), start_instance);

    if let (Ok(c_start), Ok(c_main)) = (CString::new(start_sym.as_str()), CString::new(main_sym.as_str())) {
        unsafe {
            (session.api.set_entry_meta)(session.rt, c_start.as_ptr(), c_main.as_ptr(), sigpipe);
        }
    }
    if std::env::var("RUSTC_FAST_LAZY_JIT_NO_CACHE").as_deref() != Ok("1") {
        let cache_path = std::env::var("RUSTC_FAST_LAZY_JIT_CACHE").ok().filter(|s| !s.is_empty()).or_else(
            || {
                std::fs::read_link("/proc/self/exe")
                    .ok()
                    .map(|p| format!("{}.jit.cache", p.display()))
            },
        );
        if let Some(cp) = cache_path
            && let Ok(c_cp) = CString::new(cp.as_str())
        {
            unsafe {
                (session.api.set_cache_path)(session.rt, c_cp.as_ptr());
            }
        }
    }

    let start_ptr = session.compile_single_mono_item(&start_sym, MonoItem::Fn(start_instance));
    let Some(start_ptr) = start_ptr else {
        eprintln!("[rustc-jit] failed to compile lang_start: {start_sym}");
        unsafe { (session.api.destroy)(session.rt) };
        return 101;
    };

    // Run user program on a dedicated thread while THIS thread (which owns rustc's
    // SESSION_GLOBALS, ImplicitCtxt, TyCtxt, LLVMContext, and TargetMachine) serves
    // lazy compilation requests from ANY user thread!
    let start_addr = start_ptr as usize;
    let main_stub_addr = main_stub_ptr as usize;
    let argv_addr = argv as usize;
    let sess_addr = &*session as *const LazyJitSession<'tcx> as usize;

    let user_thread = std::thread::Builder::new()
        .name("main".to_owned())
        .stack_size(16 * 1024 * 1024)
        .spawn(move || -> isize {
            type LangStartFn =
                unsafe extern "C" fn(*const c_void, isize, *const *const u8, u8) -> isize;
            let start_fn: LangStartFn = unsafe { std::mem::transmute(start_addr) };
            unsafe {
                start_fn(
                    main_stub_addr as *const c_void,
                    argc as isize,
                    argv_addr as *const *const u8,
                    sigpipe,
                )
            }
        })
        .expect("[rustc-jit] failed to spawn user main thread");

    // Join user_thread from a waiter thread so the compiler actor thread keeps serving
    // lazy stubs triggered by user_thread's __cxa_thread_atexit thread_local! destructors!
    let waiter_thread = std::thread::spawn(move || {
        let rc = user_thread.join().unwrap_or(101);
        let sess = unsafe { &*(sess_addr as *const LazyJitSession<'_>) };
        sess.queue.shutdown(rc);
    });

    IN_COMPILER_THREAD.with(|c| c.set(true));
    let exit_code = loop {
        let req = session.queue.recv();
        match req.kind {
            CompileReqKind::Fn(sym) => {
                let addr = session.resolve_fn_by_name(&sym);
                if let Some(reply) = req.reply {
                    let mut g = reply.mu.lock().unwrap();
                    *g = Some(addr as usize);
                    reply.cv.notify_one();
                }
            }
            CompileReqKind::Static(sym) => {
                let addr = session.resolve_static_by_name(&sym);
                if let Some(reply) = req.reply {
                    let mut g = reply.mu.lock().unwrap();
                    *g = Some(addr as usize);
                    reply.cv.notify_one();
                }
            }
            CompileReqKind::Shutdown(rc) => break rc,
        }
    };
    let _ = waiter_thread.join();

    if session.stats_enabled {
        eprintln!(
            "[rustc-jit] phases: tpde={} fns_compiled={} mir_lower={:.2}ms codegen={:.2}ms orc_link={:.2}ms",
            session.tpde.is_enabled(),
            session.total_fns_compiled.load(Ordering::Relaxed),
            session.mir_lower_us.load(Ordering::Relaxed) as f64 / 1000.0,
            session.codegen_us.load(Ordering::Relaxed) as f64 / 1000.0,
            session.orc_link_us.load(Ordering::Relaxed) as f64 / 1000.0,
        );
        let mut slow = session.registry.lock().unwrap().slowest_mir.clone();
        slow.sort_by(|a, b| b.0.cmp(&a.0));
        for (us, name) in slow.into_iter().take(8) {
            eprintln!("[rustc-jit] slow_mir: {:7.2}ms  {name}", us as f64 / 1000.0);
        }
    }

    unsafe { (session.api.destroy)(session.rt) };
    exit_code as c_int
}

/// Attaches a compiler actor to an already-running warm-cache `RustcLazyJitRt` when a new
/// uncached code path hits a W^X lazy stub.
pub(crate) fn attach_lazy_jit_compiler<'tcx>(
    tcx: TyCtxt<'tcx>,
    rt_so_path: &Path,
    rt_ptr: *mut c_void,
    host_dlsym: HostDlsymCb,
) -> c_int {
    rustc_session::config::LAZY_JIT_RUNTIME_ACTIVE.store(true, Ordering::Relaxed);
    let api = RtApi::load(rt_so_path);
    let tpde = TpdeWrapper::get_or_init_soft(&tcx.sess.opts.sysroot);
    let tm_factory = target_machine_factory(tcx.sess, config::OptLevel::No);
    let tm = tm_factory(
        tcx.dcx(),
        TargetMachineFactoryConfig { split_dwarf_file: None, output_obj_file: None },
    );
    let llcx_raw = create_context_and_set_fewer_names(tcx.sess.fewer_names());
    let stats_enabled = std::env::var("RUSTC_FAST_LAZY_JIT_STATS").as_deref() == Ok("1");
    let osr_enabled = std::env::var("RUSTC_FAST_JIT_RUNTIME_DISABLE").as_deref() != Ok("1");
    let osr_call_thresh = std::env::var("RUSTC_FAST_JIT_CALL_THRESH")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(1500);
    let osr_loop_thresh = std::env::var("RUSTC_FAST_JIT_OSR_THRESH")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(3000);

    let session = Box::new(LazyJitSession {
        tcx,
        api,
        rt: rt_ptr as *mut RustcLazyJitRt,
        tm,
        llcx_raw,
        tpde,
        host_dlsym,
        compile_lock: Mutex::new(()),
        queue: CompileQueue::new(),
        registry: Mutex::new(LazyRegistry {
            fns: FxHashMap::default(),
            statics: FxHashMap::default(),
            compiled: FxHashMap::default(),
            host_cache: FxHashMap::default(),
            recent_fns: Vec::new(),
            recent_statics: Vec::new(),
            slowest_mir: Vec::new(),
        }),
        next_mod_id: AtomicU64::new(100_000),
        mir_lower_us: AtomicU64::new(0),
        codegen_us: AtomicU64::new(0),
        orc_link_us: AtomicU64::new(0),
        total_fns_compiled: AtomicU64::new(0),
        stats_enabled,
        osr_enabled,
        osr_call_thresh,
        osr_loop_thresh,
    });

    // Populate complete symbol -> MonoItem map so ANY uncached stub in the program resolves!
    unsafe { std::env::set_var("RUSTC_FAST_LAZY_JIT_COLLECT_ALL", "1") };
    let cgus = tcx.collect_and_partition_mono_items(()).codegen_units;
    unsafe { std::env::remove_var("RUSTC_FAST_LAZY_JIT_COLLECT_ALL") };
    {
        let mut reg = session.registry.lock().unwrap();
        for cgu in cgus {
            for (item, _) in cgu.items() {
                match *item {
                    MonoItem::Fn(inst) => {
                        let name = tcx.symbol_name(inst).name.to_owned();
                        reg.fns.entry(name).or_insert(inst);
                    }
                    MonoItem::Static(did) => {
                        let inst = Instance::mono(tcx, did);
                        let name = tcx.symbol_name(inst).name.to_owned();
                        reg.statics.entry(name).or_insert(did);
                    }
                    MonoItem::GlobalAsm(_) => {}
                }
            }
        }
    }

    let ctx_ptr = &*session as *const LazyJitSession<'tcx> as *mut c_void;
    unsafe {
        (session.api.attach_callbacks)(
            session.rt,
            resolve_stub_trampoline,
            is_lazy_sym_trampoline,
            resolve_static_trampoline,
            ctx_ptr,
        );
    }

    IN_COMPILER_THREAD.with(|c| c.set(true));
    loop {
        let req = session.queue.recv();
        match req.kind {
            CompileReqKind::Fn(sym) => {
                let addr = session.resolve_fn_by_name(&sym);
                if let Some(reply) = req.reply {
                    let mut g = reply.mu.lock().unwrap();
                    *g = Some(addr as usize);
                    reply.cv.notify_one();
                }
            }
            CompileReqKind::Static(sym) => {
                let addr = session.resolve_static_by_name(&sym);
                if let Some(reply) = req.reply {
                    let mut g = reply.mu.lock().unwrap();
                    *g = Some(addr as usize);
                    reply.cv.notify_one();
                }
            }
            CompileReqKind::Shutdown(_) => break,
        }
    }
    0
}
