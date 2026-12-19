use super::weak;

/// Widen narrow integer arguments to `c_long`/`c_ulong` before passing them to
/// variadic `libc::syscall`.
///
/// `libc::syscall(long number, ...)` reads each argument with `va_arg(ap, long)`.
/// On targets where variadic arguments are laid out in memory at their actual
/// type sizes rather than promoted to register-width slots (e.g. `wasm64`),
/// passing a 32-bit `c_int`/`c_uint` misaligns every subsequent argument.
/// Keeping pointers and already-wide integers unchanged preserves provenance
/// and avoids truncating 64-bit types (such as `off64_t`) on 32-bit targets.
#[doc(hidden)]
pub(crate) trait SyscallArg {
    type Abi;
    fn into_abi(self) -> Self::Abi;
}

impl SyscallArg for i32 {
    type Abi = libc::c_long;
    #[inline]
    fn into_abi(self) -> Self::Abi {
        self as libc::c_long
    }
}

impl SyscallArg for u32 {
    type Abi = libc::c_ulong;
    #[inline]
    fn into_abi(self) -> Self::Abi {
        self as libc::c_ulong
    }
}

impl SyscallArg for i64 {
    type Abi = Self;
    #[inline]
    fn into_abi(self) -> Self {
        self
    }
}

impl SyscallArg for u64 {
    type Abi = Self;
    #[inline]
    fn into_abi(self) -> Self {
        self
    }
}

impl SyscallArg for isize {
    type Abi = Self;
    #[inline]
    fn into_abi(self) -> Self {
        self
    }
}

impl SyscallArg for usize {
    type Abi = Self;
    #[inline]
    fn into_abi(self) -> Self {
        self
    }
}

impl<T> SyscallArg for *const T {
    type Abi = Self;
    #[inline]
    fn into_abi(self) -> Self {
        self
    }
}

impl<T> SyscallArg for *mut T {
    type Abi = Self;
    #[inline]
    fn into_abi(self) -> Self {
        self
    }
}

pub(crate) macro syscall {
    (
        fn $name:ident($($param:ident : $t:ty),* $(,)?) -> $ret:ty;
    ) => (
        unsafe fn $name($($param: $t),*) -> $ret {
            weak!(fn $name($($param: $t),*) -> $ret;);

            // Use a weak symbol from libc when possible, allowing `LD_PRELOAD`
            // interposition, but if it's not found just use a raw syscall.
            if let Some(fun) = $name.get() {
                unsafe { fun($($param),*) }
            } else {
                unsafe {
                    libc::syscall(
                        libc::${concat(SYS_, $name)},
                        $(SyscallArg::into_abi($param)),*
                    ) as $ret
                }
            }
        }
    )
}
