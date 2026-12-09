#!/usr/bin/env bash
# Build and install the rustc fast-JIT runtime libraries and launcher/shim objects
# into a rustc sysroot (Linux x86-64 or macOS Apple Silicon aarch64).
#
# Usage:
#   ./compiler/rustc_llvm/llvm-wrapper/jit_rt/build.sh [STAGE_DIR] [LLVM_CONFIG]
#
# Defaults:
#   STAGE_DIR   = build/<host-triple>/stage1
#   LLVM_CONFIG = build/<host-triple>/ci-llvm/bin/llvm-config (or llvm/bin/llvm-config)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"

OS="$(uname -s)"
ARCH="$(uname -m)"
case "$OS:$ARCH" in
  Darwin:arm64)  HOST_TRIPLE="aarch64-apple-darwin" ;;
  Linux:x86_64)  HOST_TRIPLE="x86_64-unknown-linux-gnu" ;;
  Linux:aarch64) HOST_TRIPLE="aarch64-unknown-linux-gnu" ;;
  *)
    echo "Unsupported host: $OS $ARCH" >&2
    exit 1
    ;;
esac

STAGE_DIR="${1:-$REPO_ROOT/build/$HOST_TRIPLE/stage1}"
if [ -n "${2:-}" ]; then
  LLVM_CFG="$2"
elif [ -x "$REPO_ROOT/build/$HOST_TRIPLE/ci-llvm/bin/llvm-config" ]; then
  LLVM_CFG="$REPO_ROOT/build/$HOST_TRIPLE/ci-llvm/bin/llvm-config"
else
  LLVM_CFG="$REPO_ROOT/build/$HOST_TRIPLE/llvm/bin/llvm-config"
fi

RLIB="$STAGE_DIR/lib/rustlib/$HOST_TRIPLE/lib"
mkdir -p "$RLIB" "$STAGE_DIR/lib"

LLVM_INC="$("$LLVM_CFG" --includedir)"
LLVM_LIB="$("$LLVM_CFG" --libdir)"

if [ "$OS" = "Darwin" ]; then
  MIN_OS="-mmacosx-version-min=11.0"
  CC="${CC:-clang}"
  CXX="${CXX:-clang++}"

  "$CC" -O2 -fPIC $MIN_OS -c "$SCRIPT_DIR/rustc_fast_jit_shim.c" \
    -o "$RLIB/rustc_fast_jit_shim.o"

  "$CC" -O2 -fPIC $MIN_OS -c "$SCRIPT_DIR/rustc_fast_lazy_jit_launcher.c" \
    -o "$RLIB/rustc_fast_lazy_jit_launcher.o"

  "$CXX" -O2 -std=c++17 -fPIC $MIN_OS -fno-exceptions -fno-rtti \
    -I"$LLVM_INC" -I"$SCRIPT_DIR" \
    -dynamiclib \
    -install_name "@rpath/librustc_fast_jit_engine.dylib" \
    "$SCRIPT_DIR/rustc_fast_jit_engine.cpp" \
    -L"$LLVM_LIB" -lLLVM -lz \
    -Wl,-rpath,"$LLVM_LIB" -Wl,-rpath,@loader_path \
    -o "$RLIB/librustc_fast_jit_engine.dylib"

  "$CXX" -O2 -std=c++17 -fPIC $MIN_OS -fno-exceptions -fno-rtti \
    -I"$LLVM_INC" -I"$SCRIPT_DIR" \
    -dynamiclib \
    -install_name "@rpath/librustc_fast_lazy_jit_rt.dylib" \
    "$SCRIPT_DIR/rustc_fast_lazy_jit_rt.cpp" \
    "$SCRIPT_DIR/rustc_fast_lazy_jit_stub.S" \
    -L"$LLVM_LIB" -lLLVM -lz \
    -Wl,-rpath,"$LLVM_LIB" -Wl,-rpath,@loader_path \
    -o "$RLIB/librustc_fast_lazy_jit_rt.dylib"

  cp "$RLIB/librustc_fast_jit_engine.dylib" "$RLIB/librustc_fast_lazy_jit_rt.dylib" "$STAGE_DIR/lib/"
  echo "Installed macOS JIT runtime into $RLIB and $STAGE_DIR/lib"
else
  CC="${CC:-cc}"
  CXX="${CXX:-c++}"

  "$CC" -O2 -fPIC -c "$SCRIPT_DIR/rustc_fast_jit_shim.c" \
    -o "$RLIB/rustc_fast_jit_shim.o"

  "$CC" -O2 -fPIC -c "$SCRIPT_DIR/rustc_fast_lazy_jit_launcher.c" \
    -o "$RLIB/rustc_fast_lazy_jit_launcher.o"

  LLVM_LIBS="$("$LLVM_CFG" --libs orcjit native passes target bitreader bitwriter ipo instcombine scalaropts vectorize core support)"
  LLVM_SYS="$("$LLVM_CFG" --system-libs)"

  "$CXX" -O2 -std=c++17 -fPIC -fno-exceptions -fno-rtti \
    -I"$LLVM_INC" -I"$SCRIPT_DIR" \
    -shared \
    "$SCRIPT_DIR/rustc_fast_jit_engine.cpp" \
    -L"$LLVM_LIB" $LLVM_LIBS $LLVM_SYS -ldl -lpthread \
    -Wl,-rpath,"$LLVM_LIB" -Wl,-rpath,'$ORIGIN' \
    -o "$RLIB/librustc_fast_jit_engine.so"

  "$CXX" -O2 -std=c++17 -fPIC -fno-exceptions -fno-rtti \
    -I"$LLVM_INC" -I"$SCRIPT_DIR" \
    -shared \
    "$SCRIPT_DIR/rustc_fast_lazy_jit_rt.cpp" \
    "$SCRIPT_DIR/rustc_fast_lazy_jit_stub.S" \
    -L"$LLVM_LIB" $LLVM_LIBS $LLVM_SYS -ldl -lpthread \
    -Wl,-rpath,"$LLVM_LIB" -Wl,-rpath,'$ORIGIN' \
    -o "$RLIB/librustc_fast_lazy_jit_rt.so"

  cp "$RLIB/librustc_fast_jit_engine.so" "$RLIB/librustc_fast_lazy_jit_rt.so" "$STAGE_DIR/lib/"
  echo "Installed Linux JIT runtime into $RLIB and $STAGE_DIR/lib"
fi
