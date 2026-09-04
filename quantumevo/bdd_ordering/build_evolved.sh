#!/usr/bin/env bash
# build_evolved.sh
#
# Fast partial rebuild for LLM-evolved C/C++ BDD ordering heuristics.
# Only recompiles the two evolved files; skips the rest of cirkit.
#
# Expected total wall time (--stage2-only): ~1.5 s
#   cuddFunc.c                  (stage2)            ~0.1 s
#   libcudd.a  archive update                       ~0.02 s
#   libcirkit_core.so  relink   (embeds cuddFunc)   ~0.2 s
#   libcirkit_reversible.so relink                  ~1.2 s
# NOTE: libcirkit_core.so must always be relinked (not only with stage1)
# because cuddFunc is statically embedded in it from libcudd.a.
#
# Usage:
#   ./build_evolved.sh [--stage1-only | --stage2-only]
#
# After a successful build, revkit reads the new code from the shared libs
# on the next invocation (no revkit relink needed).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
CIRKIT_SRC="$PROJECT_ROOT/cirkit/src"
CIRKIT_LIB="$PROJECT_ROOT/cirkit/lib"
BDIR="$PROJECT_ROOT/cirkit/build"

# ── Paths ─────────────────────────────────────────────────────────────────────
CUDD_C_SRC="$CIRKIT_LIB/cudd/cudd/cuddFunc.c"
CUDD_C_OBJ="$BDIR/lib/cudd/cudd/CMakeFiles/cudd.dir/cuddFunc.c.o"
LIBCUDD="$BDIR/lib/cudd/cudd/libcudd.a"

STAGE1_SRC="$CIRKIT_SRC/core/io/cudd_blif_init_ordering.cpp"
STAGE1_OBJ="$BDIR/src/CMakeFiles/cirkit_core.dir/core/io/cudd_blif_init_ordering.cpp.o"

LIBCORE_LINK="$BDIR/src/CMakeFiles/cirkit_core.dir/link.txt"
LIBREV_LINK="$BDIR/addons/cirkit-addon-reversible/src/CMakeFiles/cirkit_reversible.dir/link.txt"

# ── Compiler flags (from cmake) ───────────────────────────────────────────────
CC=/usr/bin/cc
CXX=/usr/bin/c++

C_DEFINES="-DABC_NAMESPACE=abc -DBOOST_RESULT_OF_USE_DECLTYPE -DDATA_PATH=\"$PROJECT_ROOT/cirkit\" -DHAVE_PTHREADS=1 -DUSE_READLINE=1 -D__STDC_FORMAT_MACROS -D__STDC_LIMIT_MACROS -D__extern_always_inline=inline"
C_INCLUDES="-I$CIRKIT_SRC -I$BDIR/lib/cudd -I$CIRKIT_LIB/cudd/epd -I$CIRKIT_LIB/cudd/mtr -I$CIRKIT_LIB/cudd/st -I$CIRKIT_LIB/cudd/util -I$CIRKIT_LIB/cudd/cudd -I$CIRKIT_LIB/cudd/cplusplus -isystem $BDIR/../ext/include"
C_FLAGS="-Wall -Wextra -O2 -g -DNDEBUG -fPIC -pthread"

CXX_DEFINES="-DABC_NAMESPACE=abc -DBOOST_RESULT_OF_USE_DECLTYPE -DDATA_PATH=\"$PROJECT_ROOT/cirkit\" -DFMT_HEADER_ONLY=1 -DUSE_READLINE=1 -D__STDC_FORMAT_MACROS -D__STDC_LIMIT_MACROS -D__extern_always_inline=inline -Dcirkit_core_EXPORTS"
CXX_INCLUDES="-I$CIRKIT_SRC -I$CIRKIT_LIB/cudd/cudd -I$BDIR/lib/cudd -I$CIRKIT_LIB/cudd/epd -I$CIRKIT_LIB/cudd/mtr -I$CIRKIT_LIB/cudd/st -I$CIRKIT_LIB/cudd/util -I$CIRKIT_LIB/cudd/cplusplus -I$PROJECT_ROOT/cirkit/lib/kitty/include -I$PROJECT_ROOT/cirkit/lib/fmt -isystem $PROJECT_ROOT/cirkit/ext/include"
CXX_FLAGS="-std=c++14 -Wno-unknown-pragmas -Wno-unused-result -Wno-char-subscripts -Wsign-compare -Werror=return-type -O3 -fno-omit-frame-pointer -g -DNODEBUG -fPIC -Wall"

# ── Mode flags ────────────────────────────────────────────────────────────────
BUILD_STAGE1=1
BUILD_STAGE2=1
for arg in "$@"; do
  case "$arg" in
    --stage1-only) BUILD_STAGE2=0 ;;
    --stage2-only) BUILD_STAGE1=0 ;;
  esac
done

T0=$(date +%s%3N)

# ── Stage 1: cudd_blif_init_ordering.cpp (background) ────────────────────────
STAGE1_PID=""
if [[ $BUILD_STAGE1 -eq 1 ]]; then
  (
    $CXX $CXX_DEFINES $CXX_INCLUDES $CXX_FLAGS \
      -c "$STAGE1_SRC" -o "$STAGE1_OBJ"
  ) &
  STAGE1_PID=$!
fi

# ── Stage 2: cuddFunc.c (foreground – fast, finishes first) ──────────────────
if [[ $BUILD_STAGE2 -eq 1 ]]; then
  $CC $C_DEFINES $C_INCLUDES $C_FLAGS \
    -c "$CUDD_C_SRC" -o "$CUDD_C_OBJ"
  # Update archive
  ar r "$LIBCUDD" "$CUDD_C_OBJ" 2>/dev/null
fi

# ── Wait for stage1 compile ───────────────────────────────────────────────────
if [[ -n "$STAGE1_PID" ]]; then
  wait "$STAGE1_PID"
fi

# ── Relink libcirkit_core.so ──────────────────────────────────────────────────
# Always relink: cuddFunc is statically embedded in libcirkit_core.so via
# libcudd.a, so it must be relinked whenever libcudd.a is updated (stage2).
# (Previously this was gated on BUILD_STAGE1, which caused the old cuddFunc
# to survive because libcirkit_core.so was never refreshed in --stage2-only.)
(cd "$BDIR/src" && bash "$LIBCORE_LINK")

# ── Relink libcirkit_reversible.so (always – depends on both libs) ────────────
(cd "$BDIR/addons/cirkit-addon-reversible/src" && bash "$LIBREV_LINK")

T1=$(date +%s%3N)
echo "build_evolved: done in $(( T1 - T0 )) ms"
