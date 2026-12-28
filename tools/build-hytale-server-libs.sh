#!/bin/bash
# Build x86_64 copies of the native libraries Hytale's server (HytaleServer.jar)
# ships only for osx-arm64, and install them as the java-compat profile
# ~/.a64run/java-compat/HytaleServer (see README, "java-compat profiles").
#
# usage: tools/build-hytale-server-libs.sh [work-dir] [HytaleServer.jar]
#   work-dir  sources go in <work-dir>/src, builds in <work-dir>/build
#             (default ~/.a64run/build/hytale-server-libs)
#   jar       default: the launcher's install under ~/Library/Application Support/Hytale
# env: PROFILE=<dir> install there instead (default ~/.a64run/java-compat/HytaleServer)
#      JOBS=<n> parallel jobs (default: number of CPUs)
#
# Needs: Xcode command line tools, cmake, Rust (cargo; e.g. rustup in ~/.cargo),
# and lz4's static library (Homebrew lz4) for RocksDB's LZ4 support. Downloads
# (only when missing): quiche 0.30.1 (git tag, with its crates from crates.io,
# pinned by the recorded Cargo.lock), RocksDB 11.2.4 (git commit) and zstd
# 1.5.7 (release tarball); each is checked against the commit/checksum below.
#
# What is built, matching the arm64 libraries in the jar:
#   libzstd.dylib    zstd 1.5.7, CMake, no multithreading, no legacy formats:
#                    the same exported symbols as the arm64 copy.
#   librocksdb.dylib RocksDB 11.2.4 (the arm64 one is an 11.2 build from main)
#                    with the C API, plus rocksdb_pause/continue_background_work
#                    (which the jar's bindings call; patch below); ZSTD and LZ4
#                    linked in statically, zlib and bzip2 from the system.
#                    Snappy is left out (Hytale uses ZSTD).
#   libquiche.dylib  quiche 0.30.1 with features ffi,qlog,sfv plus the FFI calls
#                    Hytale's build adds (quiche_config_load_cert/_load_priv_key
#                    from DER, quiche_config_verify_peer_optional,
#                    quiche_conn_revalidate_pmtu; patch below). BoringSSL comes
#                    from the boring-sys crate.
# The jar's x86_64 JNI libraries (zstd-jni, netty quic/kqueue, jline) are copied
# under their arm64 resource names, as the profile runs with os.arch=aarch64.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
PATCHES="$HERE/hytale-server-libs"
WORK=${1:-$HOME/.a64run/build/hytale-server-libs}
JAR=${2:-"$HOME/Library/Application Support/Hytale/install/release/package/game/latest/Server/HytaleServer.jar"}
PROFILE=${PROFILE:-$HOME/.a64run/java-compat/HytaleServer}
JOBS=${JOBS:-$(sysctl -n hw.ncpu)}
export MACOSX_DEPLOYMENT_TARGET=${MACOSX_DEPLOYMENT_TARGET:-11.0}
export PATH="$HOME/.cargo/bin:$PATH"

QUICHE_TAG=0.30.1
QUICHE_COMMIT=7ccccc7b7f4bd4ec6bc70219fdbe491024f5cb0b
ROCKSDB_COMMIT=937bcacfe97a3a2b68f0e36fe0eed2e0caa51660     # v11.2.4 (branch 11.2.fb)
ZSTD_VERSION=1.5.7
ZSTD_SHA256=eb33e51f49a15e023950cd7825ca74a4a2b43db8354825ac24fc1b7ee09e6fa3
LZ4_PREFIX=${LZ4_PREFIX:-$(brew --prefix lz4 2>/dev/null || echo /usr/local/opt/lz4)}

[ -f "$JAR" ] || { echo "no HytaleServer.jar at $JAR" >&2; exit 1; }
for t in cmake cargo git curl shasum; do command -v $t >/dev/null || { echo "missing tool: $t" >&2; exit 1; }; done
[ -f "$LZ4_PREFIX/lib/liblz4.a" ] || { echo "no static lz4 at $LZ4_PREFIX/lib/liblz4.a (brew install lz4, or set LZ4_PREFIX)" >&2; exit 1; }

SRC="$WORK/src"; BUILD="$WORK/build"; PREFIX="$WORK/prefix"
mkdir -p "$SRC" "$BUILD" "$PREFIX"

# ---- sources
if [ ! -d "$SRC/quiche-$QUICHE_TAG" ]; then
    git clone -q --depth 1 --branch "$QUICHE_TAG" https://github.com/cloudflare/quiche.git "$SRC/quiche-$QUICHE_TAG"
fi
[ "$(git -C "$SRC/quiche-$QUICHE_TAG" rev-parse HEAD)" = "$QUICHE_COMMIT" ] || { echo "quiche: not commit $QUICHE_COMMIT" >&2; exit 1; }
if [ ! -d "$SRC/rocksdb" ]; then
    git init -q "$SRC/rocksdb"
    git -C "$SRC/rocksdb" fetch -q --depth 1 https://github.com/facebook/rocksdb.git "$ROCKSDB_COMMIT"
    git -C "$SRC/rocksdb" checkout -q FETCH_HEAD
fi
[ "$(git -C "$SRC/rocksdb" rev-parse HEAD)" = "$ROCKSDB_COMMIT" ] || { echo "rocksdb: not commit $ROCKSDB_COMMIT" >&2; exit 1; }
if [ ! -d "$SRC/zstd-$ZSTD_VERSION" ]; then
    [ -f "$SRC/zstd-$ZSTD_VERSION.tar.gz" ] || curl -sSfL -o "$SRC/zstd-$ZSTD_VERSION.tar.gz" \
        "https://github.com/facebook/zstd/releases/download/v$ZSTD_VERSION/zstd-$ZSTD_VERSION.tar.gz"
    echo "$ZSTD_SHA256  $SRC/zstd-$ZSTD_VERSION.tar.gz" | shasum -a 256 -c -
    tar -xzf "$SRC/zstd-$ZSTD_VERSION.tar.gz" -C "$SRC"
fi

# patches (idempotent: skipped when already applied)
apply() { if git -C "$1" apply --check "$2" 2>/dev/null; then git -C "$1" apply "$2"; else git -C "$1" apply --check -R "$2" >/dev/null; fi; }
apply "$SRC/quiche-$QUICHE_TAG" "$PATCHES/quiche-0.30.1-hytale-ffi.patch"
apply "$SRC/rocksdb" "$PATCHES/rocksdb-11.2.4-c-background-work.patch"
cp "$PATCHES/quiche-0.30.1-Cargo.lock" "$SRC/quiche-$QUICHE_TAG/Cargo.lock"

# ---- zstd
mkdir -p "$BUILD/zstd"
cmake -S "$SRC/zstd-$ZSTD_VERSION/build/cmake" -B "$BUILD/zstd" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_OSX_ARCHITECTURES=x86_64 -DCMAKE_OSX_DEPLOYMENT_TARGET="$MACOSX_DEPLOYMENT_TARGET" \
    -DZSTD_MULTITHREAD_SUPPORT=OFF -DZSTD_LEGACY_SUPPORT=OFF -DZSTD_BUILD_PROGRAMS=OFF -DZSTD_BUILD_TESTS=OFF \
    -DZSTD_BUILD_STATIC=ON -DZSTD_BUILD_SHARED=ON -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
    -DCMAKE_INSTALL_PREFIX="$PREFIX" >/dev/null
cmake --build "$BUILD/zstd" -j "$JOBS" >/dev/null
cmake --install "$BUILD/zstd" >/dev/null

# ---- RocksDB
mkdir -p "$BUILD/rocksdb"
cmake -S "$SRC/rocksdb" -B "$BUILD/rocksdb" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_OSX_ARCHITECTURES=x86_64 -DCMAKE_OSX_DEPLOYMENT_TARGET="$MACOSX_DEPLOYMENT_TARGET" \
    -DWITH_GFLAGS=OFF -DWITH_TESTS=OFF -DWITH_ALL_TESTS=OFF -DWITH_TOOLS=OFF -DWITH_CORE_TOOLS=OFF \
    -DWITH_TRACE_TOOLS=OFF -DWITH_BENCHMARK_TOOLS=OFF -DWITH_BENCHMARK=OFF -DWITH_EXAMPLES=OFF \
    -DPORTABLE=1 -DUSE_RTTI=1 -DFAIL_ON_WARNINGS=OFF -DWITH_LIBURING=OFF -DROCKSDB_BUILD_SHARED=ON \
    -DWITH_ZSTD=ON -DZSTD_INCLUDE_DIRS="$PREFIX/include" -DZSTD_LIBRARIES="$PREFIX/lib/libzstd.a" \
    -DWITH_LZ4=ON -Dlz4_INCLUDE_DIRS="$LZ4_PREFIX/include" -Dlz4_LIBRARIES="$LZ4_PREFIX/lib/liblz4.a" \
    -DWITH_ZLIB=ON -DWITH_BZ2=ON -DWITH_SNAPPY=OFF >/dev/null
cmake --build "$BUILD/rocksdb" --target rocksdb-shared -j "$JOBS" >/dev/null

# ---- quiche
(cd "$SRC/quiche-$QUICHE_TAG" && CARGO_TARGET_DIR="$BUILD/quiche" \
    cargo build --release --locked -p quiche --features ffi,qlog,sfv --target x86_64-apple-darwin)

# ---- check: every symbol the arm64 copies export (and the jar's bindings call) exists
X=$(mktemp -d); trap 'rm -rf "$X"' EXIT
(cd "$X" && unzip -oq "$JAR" 'native/osx-arm64/*' 'darwin/x86_64/*' 'org/jline/nativ/Mac/x86_64/*' 'META-INF/native/*osx*' 'META-INF/native/*kqueue*')
ZSTD_LIB=$(ls "$PREFIX"/lib/libzstd.1.*.dylib | head -1)
ROCKS_LIB=$(ls "$BUILD"/rocksdb/librocksdb.*.*.*.dylib | head -1)
QUICHE_LIB="$BUILD/quiche/x86_64-apple-darwin/release/libquiche.dylib"
missing() {  # arm64 lib, x86_64 lib, symbol pattern
    comm -23 <(nm -gU "$1" | awk '{print $3}' | grep -E "$3" | sort) <(nm -gU "$2" | awk '{print $3}' | sort)
}
echo "symbols the arm64 copy exports that the x86_64 build does not:"
echo " libzstd:   $(missing "$X/native/osx-arm64/libzstd.dylib" "$ZSTD_LIB" '.' | tr '\n' ' ')"
echo " librocksdb (C API): $(missing "$X/native/osx-arm64/librocksdb.dylib" "$ROCKS_LIB" '^_rocksdb_' | tr '\n' ' ')"
echo " libquiche: $(missing "$X/native/osx-arm64/libquiche.dylib" "$QUICHE_LIB" '.' | tr '\n' ' ')"

# ---- install
mkdir -p "$PROFILE/native/osx-arm64" "$PROFILE/darwin/aarch64" "$PROFILE/org/jline/nativ/Mac/arm64" "$PROFILE/META-INF/native"
install -m 644 "$ZSTD_LIB" "$PROFILE/native/osx-arm64/libzstd.dylib"
install -m 644 "$ROCKS_LIB" "$PROFILE/native/osx-arm64/librocksdb.dylib"
install -m 644 "$QUICHE_LIB" "$PROFILE/native/osx-arm64/libquiche.dylib"
for f in "$PROFILE"/native/osx-arm64/*.dylib; do install_name_tool -id "@loader_path/$(basename "$f")" "$f" 2>/dev/null; done
install -m 644 "$X/darwin/x86_64/libzstd-jni-1.5.7-6.dylib" "$PROFILE/darwin/aarch64/libzstd-jni-1.5.7-6.dylib"
install -m 644 "$X/org/jline/nativ/Mac/x86_64/libjlinenative.jnilib" "$PROFILE/org/jline/nativ/Mac/arm64/libjlinenative.jnilib"
for f in "$X"/META-INF/native/*x86_64.jnilib; do
    b=$(basename "$f"); install -m 644 "$f" "$PROFILE/META-INF/native/${b%x86_64.jnilib}aarch_64.jnilib"
done
find "$PROFILE" \( -name '*.dylib' -o -name '*.jnilib' \) -exec codesign -f -s - {} \; 2>/dev/null
echo "installed in $PROFILE:"
(cd "$PROFILE" && find . -type f | sort | sed 's|^\./|  |')
