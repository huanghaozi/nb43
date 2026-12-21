#!/bin/sh
# Build host Linux x86_64. Do not compile on the inference server.
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
base=${BUILD_DIR:-"$here/build-arm64"}
rev=4a31d3ebe52d0c407e039e34224ac7d5c9cead70
mkdir -p "$base"
base=$(cd "$base" && pwd)
case "$base" in *" "*) echo 'Use a build path without spaces' >&2; exit 1;; esac
if [ ! -x "$base/ziglang/zig" ]; then
    python3 -m pip download --no-deps --only-binary=:all: --dest "$base" ziglang==0.14.1
    set -- "$base"/ziglang-0.14.1-*.whl
    echo "6eb9d4d759b292c83810dbee2e9e8e3fbfbf01d864e6e9811bae711fd74e1c2f  $1" | sha256sum -c -
    python3 -m zipfile -e "$1" "$base"
    chmod +x "$base/ziglang/zig"
fi
z=$base/ziglang/zig
test "$("$z" version)" = 0.14.1
"$z" version
for pair in cc:cc cxx:c++ ar:ar ranlib:ranlib; do
    name=$(echo "$pair"|cut -d: -f1)
    sub=$(echo "$pair"|cut -d: -f2)
    flags=""
    case "$name" in cc|cxx) flags="-target aarch64-linux-musl -mcpu=generic+v8_6a+i8mm+fullfp16+dotprod -fno-sanitize=all -g0";; esac
    echo "#!/bin/sh" > "$base/$name"
    echo "exec $z $sub $flags \"\$@\"" >> "$base/$name"
    chmod +x "$base/$name"
done
cat > "$base/cross.cmake" <<EOF
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)
set(CMAKE_C_COMPILER "$base/cc")
set(CMAKE_CXX_COMPILER "$base/cxx")
set(CMAKE_AR "$base/ar")
set(CMAKE_RANLIB "$base/ranlib")
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
EOF
if [ ! -f "$base/llama/CMakeLists.txt" ]; then
    git init -q "$base/llama"
    git -C "$base/llama" fetch -q --depth 1 https://github.com/ggml-org/llama.cpp "$rev"
    git -C "$base/llama" checkout -q --detach "$rev"
fi
if [ -e "$base/llama/.git" ]; then
    test "$(git -C "$base/llama" rev-parse HEAD)" = "$rev"
    git -C "$base/llama" diff --quiet HEAD
fi
cd "$base"
cmake -G Ninja -S llama -B build -DCMAKE_TOOLCHAIN_FILE=$base/cross.cmake -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS_RELEASE="-O3 -DNDEBUG" -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG" -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_CPU_REPACK=ON -DGGML_LLAMAFILE=ON -DBUILD_SHARED_LIBS=OFF -DGGML_CCACHE=OFF -DGGML_ALL_WARNINGS=OFF -DLLAMA_ALL_WARNINGS=OFF >configure.log 2>&1 || { tail -50 configure.log;exit 2; }
tail -14 configure.log
ninja -C build -t targets all | grep "libllama-common" |head
ninja -C build -j"${JOBS:-3}" llama-common > compile.log 2>&1 || { tail -38 compile.log; exit 1; }
tail -5 compile.log


mkdir -p rt
cp "$here"/src/* rt/

flags="-std=c++17 -O3 -DNDEBUG -Illama/include -Illama/ggml/include -Illama/ggml/src -Illama/common -Illama/vendor -DNB_PROFILE -DNB_G256 -Illama/src -Illama/ggml/src/ggml-cpu -DGGML_SCHED_MAX_COPIES=4 -DGGML_USE_CPU_REPACK -DGGML_USE_LLAMAFILE -D_GNU_SOURCE -D_XOPEN_SOURCE=600"
python3 "$here/instrument.py"
./cc -std=gnu11 -O3 -DNDEBUG -Illama/ggml/include -Illama/ggml/src -Illama/ggml/src/ggml-cpu -DGGML_SCHED_MAX_COPIES=4 -DGGML_USE_CPU_REPACK -DGGML_USE_LLAMAFILE -D_GNU_SOURCE -D_XOPEN_SOURCE=600 -c rt/cpu_meter.c -o cpu_meter.o
./cc -std=gnu11 -O3 -c rt/flat1.c -o flat1.o
./ziglang/zig cc -target aarch64-linux-musl -mcpu=generic+v8_2a+sve2 -msve-vector-bits=128 -O3 -g0 -DNB_S128 -std=gnu11 -c rt/flat1.c -o flat128.o
for u in driver compact_ops flat_repack ops_angles; do
  ./cxx $flags -c rt/$u.cpp -o $u.o
done
printf "int main(){return 0;}\n" > base.cpp
./cxx -v -O3 -s -static -o base base.cpp > linkbase.log 2>&1
python3 "$here/ld.py"
echo "Output $base/nb43"
ls -lh nb43
readelf -d nb43 |head
