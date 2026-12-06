#!/usr/bin/env bash
# Build on node 0, once per set of native inputs. Print the snapshot path last.
set -euo pipefail
repo=$1
revision=$2
python=$3
cache=${4:-"$repo/.megamoe-runs/code"}
cd "$repo"
mkdir -p "$cache"
exec 9>"$cache/prepare.lock"
flock 9

# Some Ascend hosts ship an older system libstdc++ alongside CANN's C++20 compiler.
toolchain=${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/ascend-toolkit/latest}}/tools/hcc/bin/$(uname -m)-target-linux-gnu
if [[ -z ${CXX:-} && -x "$toolchain-g++" ]] && ! c++ -std=c++20 -E -x c++ - >/dev/null 2>&1 <<< '#include <format>'; then
    export CXX="$toolchain-g++" CC="${CC:-$toolchain-gcc}"
    # CANN's compiler sysroot does not include the host elfutils headers used by deep-jit.
    if [[ -f /usr/include/elfutils/libdwfl.h ]]; then
        export CPATH="${CPATH:+$CPATH:}/usr/include"
    fi
fi
abi=$("$python" -c 'import os, platform, sysconfig, torch, torch_npu
print(sysconfig.get_config_var("SOABI"), platform.machine(), torch.__version__, torch_npu.__version__,
      torch.compiled_with_cxx11_abi(), os.getenv("ASCEND_HOME_PATH"), os.getenv("ASCEND_TOOLKIT_HOME"),
      os.getenv("CC"), os.getenv("CXX"), os.getenv("CXXFLAGS"), os.getenv("CPATH"))')
native=$( { echo "$abi"; git rev-parse "$revision:csrc" "$revision:deep_gemm/include" "$revision:setup.py" \
    "$revision:scripts/generate_pyi.py" "$revision:third-party/deep-jit" "$revision:third-party/magic_enum"; } | sha256sum | cut -c1-64 )
snapshot="$cache/$revision-$native"
if [[ -f "$snapshot.tar.gz" && -d "$snapshot" ]]; then
    echo "$snapshot"
    exit 0
fi

tmp=$(mktemp -d "$cache/.prepare.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
mkdir "$tmp/src"
git archive "$revision" | tar -x -C "$tmp/src"
ext=$("$python" -c 'import sysconfig; print("_C" + sysconfig.get_config_var("EXT_SUFFIX"))')
lib="$cache/native-$native/deep_gemm/$ext"
if [[ ! -f "$lib" ]]; then
    for dep in third-party/deep-jit third-party/magic_enum; do
        pin=$(git rev-parse "$revision:$dep")
        if [[ ! -e "$dep/.git" ]]; then
            GIT_TERMINAL_PROMPT=0 bash "$repo/scripts/megamoe_git.sh" submodule update --init -- "$dep"
        fi
        if ! git -C "$dep" cat-file -e "$pin^{commit}" 2>/dev/null; then
            GIT_TERMINAL_PROMPT=0 bash "$repo/scripts/megamoe_git.sh" -C "$dep" fetch origin "$pin"
        fi
        git -C "$dep" archive "$pin" include | tar -x -C "$tmp/src/$dep"
    done
    (cd "$tmp/src" && PYTHONDONTWRITEBYTECODE=1 DG_SKIP_BUILD=0 DG_USE_LOCAL_VERSION=0 "$python" setup.py build_ext \
        --build-temp "$tmp/obj" --build-lib "$tmp/lib")
    test -s "$tmp/lib/deep_gemm/$ext"
    mv -T "$tmp/lib" "$cache/native-$native"
    # Submodule headers are build inputs for _C. Workers only need the packaged extension.
    rm -rf -- "$tmp/src/third-party/deep-jit/include" "$tmp/src/third-party/magic_enum/include"
fi
cp "$lib" "$tmp/src/deep_gemm/$ext"
tar -czf "$tmp/source.tar.gz" -C "$tmp/src" .
if [[ ! -d "$snapshot" ]]; then mv -T "$tmp/src" "$snapshot"; fi
mv -T "$tmp/source.tar.gz" "$snapshot.tar.gz"
echo "$snapshot"
