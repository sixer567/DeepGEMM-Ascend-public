#!/usr/bin/env bash
# Run once in the Region X builder container, after sourcing the CANN environment.
set -euo pipefail
[[ $# == 3 ]] || {
    echo "Usage: $0 CANN_PYTHON ARTIFACT_DIR X_TIMER_BUILD_DIR" >&2
    exit 2
}
src=$(cd -- "$(dirname -- "$0")/.." && pwd)
py=$(realpath -- "$1")
art=$(realpath -m -- "$2")
donor=$(realpath -- "$3")
[[ -x $py && ! -e $art ]]
: "${ASCEND_HOME_PATH:?Source the Region X CANN environment first}"
# The donor is the existing successful fc5a2b9 v3 build tree, not an old wheel.
test -f "$donor/shim_compat/format"
test -d "$donor/third-party/deep-jit/include"
test -d "$donor/third-party/magic_enum/include"
head=$(git -C "$src" rev-parse HEAD)
git -C "$src" diff --quiet HEAD --
work=$(mktemp -d /deepep-test/dispatch-pair-v4-build.XXXXXX)
mkdir -- "$art"
printf '%s\n' "$head" > "$art/commit.txt"
printf '%s\n' "$work" > "$art/build-dir.txt"
git -C "$src" ls-tree "$head" third-party/deep-jit third-party/magic_enum > "$art/submodule-gitlinks.txt"
git -C "$src" archive "$head" | tar -x -C "$work"
for dep in deep-jit magic_enum; do
    mkdir -p -- "$work/third-party/$dep"
    cp -a -- "$donor/third-party/$dep/." "$work/third-party/$dep/"
done
cp -a -- "$donor/shim_compat" "$work/"
# Same two host-only P257 edits as the existing X build. Refuse an unknown source layout.
"$py" -I - "$work" <<'PY'
from pathlib import Path
from sys import argv
root = Path(argv[1])
for name, old, new in (
    ('setup.py', 'build_include_dirs = [\n',
     "build_include_dirs = [\n    os.path.join(current_dir, 'shim_compat'),\n"),
    ('csrc/apis/aclnn.hpp', 't_a, t_d, nullptr, zero, false, "full", &ws_size, &executor',
     't_a, t_d, nullptr, zero, false, "full", 0, &ws_size, &executor'),
):
    path = root / name
    text = path.read_text()
    if text.count(old) != 1:
        raise SystemExit(f'{path}: unexpected CANN compatibility anchor')
    path.write_text(text.replace(old, new, 1))
PY
cd -- "$work"
unset PYTHONHOME PYTHONPATH DG_JIT_CACHE_DIR DJ_JIT_CACHE_DIR
DG_SKIP_BUILD=0 DG_USE_LOCAL_VERSION=0 "$py" -m pip wheel -v --no-build-isolation --no-deps . -w "$art" \
    > "$art/build.log" 2>&1
cd -- "$art"
wheels=(deep_gemm-*.whl)
[[ ${#wheels[@]} == 1 && -f ${wheels[0]} ]]
printf '%s\n' "${wheels[0]}" > wheel-name.txt
sha256sum -- "${wheels[0]}" > wheel.sha256
printf '%s\n' "$art/${wheels[0]}"
