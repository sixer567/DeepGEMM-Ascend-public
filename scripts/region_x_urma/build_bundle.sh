#!/usr/bin/env bash
# 在与 X 运行时匹配的构建容器中执行，保留独立的 wheel 和实验包目录。
set -euo pipefail
[[ $# == 4 ]] || {
    echo "Usage: $0 CANN_PYTHON DONOR_DIR WHEEL_DIR BUNDLE_DIR" >&2
    exit 2
}
here=$(cd -- "$(dirname -- "$0")" && pwd)
py=$(realpath -- "$1")
donor=$(realpath -- "$2")
art=$(realpath -m -- "$3")
bundle=$(realpath -m -- "$4")
[[ ! -e $art && ! -e $bundle && $art != "$bundle" ]]
bash "$here/../build_dispatch_pair_ep64_x.sh" "$py" "$art" "$donor"
IFS= read -r wheel < "$art/wheel-name.txt"
"$py" -I -B "$here/run_once.py" --seal-wheel "$art/$wheel" --output "$bundle"
