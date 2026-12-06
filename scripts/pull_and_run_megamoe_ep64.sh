#!/usr/bin/env bash
set -euo pipefail
scripts=$(cd -- "$(dirname -- "$0")" && pwd)
bash "$scripts/megamoe_git.sh" -C "$scripts/.." pull --ff-only
# Open the launcher after the pull so this invocation uses the updated checkout.
exec bash -l "$scripts/launch_megamoe_ep64.sh" "$@"
