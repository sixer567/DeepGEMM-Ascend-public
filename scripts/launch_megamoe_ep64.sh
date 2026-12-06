#!/usr/bin/env bash
set -euo pipefail
scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ -x /opt/deepgemm-ep64/bin/python3 && -f /opt/deepgemm-ep64/etc/worker-env.sh ]]; then
    exec /usr/bin/python3 -B "$scripts/run_deployed_megamoe_ep64.py" "$@"
fi
exec python3 "$scripts/run_megamoe_ep64.py" "$@"
