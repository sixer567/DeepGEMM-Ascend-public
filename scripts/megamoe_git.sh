#!/usr/bin/env bash
# Apply the cluster proxy to this Git invocation and its submodule children.
set -eu
proxy_file=${MEGAMOE_GIT_PROXY_FILE:-${XDG_CONFIG_HOME:-$HOME/.config}/megamoe/git-proxy}
if [[ -v MEGAMOE_GIT_PROXY ]]; then
    export http_proxy="$MEGAMOE_GIT_PROXY"
elif [[ -f "$proxy_file" ]]; then
    export http_proxy="$(cat -- "$proxy_file")"
else
    export http_proxy="${http_proxy:-http://141.4.83.208:9600}"
fi
export https_proxy="$http_proxy"
exec git --config-env=http.proxy=https_proxy "$@"
