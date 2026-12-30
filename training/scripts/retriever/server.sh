#!/usr/bin/env bash
# Both positional PORT [DEVICE] and --port PORT --device DEVICE are supported.
set -euo pipefail
if (( $# )) && [[ $1 != -* ]]; then
    port=$1
    shift
    if (( $# )) && [[ $1 != -* ]]; then
        device=$1
        shift
        set -- --device "$device" "$@"
    fi
    set -- --port "$port" "$@"
fi
exec bash "$(dirname "${BASH_SOURCE[0]}")/../server/retriever.sh" "$@"
