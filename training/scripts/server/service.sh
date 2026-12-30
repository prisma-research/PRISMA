#!/bin/bash
# Source this helper from a training launcher. Each Linux service gets its own
# process group and a role marker, so a reused PID or port cannot target a peer.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_ROOT"
WEIGHTS_DIR="${WEIGHTS_DIR:-$PROJECT_ROOT/../weights}"
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:$PYTHONPATH}"

prisma_owned() {
    local name=$1 pid=$2
    [[ $pid =~ ^[1-9][0-9]*$ ]] &&
        [[ -r /proc/$pid/environ ]] &&
        grep -Fzxq "PRISMA_SERVICE=$PROJECT_ROOT/$name" "/proc/$pid/environ" &&
        [[ $(ps -o pgid= -p "$pid" | tr -d ' ') == "$pid" ]]
}

prisma_launch() {
    local name=$1 log=$2 pid file="logs/$1.pid"
    shift 2
    mkdir -p logs
    if [[ -f $file ]] && prisma_owned "$name" "$(<"$file")"; then
        echo "$name is already starting or running. See $log." >&2
        return 1
    fi
    nohup setsid env "PRISMA_SERVICE=$PROJECT_ROOT/$name" "$@" > "$log" 2>&1 </dev/null &
    pid=$!
    printf '%s\n' "$pid" > "$file"
    echo "Starting $name (PID $pid). See $log."
}

prisma_stop() {
    local name=$1 file="logs/$1.pid" pid
    [[ -f $file ]] || return 0
    pid=$(<"$file")
    if ! prisma_owned "$name" "$pid"; then
        echo "No matching $name service. Skipping stale PID file $file."
        return 0
    fi
    kill -TERM -- "-$pid"
    for _ in {1..30}; do
        if ! kill -0 -- "-$pid" 2>/dev/null; then
            rm -f -- "$file"
            echo "Stopped $name."
            return 0
        fi
        sleep 1
    done
    echo "$name has not finished stopping. Inspect $file." >&2
    return 1
}

# Launch one server, then wait for its health endpoint.
prisma_start() {
    local name=$1 log=$2 port=$3 endpoint=$4 timeout=$5 pid
    shift 5
    if [[ ! $port =~ ^[1-9][0-9]{0,4}$ ]] || ((port > 65535)); then
        echo "Invalid port: $port" >&2
        return 1
    fi
    local url="http://127.0.0.1:$port/$endpoint"
    if curl -fs --max-time 3 "$url" >/dev/null; then
        if [[ -f logs/$name.pid ]] && prisma_owned "$name" "$(<"logs/$name.pid")"; then
            echo "$name is already running at $url"
            return 0
        fi
        echo "Another service answers at $url. Check its identity before reuse." >&2
        return 1
    fi
    prisma_launch "$name" "$log" "$@"
    pid=$(<"logs/$name.pid")
    local deadline=$((SECONDS + timeout))
    while ((SECONDS < deadline)) && kill -0 "$pid" 2>/dev/null; do
        if curl -fs --max-time 3 "$url" >/dev/null; then
            echo "$name is ready at $url"
            return 0
        fi
        sleep 2
    done
    echo "$name failed to become ready. Check $log." >&2
    return 1
}

# Forward --port overrides to both the server and the readiness probe.
prisma_port() {
    local port=$1
    shift
    while (($#)); do
        case $1 in
            --port) port=${2:?Supply a port number}; shift ;;
            --port=*) port=${1#*=} ;;
        esac
        shift
    done
    printf '%s\n' "$port"
}
