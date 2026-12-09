#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

run_criterion() {
    local name="$1"
    shift
    local core pin=() select=()
    core=$(resolve_bench_core || true)
    if [[ -n "${core}" ]]; then
        pin=(taskset -c "${core}")
        echo "pinned to core ${core}"
    else
        echo "warning: ETALE_CORE unset; the run is not core-pinned" >&2
    fi
    [[ -n "${name}" ]] && select=(--bench "${name}")
    "${pin[@]}" cargo bench --all-features "${select[@]}" -- "$@"
}

mode="${1:-help}"
shift || true

case "${mode}" in
    help|-h|--help)
        cat <<'EOF'
Usage: just bench <mode> [args...]

Modes:
  save [name] [args...]           Save Criterion baseline (`before`)
  compare [name] [args...]        Compare against Criterion baseline (`before`)
  run [name] [args...]            Run Criterion with raw arguments
  profile [args...]               Build profiling profile with frame pointers
  perf <name> [seconds] [args...] Record perf profile for one bench target
EOF
        ;;
    save)
        name="${1:-}"
        [[ $# -gt 0 ]] && shift
        run_criterion "${name}" --save-baseline before "$@"
        ;;
    compare)
        name="${1:-}"
        [[ $# -gt 0 ]] && shift
        run_criterion "${name}" --baseline before "$@"
        ;;
    run)
        name="${1:-}"
        [[ $# -gt 0 ]] && shift
        run_criterion "${name}" "$@"
        ;;
    profile)
        RUSTFLAGS="-C force-frame-pointers=yes" cargo build --profile profiling --all-features --all-targets "$@"
        ;;
    perf)
        name="${1:?usage: bench.sh perf <bench-name> [seconds] [args...]}"
        shift
        seconds="${1:-5}"
        [[ $# -gt 0 ]] && shift
        bin=$(RUSTFLAGS="-C force-frame-pointers=yes" cargo build --profile profiling \
            --all-features --bench "${name}" --message-format=json-render-diagnostics \
            | jq -r 'select(.executable != null) | .executable' | tail -1)
        [[ -n "${bin}" ]] || { echo "no bench binary for ${name}" >&2; exit 1; }
        core=$(resolve_bench_core || true)
        pin=()
        [[ -n "${core}" ]] && pin=(taskset -c "${core}")
        "${pin[@]}" perf record -g --call-graph fp -o perf.data -- \
            "${bin}" --bench --profile-time "${seconds}" "$@"
        echo "perf report -i perf.data"
        ;;
    *)
        printf 'bench.sh: unknown mode "%s" (run `just bench help`)\n' "${mode}" >&2
        exit 2
        ;;
esac
