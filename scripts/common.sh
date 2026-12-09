#!/usr/bin/env bash
# Shared configuration constants for gfm tooling scripts.

CRATE="gfm"
MSRV="1.93"
TIERS="v4x v3_gfni_crypto v3 v2 scalar"
COV_MIN="95"
COV_IGNORE=""
COV_EMULATED_TIERS="v4x v3_gfni_crypto"

# Runtime dependency allowlist (U5).
EXTERNAL="archmage rayon"
ECOSYSTEM="simdispatch fgf butterfly-fft poly-ring polymat gfm structmat fgraph softmetric lattica ratematch order-domain funcfield linear-code key-equation-engine gs-engine fengrao-engine reliability-engine bp-engine lattice-engine sc-engine ag-codes contort multiplicity alternant reed-muller streaming-rs mix-dpc ccrlnc raptor-q ldpc polar latticode gldlc"

# Stable API inventory tool pins.
API_NIGHTLY="nightly-2026-09-30"
API_PUBLIC_API="0.52.0"
API_FORMAT="61"
API_TARGETS="x86_64-unknown-linux-gnu"
API_PATHS_MODE="enforce"
API_STABLE_FEATURES="alloc,parallel,simd,simd512,std"

# Resolve pinned benchmark core: prefer ETALE_CORE, fall back to legacy FEC_GOLDEN_CORE.
resolve_bench_core() {
    local core="${ETALE_CORE:-${FEC_GOLDEN_CORE:-}}"
    if [[ -n "${core}" ]]; then
        export ETALE_CORE="${core}"
        printf '%s\n' "${core}"
    fi
}
