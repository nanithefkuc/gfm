#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

generate_api() {
    local have declared pinned out failed=0
    have=$(cargo public-api --version 2>/dev/null || true)
    [[ "${have}" == "cargo-public-api ${API_PUBLIC_API}" ]] || {
        printf 'api: need cargo-public-api %s, found "%s"; run: cargo binstall cargo-public-api@%s\n' \
            "${API_PUBLIC_API}" "${have}" "${API_PUBLIC_API}" >&2
        exit 2
    }
    API_NIGHTLY="${API_NIGHTLY}" API_FORMAT="${API_FORMAT}" python3 -m unittest -q api/test_surface.py
    declared=$(cargo metadata --no-deps --format-version 1 \
        | jq -r '.packages[0].features | keys - ["default", "internals"] | sort | join(",")')
    pinned=$(tr ',' '\n' <<<"${API_STABLE_FEATURES}" | sort | paste -sd,)
    [[ "${declared}" == "${pinned}" ]] || {
        printf 'api: API_STABLE_FEATURES is %s but the manifest declares %s\n' "${pinned}" "${declared}" >&2
        exit 2
    }
    out="target/api/generated"
    rm -rf "${out}"
    mkdir -p "${out}/inventory" "${out}/json"
    export RUSTDOCFLAGS="-Z unstable-options --document-hidden-items"
    local configs=(
        "portable|--no-default-features"
        "default|"
        "all|--no-default-features --features ${API_STABLE_FEATURES}"
    )
    {
        printf 'nightly %s\n' "${API_NIGHTLY}"
        printf 'rustdoc-json-format %s\n' "${API_FORMAT}"
        printf 'cargo-public-api %s (-s: blanket impls omitted)\n' "${API_PUBLIC_API}"
        printf 'rustdocflags %s\n' "${RUSTDOCFLAGS}"
        printf 'targets %s\n' "${API_TARGETS}"
        for entry in "${configs[@]}"; do
            local flags="${entry#*|}"
            printf 'config %s%s\n' "${entry%%|*}" "${flags:+ ${flags}}"
        done
    } >"${out}/metadata.txt"

    for target in ${API_TARGETS}; do
        for entry in "${configs[@]}"; do
            local config="${entry%%|*}"
            # shellcheck disable=SC2206
            local flags=(${entry#*|})
            local doc="target/api/${target}/doc/gfm.json"
            rm -f "${doc}"
            cargo +"${API_NIGHTLY}" public-api -s --color never --target "${target}" \
                --target-dir target/api "${flags[@]}" >"${out}/inventory/${config}-${target}.txt" \
                2>"${out}/${config}-${target}.log" || {
                cat "${out}/${config}-${target}.log" >&2
                exit 1
            }
            [[ -f "${doc}" ]] || {
                printf 'api: %s %s: rustdoc JSON missing after the run\n' "${config}" "${target}" >&2
                exit 1
            }
            cp "${doc}" "${out}/json/${config}-${target}.json"
            printf '# external re-exports\n' >>"${out}/inventory/${config}-${target}.txt"
            python3 api/surface.py reexports --format "${API_FORMAT}" \
                "${out}/json/${config}-${target}.json" >>"${out}/inventory/${config}-${target}.txt"
            local report
            if ! report=$(python3 api/surface.py paths --format "${API_FORMAT}" \
                "${out}/json/${config}-${target}.json" --mode "${API_PATHS_MODE}"); then
                printf '%s\n' "${report}"
                failed=1
            fi
            printf 'api: %-8s %-26s %s\n' "${config}" "${target}" "$(head -n 1 <<<"${report}" | sed 's/^surface: //')"
            [[ "${config}-${target}" == "all-x86_64-unknown-linux-gnu" ]] && printf '%s\n' "${report}" >"${out}/paths.txt"
        done
        local doc="target/api/${target}/doc/gfm.json"
        rm -f "${doc}"
        cargo +"${API_NIGHTLY}" rustdoc --lib --all-features --target "${target}" \
            --target-dir target/api -- -Z unstable-options --output-format json --document-hidden-items \
            2>"${out}/all-features-${target}.log" || {
            cat "${out}/all-features-${target}.log" >&2
            exit 1
        }
        [[ -f "${doc}" ]] || {
            printf 'api: all-features %s: rustdoc JSON missing after the run\n' "${target}" >&2
            exit 1
        }
        cp "${doc}" "${out}/json/all-features-${target}.json"
        python3 api/surface.py stable-paths-equal --format "${API_FORMAT}" \
            "${out}/json/all-features-${target}.json" "${out}/json/all-${target}.json" || failed=1
    done

    local metadata
    metadata=$(cargo metadata --format-version 1)
    while IFS= read -r dep; do
        local versions compat_track
        versions=$(jq -r --arg name "${dep}" '
            .resolve.root as $root
            | (.resolve.nodes[] | select(.id == $root) | .deps[]
               | select(any(.dep_kinds[]; .kind == null)) | select(.name == $name) | .pkg) as $pkg
            | .packages[] | select(.id == $pkg) | .version' <<<"${metadata}" | sort -u)
        [[ -n "${versions}" && $(wc -l <<<"${versions}") -eq 1 ]] || {
            printf 'api: re-exported crate %s does not resolve to exactly one normal dependency of gfm (found: %s)\n' \
                "${dep}" "${versions:-none}" >&2
            exit 1
        }
        compat_track=$(awk -F. '{ if ($1+0 > 0) print $1; else if ($2+0 > 0) print $1 "." $2; else print $0 }' <<<"${versions}")
        printf 'dependency %s %s\n' "${dep}" "${compat_track}"
    done < <(grep -h '^reexport ' "${out}"/inventory/*.txt | sed 's/^reexport [^=]*= //' | cut -d: -f1 | sort -u) >>"${out}/metadata.txt"

    if [[ "${API_PATHS_MODE}" == report ]]; then
        cat "${out}/paths.txt"
    else
        tail -n 1 "${out}/paths.txt"
    fi

    for entry in "${configs[@]}"; do
        local config="${entry%%|*}"
        local files=()
        for target in ${API_TARGETS}; do
            files+=("${out}/inventory/${config}-${target}.txt")
        done
        python3 api/surface.py same "${config}" "${files[@]}" || failed=1
    done
    return "${failed}"
}

cmd="${1:-check}"
shift || true

case "${cmd}" in
    check)
        generate_api
        out="target/api/generated"
        if ! diff -u api/metadata.txt "${out}/metadata.txt" || ! diff -ru api/inventory "${out}/inventory"; then
            printf 'api: the public surface differs from the committed inventory; an authorized API change runs `just api-update`\n' >&2
            exit 1
        fi
        echo "api: stable surface matches the committed inventory"
        ;;
    update)
        generate_api
        rm -rf api/inventory
        cp -r target/api/generated/inventory api/inventory
        cp target/api/generated/metadata.txt api/metadata.txt
        echo "api: inventory rewritten; review git diff -- api/"
        ;;
    *)
        printf 'api.sh: unknown command "%s"\n' "${cmd}" >&2
        exit 2
        ;;
esac
