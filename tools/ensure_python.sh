#!/bin/bash
# Source from hangang_env.sh and each Slurm batch entrypoint. This selects a
# compatible Python on the *node actually running the workload*. The pinned
# absolute executable is propagated via Slurm --export=ALL to successor jobs.
# Deliberately avoid "set -e" or changing shell options in sourced files.
_hg_py_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
_hg_py_wrapper="${_hg_py_root}/tools/python_runtime/bin/python3"

_hg_py_supported() {
    [[ -n "${1:-}" && -x "$1" ]] || return 1
    "$1" -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] < (4, 0) else 1)' >/dev/null 2>&1
}

_hg_py_find() {
    local exe path resolved
    # Honor an explicitly pinned Python when available. Do not mistake our
    # wrapper for the real interpreter or allow recursive wrapper execution.
    if _hg_py_supported "${HANGANG_PYTHON_REAL:-}"; then
        resolved="$(readlink -f "${HANGANG_PYTHON_REAL}")"
        if [[ "$resolved" != "$_hg_py_wrapper" ]]; then
            printf '%s\n' "$resolved"
            return 0
        fi
    fi
    for exe in python3.11 python3.12 python3.13 python3.10 python3; do
        path="$(command -v "$exe" 2>/dev/null || true)"
        [[ -n "$path" ]] || continue
        resolved="$(readlink -f "$path" 2>/dev/null || true)"
        [[ -n "$resolved" && "$resolved" != "$_hg_py_wrapper" ]] || continue
        if _hg_py_supported "$resolved"; then
            printf '%s\n' "$resolved"
            return 0
        fi
    done
    return 1
}

_hg_py_real="$(_hg_py_find)" || _hg_py_real=''
if [[ -z "$_hg_py_real" ]]; then
    # Known Hangang beta module; prior env script only loaded it if python3
    # was completely absent, which is the cause of the submitted job failure.
    if ! type module >/dev/null 2>&1; then
        for _hg_py_init in /etc/profile.d/modules.sh /etc/profile.d/lmod.sh /usr/share/lmod/lmod/init/bash; do
            [[ -r "$_hg_py_init" ]] || continue
            source "$_hg_py_init"
            type module >/dev/null 2>&1 && break
        done
    fi
    if type module >/dev/null 2>&1; then
        if ! module load cray-python/3.11.7; then
            printf '[ERROR] Could not load cray-python/3.11.7; check module avail cray-python.\n' >&2
            return 2
        fi
        hash -r
    else
        printf '[ERROR] module is unavailable and no compatible Python >=3.10 was found.\n' >&2
        return 2
    fi
    _hg_py_real="$(_hg_py_find)" || _hg_py_real=''
fi
if [[ -z "$_hg_py_real" ]]; then
    printf '[ERROR] Python >=3.10 not found even after module load (PATH=%s).\n' "$PATH" >&2
    printf '[ERROR] Use module avail cray-python; a verified Python >=3.10 is required.\n' >&2
    return 2
fi
# Windows ZIP extraction/SSH transfer may drop POSIX execute bits.
if [[ -f "$_hg_py_wrapper" && ! -x "$_hg_py_wrapper" ]]; then
    chmod u+x "$_hg_py_wrapper" 2>/dev/null || true
fi
if [[ ! -x "$_hg_py_wrapper" ]]; then
    printf '[ERROR] Python wrapper is missing/not executable: %s\n' "$_hg_py_wrapper" >&2
    return 2
fi
export HANGANG_PYTHON_REAL="$_hg_py_real"
case ":$PATH:" in
    *":${_hg_py_root}/tools/python_runtime/bin:"*) ;;
    *) export PATH="${_hg_py_root}/tools/python_runtime/bin:$PATH" ;;
esac
hash -r
if ! python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
    printf '[ERROR] Python wrapper could not launch Python >=3.10.\n' >&2
    return 2
fi
printf '[HANGANG-PYTHON] %s (%s)\n' "$HANGANG_PYTHON_REAL" "$(python3 --version 2>&1)"
unset _hg_py_root _hg_py_wrapper _hg_py_real _hg_py_init
unset -f _hg_py_supported _hg_py_find
