#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf 'Usage: bash tools/test.sh {FLIR|LLVIP} {2|4} [extra options...]\n'
}

if [[ ${1:-} == -h || ${1:-} == --help ]]; then
    usage
    exit 0
fi

dataset=${1:-}
scale=${2:-}
if [[ ( $dataset != FLIR && $dataset != LLVIP ) || ( $scale != 2 && $scale != 4 ) ]]; then
    usage >&2
    exit 2
fi
shift 2

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_root"
exec "${PYTHON_BIN:-python}" -m basicsr.test -opt "$dataset/test_x$scale.yml" "$@"
