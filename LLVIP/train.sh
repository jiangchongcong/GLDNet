#!/usr/bin/env bash
set -euo pipefail

dataset_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
dataset=${dataset_dir##*/}
scale=${1:-}

case "$scale" in
    2|4) shift ;;
    -h|--help)
        printf 'Usage: bash %s/train.sh {2|4} [extra options...]
' "$dataset"
        exit 0
        ;;
    *)
        printf 'Usage: bash %s/train.sh {2|4} [extra options...]
' "$dataset" >&2
        exit 2
        ;;
esac

cd "$dataset_dir/.."
exec "${PYTHON_BIN:-python}" -m basicsr.train -opt "$dataset/train_x$scale.yml" "$@"
