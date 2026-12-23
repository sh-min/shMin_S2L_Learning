#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
exec "${HF_BIN:-hf}" download bop-benchmark/hot3d \
    --repo-type dataset --include 'train_quest3/*.tar' \
    --local-dir datasets/hot3d --max-workers 4 "$@"
