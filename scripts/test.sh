#!/usr/bin/env bash
# Run in the three Python environments used for the numerical experiments.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
net="${CONTACTNET_PYTHON:-python3}"
geom="${HOT3D_PYTHON:-python3}"
mj="${MJ_PYTHON:-python3}"
case "${1:-core}" in
  core|all)
    "$net" -m unittest discover -v -s contactnet -t .
    "$net" -m unittest -v demo_transfer.test_{condex,conditional,demo,distance,policy,refine_teacher,s1,s1_assessment}
    if [[ "${1:-core}" == all ]]; then
      "$geom" -m unittest -v hot3d_preprocess.test_preprocess
      "$mj" -m unittest -v demo_transfer.test_{mj,one_tip,preload}
    fi
    ;;
  *) echo "Usage: bash scripts/test.sh [core|all]" >&2; exit 2 ;;
esac
