#!/usr/bin/env bash
# S1 training and archived reference comparisons. Select one stage at a time.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
net="${CONTACTNET_PYTHON:-python3}"
geom="${HOT3D_PYTHON:-python3}"
mj="${MJ_PYTHON:-python3}"
device="${S2L_DEVICE:-cuda}"
seeds=(--seeds 3 17 37)
first=(--models rho10 rho30 local30)
revised=(--models mined10 mined30 margin10 margin30)
run_s1_step() {
  local py="$1" module="$2"
  shift 2
  local cmd=("$py" -u -m "demo_transfer.$module" "$@")
  printf '%q ' "${cmd[@]}"
  printf '\n'
  if [[ "${S2L_DRY_RUN:-0}" != 1 ]]; then "${cmd[@]}"; fi
}
case "${1:-}" in
  prepare)
    run_s1_step "$geom" meshes
    run_s1_step "$geom" prepare
    run_s1_step "$geom" draw_assets assets
    run_s1_step "$geom" condex_clear --pool
    run_s1_step "$mj" condex_clear
    ;;
  labels)
    run_s1_step "$net" s1_data --workers "${S2L_WORKERS:-2}" --verify
    ;;
  first)
    run_s1_step "$net" s1_fit "${seeds[@]}" "${first[@]}" --epochs 6 --device "$device"
    ;;
  mine)
    run_s1_step "$net" s1_mine --device "$device"
    ;;
  revised)
    run_s1_step "$net" s1_fit "${seeds[@]}" "${revised[@]}" --epochs 6 --device "$device"
    run_s1_step "$net" s1_choice
    ;;
  evaluate)
    run_s1_step "$net" s1_eval "${seeds[@]}" "${first[@]}" --device cpu --name s1_transfer
    run_s1_step "$net" s1_eval "${seeds[@]}" "${revised[@]}" --device cpu --name s1_revised
    ;;
  force)
    run_s1_step "$mj" s1_force --name s1_transfer --workers 1
    run_s1_step "$mj" s1_force --name s1_revised --workers 1
    ;;
  top)
    run_s1_step "$net" s1_top_contacts
    ;;
  *) echo "Usage: bash scripts/s1.sh {prepare|labels|first|mine|revised|evaluate|force|top}" >&2; exit 2 ;;
esac
