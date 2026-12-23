#!/usr/bin/env bash
# Main HOT3D training path. No ARCTIC or demonstration data is read here.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python_bin="${CONTACTNET_PYTHON:-python3}"
root=runs/hot3d_study
split=(--val-people P0002 P0009 --val-objects 4 9 14 19 24 29
       --test-people P0011 P0013 --test-objects 2 7 12 17 22 27)
teacher=(--stride 5 --task contactnet/pilot.json --partitions 8 --trials 6 --seed 3)
two_hands=(--init "$root/encoder/pretrain.best.pt" --seed 3 --epochs 6 --lr 0.0001
           --accumulate 8 --cache-inputs --beam 4 --top 2 --relational)
run_training_module() {
  local cmd=("$python_bin" -u -m "$@")
  printf '%q ' "${cmd[@]}"
  printf '\n'
  if [[ "${S2L_DRY_RUN:-0}" != 1 ]]; then "${cmd[@]}"; fi
}
run_hot3d_stage() {
  case "$1" in
    encoder)
      run_training_module contactnet pretrain "${split[@]}" --seed 3 --mode single --stride 3 \
        --min-units 2 --epochs 10 --batch 48 --lr 0.0001 --shuffle-buffer 768 --out "$root/encoder"
      ;;
    bimanual)
      run_training_module contactnet teacher "${split[@]}" "${teacher[@]}" --mode both \
        --min-units 4 --samples 3000 --val-samples 400 --per-clip 4 --workers "${S2L_WORKERS:-5}" --out "$root/labels"
      run_training_module contactnet fit "${split[@]}" "${two_hands[@]}" \
        --labels "$root/labels" --tuple-mix 0.5 --out "$root/relation_mix"
      run_training_module contactnet.quality --labels "$root/labels" --features mechanics \
        --seed 3 --out "$root/quality"
      run_training_module contactnet.mine --labels "$root/labels" --init "$root/relation_mix/fit.best.pt" \
        --quality "$root/quality/quality.best.pt" --draws 192 --keep 3 --temperature 1.15 \
        --extra-prior 6 --penalty 4 --workers "${S2L_WORKERS:-5}" --out "$root/mined"
      run_training_module contactnet fit "${split[@]}" "${two_hands[@]}" \
        --labels "$root/mined" --tuple-mix 1 --tuple-power 4 --tuple-penalty 8 --closure \
        --lookahead --partition-mechanics --out "$root/prn_stats"
      ;;
    mixed)
      run_training_module contactnet teacher "${split[@]}" "${teacher[@]}" --mode single-per-object \
        --min-units 3 --samples 1226 --val-samples 172 --per-clip 1 --workers 1 --device cpu --out "$root/single_labels"
      run_training_module contactnet.one_hand --device cpu --draws 96 --keep 4 --extra-prior 3 \
        --temperature 1.2 --penalty 2
      run_training_module contactnet.quality --labels "$root/single_mix" --features pair_axes \
        --seed 3 --epochs 40 --out "$root/mixquality_axis"
      run_training_module contactnet.region_teacher --workers "${S2L_WORKERS:-5}"
      run_training_module contactnet.region_teacher --workers "${S2L_WORKERS:-5}" --verify
      ;;
    region)
      local seed suffix radius
      for seed in 3 17 37; do
        suffix="_s$seed"
        if [[ $seed == 3 ]]; then suffix=""; fi
        for radius in 10 30; do
          run_training_module contactnet fit "${split[@]}" --labels "$root/region$radius" \
            --init "$root/prn_stats/fit.best.pt" --seed "$seed" --tuple-mix 1 --epochs 3 \
            --lr 0.00003 --accumulate 8 --beam 4 --top 2 --relational --tuple-power 8 \
            --tuple-penalty 2 --closure --lookahead --partition-mechanics --save-every 100 \
            --out "$root/one_region${radius}${suffix}" --round-axes --metric-targets
        done
      done
      ;;
    *) echo "Usage: bash scripts/hot3d.sh {encoder|bimanual|mixed|region|all}" >&2; return 2 ;;
  esac
}
if [[ "${1:-}" == all ]]; then
  for stage in encoder bimanual mixed region; do run_hot3d_stage "$stage"; done
else
  run_hot3d_stage "${1:-}"
fi
