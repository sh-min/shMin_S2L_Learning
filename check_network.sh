#!/usr/bin/env bash
# End-to-end smoke test only. All checkpoints and generated pilot labels stay together.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"${CONTACTNET_PYTHON:-python3}" -m unittest -v contactnet.test_network
dest="runs/smoke_v2"
bash run_network.sh pretrain --batch 32 --steps 2 --val-steps 2 --out "$dest"
bash run_network.sh teacher --task contactnet/pilot.json --samples 8 --val-samples 6 \
  --partitions 4 --trials 5 --min-units 4 --per-clip 2 --out "$dest/labels"
bash run_network.sh fit --init "$dest/pretrain.pt" --labels "$dest/labels" --out "$dest"
bash run_network.sh predict --init "$dest/fit.pt" --task contactnet/pilot.json \
  --partitions 4 --samples 4 --min-units 4 --out "$dest"
