#!/usr/bin/env bash
## run queue of 2026-11-30: u+v, agreement-weighted loss, A04 kept fully unseen:
##   training A06-A13 on all non-test years (2023-2025), validation (picks best.pt) on A01 (all non-test years,
##   every 2nd day); A02, A03, A05 left out (together they cover 60% of A04's sea). configs/step1b_unet_uv_maskweight_valregion.yaml
##   GPU1: fold regionval (training years 2023-2025), GPU0: fold regionval_no2024 (training years 2023 + 2025, as
##   fold val2024 of the A04 runs: does training on more years help, unlike the "full" models?); both seed 0 and
##   the same validation; each then scores A04, test 2026, all cells and trim10:
##   <run>/u_v/<fold>/eval_test[_trim10]_processed
## compare with 20261127_mask/weight_seed0/1 (same loss, trained on A04 itself).
## results: <O>/u_v/20261130_valregion/valregion_seed0/u_v/<fold>; a trained run is skipped, so after a crash just start again.
##
## usage (uses this worktree's code and the repo venv):
##   bash scripts/queues/queue_20261130_valregion.sh          # both GPUs, detached screens raid_valregion_gpu0/1
##   bash scripts/queues/queue_20261130_valregion.sh gpu1     # or one in the foreground
## logs: <O>/queue_20261130_valregion_gpu<N>.log
set -euo pipefail

here="$(cd "$(dirname "$0")/../.." && pwd)"
VENV=${VENV:-/gpfs/gpfs0/osea/manuel/RAID/.venv}
O=${O:-/data/prosjekt/15915_RAID/train/step1B}
P=${P:-/data/prosjekt/15915_RAID}
CFG=configs/step1b_unet_uv_maskweight_valregion.yaml

run_fold() {   # gpu fold
    local run="$O/u_v/20261130_valregion/valregion_seed0" d
    d="$run/u_v/$2"
    if [ -f "$d/best.pt" ] && [ -f "$d/train.log" ] && [ "$(grep -c '^epoch' "$d/train.log")" -ge 20 ]; then
        echo "fold $2 already trained"
    else
        CUDA_VISIBLE_DEVICES=$1 python3 scripts/train.py --config $CFG --fold "$2" --output_dir "$run" --epochs 20 --seed 0
    fi
    for t in 0 10; do
        CUDA_VISIBLE_DEVICES=$1 python3 scripts/evaluate.py --config $CFG --fold "$2" --split test \
            --output_dir "$run" --processed_dir "$P/data/processed" --edge_pixels $t
    done
}

gpu1() { run_fold 1 regionval; }
gpu0() { run_fold 0 regionval_no2024; }

case "${1:-}" in
    gpu0|gpu1)
        cd "$here"
        source "$VENV/bin/activate"
        export PYTHONPATH="$here/src"          # this branch's raid package, not the one installed from dev
        echo "=== $(date '+%F %T') queue valregion $1, code $(git -C "$here" rev-parse --short HEAD) in $here"
        "$1"
        echo "=== $(date '+%F %T') queue valregion $1 done"
        ;;
    "")
        for q in gpu0 gpu1; do
            if screen -ls | grep -q "\.raid_valregion_$q[[:space:]]"; then
                echo "screen raid_valregion_$q already exists, not starting it again"
                continue
            fi
            screen -dmS "raid_valregion_$q" bash -c "bash '$here/scripts/queues/queue_20261130_valregion.sh' $q 2>&1 | tee -a '$O/queue_20261130_valregion_$q.log'"
            echo "started screen raid_valregion_$q (log $O/queue_20261130_valregion_$q.log)"
        done
        ;;
    *)
        echo "usage: $0 [gpu0|gpu1]" >&2
        exit 1
        ;;
esac
