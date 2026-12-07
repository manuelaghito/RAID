#!/usr/bin/env bash
## run queue of 2026-11-27: u+v on A04, REAL 160m target, loss restricted by a mask/weight (data.loss_mask,
## scripts/make_loss_masks.py, folders under data/processed/):
##   weight  loss_mask_uv_weight  per cell-day weight = share of the error that is small-scale (B soft)
##   fixed   loss_mask_uv_fixed   only cells where small-scale detail is >= half of the error on average (A)
##   daily   loss_mask_uv_daily   only cell-days where 800m and 160m agree at the large scale (B hard)
## seed_study.sh (20 epochs, folds val2024 + val2025 + ensemble, test scored on all cells and interior).
## waits for the target_adj queue (queue_20261126_adj.sh) to finish first.
##   GPU0: seed 0 of weight, fixed, daily;  GPU1: seed 1 of the same
## results: <O>/u_v/20261127_mask/<label>_seed<s>; finished seeds are skipped, so after a crash just start it again.
##
## usage (uses this worktree's code and the repo venv):
##   bash scripts/queues/queue_20261127_mask.sh          # both queues in detached screens raid_mask_gpu0 / _gpu1
##   bash scripts/queues/queue_20261127_mask.sh gpu1     # or one queue in the foreground
## logs: <O>/queue_20261127_mask_gpu<N>.log
## scores on the masks (CPU), e.g.:
##   python3 scripts/score_masked.py --processed_dir /data/prosjekt/15915_RAID/data/processed --edge_pixels 10 \
##     --masks all loss_mask_uv_fixed loss_mask_uv_daily loss_mask_uv_weight --eval_dirs <label>=<run>/u_v/ensemble/eval_test_trim10 ...
set -euo pipefail

here="$(cd "$(dirname "$0")/../.." && pwd)"
VENV=${VENV:-/gpfs/gpfs0/osea/manuel/RAID/.venv}
O=${O:-/data/prosjekt/15915_RAID/train/step1B}
OUT="$O/u_v/20261127_mask"
export FOLDS="val2024 val2025"

wait_adj() {
    while pgrep -f "queue_20261126_adj.sh" > /dev/null; do
        echo "$(date '+%F %T') target_adj queue still running, waiting"
        sleep 300
    done
}

masks() {   # masks <gpu> <seed>
    for m in weight fixed daily; do
        CUDA_VISIBLE_DEVICES=$1 LABEL=$m SEEDS="$2" bash scripts/seed_study.sh "configs/step1b_unet_uv_mask$m.yaml" "$OUT"
    done
}

gpu0() { wait_adj; masks 0 0; }
gpu1() { wait_adj; masks 1 1; }

case "${1:-}" in
    gpu0|gpu1)
        cd "$here"
        source "$VENV/bin/activate"
        export PYTHONPATH="$here/src"          # this branch's raid package, not the one installed from dev
        echo "=== $(date '+%F %T') queue mask $1, code $(git -C "$here" rev-parse --short HEAD) in $here"
        "$1"
        echo "=== $(date '+%F %T') queue mask $1 done"
        ;;
    "")
        for q in gpu0 gpu1; do
            if screen -ls | grep -q "\.raid_mask_$q[[:space:]]"; then
                echo "screen raid_mask_$q already exists, not starting it again"
                continue
            fi
            screen -dmS "raid_mask_$q" bash -c "bash '$here/scripts/queues/queue_20261127_mask.sh' $q 2>&1 | tee -a '$O/queue_20261127_mask_$q.log'"
            echo "started screen raid_mask_$q (log $O/queue_20261127_mask_$q.log)"
        done
        ;;
    *)
        echo "usage: $0 [gpu0|gpu1]" >&2
        exit 1
        ;;
esac
