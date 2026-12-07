#!/usr/bin/env bash
## run queue of 2026-11-27 (5): u+v trained on 12 regions (A01-A03, A05-A13), A04 held out entirely; agreement-
## weighted loss (each region's loss_mask_uv_weight); validation on A03; 2026 is test everywhere.
##   configs/step1b_unet_uv_maskweight_holdout_a04.yaml, seed 0
##   GPU1: fold val2024, after the zeta queue (and land800) are done on GPU1
##   GPU0: fold val2025, after the salt+temp queue (ts) is done on GPU0
## both wait for the loss weights of all 12 regions (validate/holdout/make_masks_12regions.log "all done").
## The GPU that finishes last evaluates on A04 (unseen region, test 2026): both folds + ensemble, all cells and
## interior (trim10) -> <run>/u_v/<fold|ensemble>/eval_test[_trim10]_processed
## compare with 20261127_mask/weight_seed0 (same loss, trained on A04).
## results: <O>/u_v/20261127_holdout/holdout_a04_seed0; a trained fold is skipped, so after a crash just start again.
##
## usage (uses this worktree's code and the repo venv); start AFTER the zeta queue, so GPU1 is not shared by both:
##   bash scripts/queues/queue_20261127_holdout.sh            # both GPUs in detached screens raid_holdout_gpu0/1
##   bash scripts/queues/queue_20261127_holdout.sh gpu1       # or one in the foreground
## logs: <O>/queue_20261127_holdout_gpu<N>.log
set -euo pipefail

here="$(cd "$(dirname "$0")/../.." && pwd)"
VENV=${VENV:-/gpfs/gpfs0/osea/manuel/RAID/.venv}
O=${O:-/data/prosjekt/15915_RAID/train/step1B}
P=${P:-/data/prosjekt/15915_RAID}
CFG=configs/step1b_unet_uv_maskweight_holdout_a04.yaml
RUN="$O/u_v/20261127_holdout/holdout_a04_seed0"
MASKLOG="$P/validate/holdout/make_masks_12regions.log"

wait_for() {   # wait while any of the given queue patterns runs
    for pat in "$@"; do
        while pgrep -f "$pat" > /dev/null; do
            echo "$(date '+%F %T') waiting for ${pat//[\[\]]/}"
            sleep 300
        done
    done
}

wait_masks() {
    until grep -q "all done" "$MASKLOG" 2>/dev/null; do
        echo "$(date '+%F %T') waiting for the loss weights of the 12 regions"
        sleep 300
    done
}

trained() {    # fold has 20 epochs and best.pt
    local d="$RUN/u_v/$1"
    [ -f "$d/best.pt" ] && [ -f "$d/train.log" ] && [ "$(grep -c '^epoch' "$d/train.log")" -ge 20 ]
}

train_fold() { # gpu fold
    if trained "$2"; then echo "fold $2 already trained"; return; fi
    CUDA_VISIBLE_DEVICES=$1 python3 scripts/train.py --config $CFG --fold "$2" --output_dir "$RUN" --epochs 20 --seed 0
}

evaluate_a04() { # gpu; only once both folds are trained, by whichever GPU gets here last
    local other=$2
    if ! trained "$other"; then echo "fold $other not trained yet: the other GPU evaluates"; return; fi
    for t in 0 10; do
        for f in val2024 val2025 ensemble; do
            CUDA_VISIBLE_DEVICES=$1 python3 scripts/evaluate.py --config $CFG --fold $f --split test \
                --output_dir "$RUN" --processed_dir "$P/data/processed" --edge_pixels $t
        done
    done
}

gpu1() {
    wait_for "[q]ueue_20261127_land800.sh gpu1" "[q]ueue_20261127_zeta.sh gpu1"
    wait_masks
    train_fold 1 val2024
    evaluate_a04 1 val2025
}

gpu0() {
    wait_for "[q]ueue_20261127_ts.sh gpu0"
    wait_masks
    train_fold 0 val2025
    evaluate_a04 0 val2024
}

case "${1:-}" in
    gpu0|gpu1)
        cd "$here"
        source "$VENV/bin/activate"
        export PYTHONPATH="$here/src"          # this branch's raid package, not the one installed from dev
        echo "=== $(date '+%F %T') queue holdout $1, code $(git -C "$here" rev-parse --short HEAD) in $here"
        "$1"
        echo "=== $(date '+%F %T') queue holdout $1 done"
        ;;
    "")
        for q in gpu0 gpu1; do
            if screen -ls | grep -q "\.raid_holdout_$q[[:space:]]"; then
                echo "screen raid_holdout_$q already exists, not starting it again"
                continue
            fi
            screen -dmS "raid_holdout_$q" bash -c "bash '$here/scripts/queues/queue_20261127_holdout.sh' $q 2>&1 | tee -a '$O/queue_20261127_holdout_$q.log'"
            echo "started screen raid_holdout_$q (log $O/queue_20261127_holdout_$q.log)"
        done
        ;;
    *)
        echo "usage: $0 [gpu0|gpu1]" >&2
        exit 1
        ;;
esac
