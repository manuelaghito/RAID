#!/usr/bin/env bash
## run queue of 2026-11-30 (evening): u+v, agreement-weighted loss, ALL 13 regions train (the model is meant for
## these regions and new years). Fold dayval: 2023-2025 (2023 = 12 days), days 1-5 of every month validate in
## every region (every 3rd of them), training drops those days +-1 day; replaces the year folds, which each
## trained on ~1 year. configs/step1b_unet_uv_maskweight_13reg[_c64].yaml
##   GPU0: base_channels 32 (2.0 M parameters, as all runs so far)
##   GPU1: base_channels 64 (7.8 M parameters)
## both seed 0, 20 epochs, 2 crops per region and day (~14 900 crops per epoch); then each scores test 2026 in
## every region, interior (trim10): <run>/u_v/dayval/eval_test_trim10_<region folder>
## results: <O>/u_v/20261130b_agreeweight_13reg/c<32|64>_seed0; a trained run is skipped, so after a crash just start again.
## KEEP="c64" (labels) keeps that run's best.pt even if training stopped before epoch 20 and only evaluates it
## (2026-11-30 18:09 a GPFS "stale file handle" killed both runs: c64 after epoch 18, c32 after epoch 14).
##
## usage (uses this worktree's code and the repo venv):
##   bash scripts/queues/queue_20261130_13reg.sh          # both GPUs, detached screens raid_13reg_gpu0/1
##   bash scripts/queues/queue_20261130_13reg.sh gpu1     # or one in the foreground
## logs: <O>/queue_20261130_13reg_gpu<N>.log
set -euo pipefail

here="$(cd "$(dirname "$0")/../.." && pwd)"
VENV=${VENV:-/gpfs/gpfs0/osea/manuel/RAID/.venv}
O=${O:-/data/prosjekt/15915_RAID/train/step1B}
P=${P:-/data/prosjekt/15915_RAID}
REGIONS="processed_A01 processed_A02 processed_A03 processed processed_A05 processed_A06 processed_A07
         processed_A08 processed_A09 processed_A10 processed_A11 processed_A12 processed_A13"

run() {   # gpu config label
    local out="$O/u_v/20261130b_agreeweight_13reg/$3_seed0" d r
    d="$out/u_v/dayval"
    if [ -f "$d/best.pt" ] && [ -f "$d/train.log" ] && [ "$(grep -c '^epoch' "$d/train.log")" -ge 20 ]; then
        echo "$3 already trained"
    elif [ -f "$d/best.pt" ] && [[ " ${KEEP:-} " == *" $3 "* ]]; then
        echo "$3 keeping best.pt of the unfinished run (KEEP)"
    else
        CUDA_VISIBLE_DEVICES=$1 python3 scripts/train.py --config "$2" --fold dayval --output_dir "$out" --epochs 20 --seed 0
    fi
    for r in $REGIONS; do
        [ -f "$d/eval_test_trim10_$r/v/pred_v.npy" ] && { echo "$3 $r already evaluated"; continue; }
        CUDA_VISIBLE_DEVICES=$1 python3 scripts/evaluate.py --config "$2" --fold dayval --split test \
            --output_dir "$out" --processed_dir "$P/data/$r" --edge_pixels 10
    done
}

gpu0() { run 0 configs/step1b_unet_uv_maskweight_13reg.yaml c32; }
gpu1() { run 1 configs/step1b_unet_uv_maskweight_13reg_c64.yaml c64; }

case "${1:-}" in
    gpu0|gpu1)
        cd "$here"
        source "$VENV/bin/activate"
        export PYTHONPATH="$here/src"          # this branch's raid package, not the one installed from dev
        echo "=== $(date '+%F %T') queue 13reg $1, code $(git -C "$here" rev-parse --short HEAD) in $here"
        "$1"
        echo "=== $(date '+%F %T') queue 13reg $1 done"
        ;;
    "")
        for q in gpu0 gpu1; do
            if screen -ls | grep -q "\.raid_13reg_$q[[:space:]]"; then
                echo "screen raid_13reg_$q already exists, not starting it again"
                continue
            fi
            screen -dmS "raid_13reg_$q" bash -c "KEEP='${KEEP:-}' bash '$here/scripts/queues/queue_20261130_13reg.sh' $q 2>&1 | tee -a '$O/queue_20261130_13reg_$q.log'"
            echo "started screen raid_13reg_$q (log $O/queue_20261130_13reg_$q.log)"
        done
        ;;
    *)
        echo "usage: $0 [gpu0|gpu1]" >&2
        exit 1
        ;;
esac
