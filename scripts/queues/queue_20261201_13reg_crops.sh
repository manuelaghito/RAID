#!/usr/bin/env bash
## run queue of 2026-12-01: the 13-region model (u+v, agreement-weighted loss, fold dayval, base channels 32) with
## more random crops per region and day. The 13reg runs of 2026-11-30 used 2 crops (A04 seen ~23 000 times in 20
## epochs) while the A04-only runs used the default 20 (~151 000): the 13-region model is likely undertrained.
##   GPU0: 6 crops per day  (~44 800 crops per epoch, ~3x)   configs/step1b_unet_uv_maskweight_13reg_crops6.yaml
##   GPU1: 12 crops per day (~89 500 crops per epoch, ~6x)   configs/step1b_unet_uv_maskweight_13reg_crops12.yaml
## both seed 0, 20 epochs; then each scores test 2026 in every region, interior (trim10):
## <run>/u_v/dayval/eval_test_trim10_<region folder>
## results: <O>/u_v/20261201_agreeweight_13reg_crops/crops<6|12>_seed0; a trained run is skipped, so after a crash
## just start again (an unfinished run restarts from scratch: move its folder away first).
##
## usage (uses this worktree's code and the repo venv):
##   bash scripts/queues/queue_20261201_13reg_crops.sh          # both GPUs, detached screens raid_crops_gpu0/1
##   bash scripts/queues/queue_20261201_13reg_crops.sh gpu1     # or one in the foreground
## logs: <O>/queue_20261201_13reg_crops_gpu<N>.log
set -euo pipefail

here="$(cd "$(dirname "$0")/../.." && pwd)"
VENV=${VENV:-/gpfs/gpfs0/osea/manuel/RAID/.venv}
O=${O:-/data/prosjekt/15915_RAID/train/step1B}
P=${P:-/data/prosjekt/15915_RAID}
REGIONS="processed_A01 processed_A02 processed_A03 processed processed_A05 processed_A06 processed_A07
         processed_A08 processed_A09 processed_A10 processed_A11 processed_A12 processed_A13"

run() {   # gpu config label
    local out="$O/u_v/20261201_agreeweight_13reg_crops/$3_seed0" d r
    d="$out/u_v/dayval"
    if [ -f "$d/best.pt" ] && [ -f "$d/train.log" ] && [ "$(grep -c '^epoch' "$d/train.log")" -ge 20 ]; then
        echo "$3 already trained"
    else
        CUDA_VISIBLE_DEVICES=$1 python3 scripts/train.py --config "$2" --fold dayval --output_dir "$out" --epochs 20 --seed 0
    fi
    for r in $REGIONS; do
        [ -f "$d/eval_test_trim10_$r/v/pred_v.npy" ] && { echo "$3 $r already evaluated"; continue; }
        CUDA_VISIBLE_DEVICES=$1 python3 scripts/evaluate.py --config "$2" --fold dayval --split test \
            --output_dir "$out" --processed_dir "$P/data/$r" --edge_pixels 10
    done
}

gpu0() { run 0 configs/step1b_unet_uv_maskweight_13reg_crops6.yaml crops6; }
gpu1() { run 1 configs/step1b_unet_uv_maskweight_13reg_crops12.yaml crops12; }

case "${1:-}" in
    gpu0|gpu1)
        cd "$here"
        source "$VENV/bin/activate"
        export PYTHONPATH="$here/src"          # this branch's raid package, not the one installed from dev
        echo "=== $(date '+%F %T') queue 13reg crops $1, code $(git -C "$here" rev-parse --short HEAD) in $here"
        "$1"
        echo "=== $(date '+%F %T') queue 13reg crops $1 done"
        ;;
    "")
        for q in gpu0 gpu1; do
            if screen -ls | grep -q "\.raid_crops_$q[[:space:]]"; then
                echo "screen raid_crops_$q already exists, not starting it again"
                continue
            fi
            screen -dmS "raid_crops_$q" bash -c "bash '$here/scripts/queues/queue_20261201_13reg_crops.sh' $q 2>&1 | tee -a '$O/queue_20261201_13reg_crops_$q.log'"
            echo "started screen raid_crops_$q (log $O/queue_20261201_13reg_crops_$q.log)"
        done
        ;;
    *)
        echo "usage: $0 [gpu0|gpu1]" >&2
        exit 1
        ;;
esac
