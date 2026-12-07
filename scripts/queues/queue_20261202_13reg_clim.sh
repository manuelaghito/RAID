#!/usr/bin/env bash
## run queue of 2026-12-02: the 13-region model (u+v, agreement-weighted loss, fold dayval, base channels 32,
## 12 crops per region and day) with the per-cell 160 m climatology of each region as 6 extra static inputs
## (scripts/make_climatology.py: mean u, v, speed, speed std, mean 160 m - 800 m correction; dayval training days
## only). Compare with 20261201_agreeweight_13reg_crops/crops12_seed0 (same setup without them).
##   configs/step1b_unet_uv_maskweight_13reg_crops12_clim.yaml, seed 0, 20 epochs; then test 2026 in every region,
##   interior (trim10): <run>/u_v/dayval/eval_test_trim10_<region folder>
## results: <O>/u_v/20261202_agreeweight_13reg_clim/clim_seed0; a trained run is skipped, so after a crash just
## start again (an unfinished run restarts from scratch: move its folder away first).
##
## usage (uses this worktree's code and the repo venv):
##   bash scripts/queues/queue_20261202_13reg_clim.sh            # detached screen raid_clim on GPU 0
##   GPU=1 bash scripts/queues/queue_20261202_13reg_clim.sh      # on GPU 1
##   bash scripts/queues/queue_20261202_13reg_clim.sh run        # in the foreground
## log: <O>/queue_20261202_13reg_clim.log
set -euo pipefail

here="$(cd "$(dirname "$0")/../.." && pwd)"
VENV=${VENV:-/gpfs/gpfs0/osea/manuel/RAID/.venv}
O=${O:-/data/prosjekt/15915_RAID/train/step1B}
P=${P:-/data/prosjekt/15915_RAID}
GPU=${GPU:-0}
CFG=configs/step1b_unet_uv_maskweight_13reg_crops12_clim.yaml
REGIONS="processed_A01 processed_A02 processed_A03 processed processed_A05 processed_A06 processed_A07
         processed_A08 processed_A09 processed_A10 processed_A11 processed_A12 processed_A13"

run() {
    local out="$O/u_v/20261202_agreeweight_13reg_clim/clim_seed0" d r
    d="$out/u_v/dayval"
    for r in $REGIONS; do
        [ -f "$P/data/$r/static/clim_dv.npy" ] || { echo "missing $P/data/$r/static/clim_*.npy: run scripts/make_climatology.py" >&2; exit 1; }
    done
    if [ -f "$d/best.pt" ] && [ -f "$d/train.log" ] && [ "$(grep -c '^epoch' "$d/train.log")" -ge 20 ]; then
        echo "clim already trained"
    else
        CUDA_VISIBLE_DEVICES=$GPU python3 scripts/train.py --config "$CFG" --fold dayval --output_dir "$out" --epochs 20 --seed 0
    fi
    for r in $REGIONS; do
        [ -f "$d/eval_test_trim10_$r/v/pred_v.npy" ] && { echo "clim $r already evaluated"; continue; }
        CUDA_VISIBLE_DEVICES=$GPU python3 scripts/evaluate.py --config "$CFG" --fold dayval --split test \
            --output_dir "$out" --processed_dir "$P/data/$r" --edge_pixels 10
    done
}

case "${1:-}" in
    run)
        cd "$here"
        source "$VENV/bin/activate"
        export PYTHONPATH="$here/src"          # this branch's raid package, not the one installed from dev
        echo "=== $(date '+%F %T') queue 13reg clim on GPU $GPU, code $(git -C "$here" rev-parse --short HEAD) in $here"
        run
        echo "=== $(date '+%F %T') queue 13reg clim done"
        ;;
    "")
        if screen -ls | grep -q "\.raid_clim[[:space:]]"; then
            echo "screen raid_clim already exists, not starting it again"; exit 0
        fi
        screen -dmS raid_clim bash -c "GPU=$GPU bash '$here/scripts/queues/queue_20261202_13reg_clim.sh' run 2>&1 | tee -a '$O/queue_20261202_13reg_clim.log'"
        echo "started screen raid_clim on GPU $GPU (log $O/queue_20261202_13reg_clim.log)"
        ;;
    *)
        echo "usage: [GPU=0|1] $0 [run]" >&2
        exit 1
        ;;
esac
