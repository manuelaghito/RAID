#!/usr/bin/env bash
## run queue of 2026-12-02 (b): per-region fine-tuning of the 13-region model. Each region starts from the parent's
## best.pt and keeps the parent's normalisation (train.py --init_from), then trains on that region alone:
## fold dayval (val = days 1-5 of each month of that region), lr 1e-4 cosine to 0, 6 epochs, 20 crops per day
## (as the A04-only runs), seed 0. Then test 2026 in that region, interior (trim10).
## One shared model that already knows the whole coast, specialised per region: compare with the parent (same
## region, eval_test_trim10_<region folder>) and on A04 with the A04-only specialist.
##   parent (PARENT=crops12, default): 20261201_agreeweight_13reg_crops/crops12_seed0, its config
##          PARENT=clim:               20261202_agreeweight_13reg_clim/clim_seed0 (when trained)
## results: <O>/u_v/20261202b_agreeweight_13reg_finetune/<PARENT>/<region>_seed0/u_v/dayval
##          (+ eval_test_trim10_<region folder>); a trained region is skipped, so after a crash just start again
##          (an unfinished region restarts from scratch: move its folder away first).
## ~1.5 h per region on a shared P100 (11 500 crops per epoch + 40 full-grid val days), 13 regions ~20 h on one GPU;
## A04 first, to compare with the specialist early. Waits for the parent (training and its test evaluation) first.
##
## usage (uses this worktree's code and the repo venv):
##   GPU=1 bash scripts/queues/queue_20261202b_13reg_finetune.sh                  # detached screen raid_ft_<PARENT>
##   GPU=1 REGIONS="A04 A12" bash scripts/queues/queue_20261202b_13reg_finetune.sh  # only these regions
##   GPU=1 bash scripts/queues/queue_20261202b_13reg_finetune.sh run              # in the foreground
## log: <O>/queue_20261202b_13reg_finetune_<PARENT>.log
set -euo pipefail

here="$(cd "$(dirname "$0")/../.." && pwd)"
VENV=${VENV:-/gpfs/gpfs0/osea/manuel/RAID/.venv}
O=${O:-/data/prosjekt/15915_RAID/train/step1B}
P=${P:-/data/prosjekt/15915_RAID}
GPU=${GPU:-1}
PARENT=${PARENT:-crops12}
REGIONS=${REGIONS:-"A04 A01 A02 A03 A05 A06 A07 A08 A09 A10 A11 A12 A13"}
case "$PARENT" in
    crops12) CFG=configs/step1b_unet_uv_maskweight_13reg_crops12.yaml
             PRUN="$O/u_v/20261201_agreeweight_13reg_crops/crops12_seed0/u_v/dayval" ;;
    clim)    CFG=configs/step1b_unet_uv_maskweight_13reg_crops12_clim.yaml
             PRUN="$O/u_v/20261202_agreeweight_13reg_clim/clim_seed0/u_v/dayval" ;;
    *)       echo "PARENT must be crops12 or clim" >&2; exit 1 ;;
esac
folder() { [ "$1" = A04 ] && echo processed || echo "processed_$1"; }

run() {
    ## wait for the parent: trained (best.pt, 20 epochs) and its own test evaluation done (last region), so the
    ## two never share the GPU; start this queue any time
    until [ -f "$PRUN/best.pt" ] && [ "$(grep -c '^epoch' "$PRUN/train.log" 2>/dev/null)" -ge 20 ] \
          && [ -f "$PRUN/eval_test_trim10_processed_A13/v/pred_v.npy" ]; do
        echo "$(date '+%F %T') waiting for the parent $PRUN (20 epochs + test evaluation)"
        sleep 600
    done
    local r f out d
    for r in $REGIONS; do
        f=$(folder "$r")
        out="$O/u_v/20261202b_agreeweight_13reg_finetune/$PARENT/${r}_seed0"
        d="$out/u_v/dayval"
        if [ -f "$d/best.pt" ] && [ -f "$d/train.log" ] && [ "$(grep -c '^epoch' "$d/train.log")" -ge 6 ]; then
            echo "$r already fine-tuned"
        else
            CUDA_VISIBLE_DEVICES=$GPU python3 scripts/train.py --config "$CFG" --fold dayval --init_from "$PRUN" \
                --processed_dir "$P/data/$f" --lr 1e-4 --epochs 6 --crops_per_day 20 --seed 0 --output_dir "$out"
        fi
        if [ -f "$d/eval_test_trim10_$f/v/pred_v.npy" ]; then
            echo "$r already evaluated"
        else
            CUDA_VISIBLE_DEVICES=$GPU python3 scripts/evaluate.py --config "$CFG" --fold dayval --split test \
                --run_dir "$d" --processed_dir "$P/data/$f" --edge_pixels 10
        fi
    done
}

case "${1:-}" in
    run)
        cd "$here"
        source "$VENV/bin/activate"
        export PYTHONPATH="$here/src"          # this branch's raid package, not the one installed from dev
        echo "=== $(date '+%F %T') queue 13reg fine-tune from $PARENT on GPU $GPU, regions $REGIONS, code $(git -C "$here" rev-parse --short HEAD) in $here"
        run
        echo "=== $(date '+%F %T') queue 13reg fine-tune from $PARENT done"
        ;;
    "")
        s="raid_ft_$PARENT"
        if screen -ls | grep -q "\.$s[[:space:]]"; then
            echo "screen $s already exists, not starting it again"; exit 0
        fi
        screen -dmS "$s" bash -c "GPU=$GPU PARENT=$PARENT REGIONS='$REGIONS' bash '$here/scripts/queues/queue_20261202b_13reg_finetune.sh' run 2>&1 | tee -a '$O/queue_20261202b_13reg_finetune_$PARENT.log'"
        echo "started screen $s on GPU $GPU (log $O/queue_20261202b_13reg_finetune_$PARENT.log)"
        ;;
    *)
        echo "usage: [GPU=0|1] [PARENT=crops12|clim] [REGIONS=\"A04 ...\"] $0 [run]" >&2
        exit 1
        ;;
esac
