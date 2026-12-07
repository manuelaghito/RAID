## RMSE skill of saved predictions (evaluate.py output) restricted to a mask, e.g. only the fjords and sounds.
## Reads <eval_dir>/<var>/pred_<var>.npy (or <eval_dir>/pred_<var>.npy) and dates.npy, the target and the bicubic
## baseline from --processed_dir; no GPU. Every eval dir must cover the same dates. Masks (--masks) are folders
## under --processed_dir as written by scripts/make_loss_masks.py (static.npy, or YYYYMMDD_mask.npy per day,
## 0/1 or weights); "all" = every sea cell. Cell-days are pooled: RMSE = sqrt(sum w e^2 / sum w), all days together.
## Also the vector error of u and v together when both are given.
## usage:
#python3 scripts/score_masked.py --processed_dir /data/prosjekt/15915_RAID/data/processed --edge_pixels 10 \
#    --masks all loss_mask_uv_fixed loss_mask_uv_daily --eval_dirs a04=<run>/ensemble/eval_test_trim10 adj=<run2>/ensemble/eval_test_trim10_target160m
import argparse
import csv
from pathlib import Path

import numpy as np

from raid.data.dataset import trim_edges
from raid.data.file_utils import daily_filename


def pred_path(d, var):
    return d / var / f"pred_{var}.npy" if (d / var).is_dir() else d / f"pred_{var}.npy"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed_dir", type=Path, required=True)
    parser.add_argument("--eval_dirs", nargs="+", required=True, help="name=path (or just path)")
    parser.add_argument("--vars", nargs="+", default=["u", "v"])
    parser.add_argument("--target_dir", default="160m")
    parser.add_argument("--masks", nargs="+", default=["all"])
    parser.add_argument("--edge_pixels", type=int, default=0, help="also leave out this frame (as evaluate.py)")
    parser.add_argument("--csv", type=Path, default=None)
    args = parser.parse_args()

    root = args.processed_dir
    runs = {}
    for e in args.eval_dirs:
        name, _, path = e.rpartition("=")
        runs[name or path] = Path(path)
    ref = next(iter(runs.values()))
    dates = [str(d) for d in np.load(pred_path(ref, args.vars[0]).parent / "dates.npy")]
    for name, d in runs.items():
        other = [str(x) for x in np.load(pred_path(d, args.vars[0]).parent / "dates.npy")]
        if other != dates:
            raise ValueError(f"{name}: dates differ from {ref}")
    preds = {n: {v: np.load(pred_path(d, v), mmap_mode="r") for v in args.vars} for n, d in runs.items()}
    sea = trim_edges(np.load(root / "static" / "land_mask.npy").astype(bool), args.edge_pixels)

    def mask_of(m, date):
        if m == "all":
            return sea.astype(np.float64)
        d = root / m
        f = d / "static.npy" if (d / "static.npy").exists() else d / f"{date}_mask.npy"
        return np.where(sea, np.load(f).astype(np.float64), 0.0)

    ## sums: [mask][run or 'baseline'][var or 'vec'] -> sum w e^2 ; wsum[mask]
    keys = list(runs) + ["baseline"]
    comps = args.vars + (["vec"] if len(args.vars) > 1 else [])
    sq = {m: {k: dict.fromkeys(comps, 0.0) for k in keys} for m in args.masks}
    wsum = dict.fromkeys(args.masks, 0.0)
    for i, date in enumerate(dates):
        t = {v: np.load(root / args.target_dir / daily_filename(v, date)).astype(np.float64) for v in args.vars}
        b = {v: np.load(root / "800m_on_160m_grid" / daily_filename(v, date)).astype(np.float64) for v in args.vars}
        err = {"baseline": {v: np.nan_to_num(b[v] - t[v]) ** 2 for v in args.vars}}
        for n in runs:
            err[n] = {v: np.nan_to_num(np.asarray(preds[n][v][i], np.float64) - t[v]) ** 2 for v in args.vars}
        for m in args.masks:
            w = mask_of(m, date)
            wsum[m] += w.sum()
            for k in keys:
                for v in args.vars:
                    sq[m][k][v] += (w * err[k][v]).sum()
                if "vec" in comps:
                    sq[m][k]["vec"] += (w * sum(err[k][v] for v in args.vars)).sum()

    rows = []
    print(f"{len(dates)} days {dates[0]}..{dates[-1]}, target {args.target_dir}, edge {args.edge_pixels}, "
          f"data {root}")
    for m in args.masks:
        share = wsum[m] / (sea.sum() * len(dates))
        print(f"\n== mask {m}: {share:.1%} of the scored sea cell-days (weighted)")
        print(f"  {'run':<22}" + "".join(f"{c:>18}" for c in comps))
        base = {c: np.sqrt(sq[m]["baseline"][c] / wsum[m]) for c in comps}
        print(f"  {'baseline RMSE':<22}" + "".join(f"{base[c]:>18.4f}" for c in comps))
        for n in runs:
            cells = []
            for c in comps:
                r = np.sqrt(sq[m][n][c] / wsum[m])
                cells.append(f"{r:.4f} ({1 - r / base[c]:+.1%})")
                rows.append(dict(mask=m, run=n, comp=c, rmse=r, rmse_baseline=base[c], skill=1 - r / base[c],
                                 share=share))
            print(f"  {n:<22}" + "".join(f"{x:>18}" for x in cells))
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\nwritten {args.csv}")


if __name__ == "__main__":
    main()
