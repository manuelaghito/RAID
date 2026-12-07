## loss masks that keep only where the 800m input can explain the 160m target, for data.loss_mask.
## Per day, with e = t - b (160m target minus 800m on the 160m grid), S = sea-only Gaussian (sigma cells):
##   L = S(e)          large-scale mismatch;   Lbar = its per-cell mean over --fit_years (predictable, kept)
##   U = L - Lbar      the wandering, unpredictable large-scale mismatch (eddies drifting apart)
##   s = e - L         small-scale difference: the detail downscaling should add
## several --vars (u v) are taken together as a vector: U2 = sum over vars of U^2, s2 = sum of s^2.
##   <out>_fixed/static.npy      (A) cells where, averaged over the fit years, mean s2 >= mean U2:
##                               small-scale detail is at least half of the error (fjords, sounds, skerries)
##   <out>_daily/YYYYMMDD_mask.npy (B) cell-days where U2 <= S(s2): on that day the two models agree at the
##                               large scale at least as well as the local small-scale difference; every day,
##                               including test days (used for scoring only there)
##   <out>_weight/YYYYMMDD_mask.npy (B soft) weight S(s2) / (S(s2) + U2) in 0..1 instead of a 0/1 cut:
##                               the share of that cell-day's error that is small-scale (0.5 = the B threshold)
## masks 0/1 uint8, weights float16, land 0. Prints the share of sea cells / cell-days kept. No GPU.
## usage:
#python3 scripts/make_loss_masks.py --processed_dir /data/prosjekt/15915_RAID/data/processed --vars u v
import argparse
import os
import subprocess
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import ndimage

from raid.data.file_utils import daily_filename

G = {}


def init(root, sea, sigma, vars_, daily_dir, weight_dir):
    G.update(root=root, sea=sea, sigma=sigma, vars=vars_, daily_dir=daily_dir, weight_dir=weight_dir,
             wsum=np.maximum(ndimage.gaussian_filter(sea.astype(np.float64), sigma, mode="constant"), 1e-12))


def smooth(f):
    num = ndimage.gaussian_filter(np.where(G["sea"], np.nan_to_num(f), 0.0), G["sigma"], mode="constant")
    return num / G["wsum"]


def split(date):
    ## {var: (L, s)} on sea cells (land 0)
    out = {}
    for v in G["vars"]:
        t = np.load(G["root"] / "160m" / daily_filename(v, date)).astype(np.float64)
        b = np.load(G["root"] / "800m_on_160m_grid" / daily_filename(v, date)).astype(np.float64)
        e = np.where(G["sea"], t - b, 0.0)
        L = smooth(e)
        out[v] = (np.where(G["sea"], L, 0.0), np.where(G["sea"], e - L, 0.0))
    return out


def accumulate(dates):
    ## sums over a block of days for the fit-year statistics: L, L^2 and s^2 per var (one result per block,
    ## so only a few full-grid arrays travel back from the workers)
    tot = None
    for date in dates:
        a = {v: np.stack([L, L ** 2, s ** 2]) for v, (L, s) in split(date).items()}
        tot = a if tot is None else {v: tot[v] + a[v] for v in a}
    return tot


def daily(date):
    if "lbar" not in G:                                   # read once per worker
        G["lbar"] = {v: np.load(G["daily_dir"] / f"Lbar_{v}.npy").astype(np.float64) for v in G["vars"]}
    parts = split(date)
    U2 = sum((L - G["lbar"][v]) ** 2 for v, (L, s) in parts.items())
    s2 = smooth(sum(s ** 2 for L, s in parts.values()))
    keep = G["sea"] & (U2 <= s2)
    weight = np.where(G["sea"], s2 / np.maximum(s2 + U2, 1e-20), 0.0)
    for d, a in ((G["daily_dir"], keep.astype(np.uint8)), (G["weight_dir"], weight.astype(np.float16))):
        path = d / f"{date}_mask.npy"
        tmp = path.with_name(path.name + ".tmp.npy")
        np.save(tmp, a)
        os.replace(tmp, path)
    return date, (int(keep.sum()), float(weight.sum()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed_dir", type=Path, required=True)
    parser.add_argument("--vars", nargs="+", default=["u", "v"])
    parser.add_argument("--sigma", type=float, default=10, help="smoothing scale in 160m cells (10 = 1.6 km)")
    parser.add_argument("--fit_years", type=int, nargs="+", default=[2023, 2024, 2025])
    parser.add_argument("--out", default=None, help="folder prefix (default loss_mask_<vars>)")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    root = args.processed_dir
    prefix = args.out or "loss_mask_" + "".join(args.vars)
    fixed_dir, daily_dir, weight_dir = (root / f"{prefix}_{k}" for k in ("fixed", "daily", "weight"))
    for d in (fixed_dir, daily_dir, weight_dir):
        d.mkdir(exist_ok=True)
    sea = np.load(root / "static" / "land_mask.npy").astype(bool)
    days = sorted(p.name[:8] for p in (root / "160m").glob(daily_filename(args.vars[0], "[0-9]" * 8))
                  if all((root / sub / daily_filename(v, p.name[:8])).exists()
                         for v in args.vars for sub in ("160m", "800m_on_160m_grid")))
    fit = [d for d in days if int(d[:4]) in args.fit_years]
    init(root, sea, args.sigma, args.vars, daily_dir, weight_dir)

    with Pool(args.workers, initializer=init, initargs=(root, sea, args.sigma, args.vars, daily_dir, weight_dir)) as pool:
        tot = None
        for a in pool.imap_unordered(accumulate, [fit[i::args.workers * 2] for i in range(args.workers * 2)]):
            tot = a if tot is None else {v: tot[v] + a[v] for v in a}
    n = len(fit)
    lbar = {v: tot[v][0] / n for v in args.vars}
    for v in args.vars:
        np.save(daily_dir / f"Lbar_{v}.npy", lbar[v].astype(np.float32))
    U2_mean = sum(tot[v][1] / n - lbar[v] ** 2 for v in args.vars)       # mean (L - Lbar)^2 = mean L^2 - Lbar^2
    s2_mean = sum(tot[v][2] / n for v in args.vars)
    fixed = sea & (s2_mean >= U2_mean)
    np.save(fixed_dir / "static.npy", fixed.astype(np.uint8))
    print(f"(A) {fixed_dir}: {fixed.sum()} of {sea.sum()} sea cells ({fixed.sum() / sea.sum():.1%}), "
          f"fit {n} days {fit[0]}..{fit[-1]}")

    with Pool(args.workers, initializer=init, initargs=(root, sea, args.sigma, args.vars, daily_dir, weight_dir)) as pool:
        res = dict(pool.imap_unordered(daily, days, chunksize=8))
    kept = np.array([res[d][0] for d in days]) / sea.sum()
    wsum = np.array([res[d][1] for d in days]) / sea.sum()
    yrs = np.array([d[:4] for d in days])
    for y in sorted(set(yrs)):
        k, w = kept[yrs == y], wsum[yrs == y]
        print(f"(B) {y}: {len(k)} days, mask keeps {k.mean():.1%} of sea cell-days (daily {k.min():.0%}-{k.max():.0%}); "
              f"mean weight {w.mean():.2f}")
    print(f"(B) {daily_dir} and {weight_dir}: {len(days)} days")

    commit = subprocess.run(["git", "-C", str(Path(__file__).parent), "describe", "--always", "--dirty"],
                            capture_output=True, text=True).stdout.strip()
    for d in (fixed_dir, daily_dir, weight_dir):
        with open(d / "provenance.txt", "a") as f:
            f.write(f"=== {datetime.now():%Y-%m-%d %H:%M:%S}  scripts/make_loss_masks.py  git {commit}\n"
                    f"vars {args.vars} as a vector, sigma {args.sigma} cells, Lbar fit years {args.fit_years}; "
                    f"fixed: mean s2 >= mean (L-Lbar)2; daily: (L-Lbar)2 <= S(s2); weight: S(s2)/(S(s2)+(L-Lbar)2); from {root}\n")


if __name__ == "__main__":
    main()
