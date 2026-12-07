"""Per-cell climatology of the 160 m currents as static inputs: <processed_dir>/static/clim_<name>.npy

Lets one model for a fixed set of regions know what 160 m usually looks like at each cell (where the current
usually goes, how 160 m usually differs from the 800 m input), instead of averaging the regions together.
Means over the TRAINING days of the given config and fold only (e.g. fold dayval: 2023-2025 minus days 1-5 of
each month +- gap), so neither validation days nor the test years leak into the inputs.

    clim_u160, clim_v160   mean 160 m u, v (m/s)
    clim_speed160          mean 160 m speed
    clim_speedstd160       day-to-day standard deviation of the 160 m speed
    clim_du, clim_dv       mean 160 m minus 800 m-on-160 m (the systematic correction)

float32, land 0; standardised over sea cells like the other static fields when used in data.static_inputs.
Writes provenance_clim.txt next to them. CPU only, one process per region.

    python3 scripts/make_climatology.py --config configs/step1b_unet_uv_maskweight_13reg.yaml --fold dayval
    python3 scripts/make_climatology.py ... --processed_dir /data/prosjekt/15915_RAID/data/processed   # one region
"""
import argparse
import os
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

from raid.config import apply_fold, dict_to_namespace
from raid.data.dataset import find_dates, load_npy, processed_dirs, select_days
from raid.data.file_utils import daily_filename

NAMES = ["clim_u160", "clim_v160", "clim_speed160", "clim_speedstd160", "clim_du", "clim_dv"]


def climatology(root, dates):
    d8, d16 = root / "800m_on_160m_grid", root / "160m"
    sea = np.load(root / "static" / "land_mask.npy").astype(bool)
    acc = {k: np.zeros(sea.shape) for k in ("u", "v", "s", "ss", "du", "dv")}
    for date in dates:
        u, v = (load_npy(d16 / daily_filename(x, date)).astype(np.float64) for x in "uv")
        bu, bv = (load_npy(d8 / daily_filename(x, date)).astype(np.float64) for x in "uv")
        s = np.hypot(u, v)
        for k, a in (("u", u), ("v", v), ("s", s), ("ss", s * s), ("du", u - bu), ("dv", v - bv)):
            acc[k] += np.nan_to_num(a)
    n = len(dates)
    m = {k: a / n for k, a in acc.items()}
    out = {"clim_u160": m["u"], "clim_v160": m["v"], "clim_speed160": m["s"],
           "clim_speedstd160": np.sqrt(np.maximum(m["ss"] - m["s"] ** 2, 0)), "clim_du": m["du"], "clim_dv": m["dv"]}
    return {k: np.where(sea, a, 0).astype(np.float32) for k, a in out.items()}, sea


def one(job):
    root, dates, note, overwrite = job
    static = root / "static"
    if not overwrite and all((static / f"{k}.npy").exists() for k in NAMES):
        return f"{root.name}: exists, skipped"
    fields, sea = climatology(root, dates)
    for k, a in fields.items():
        tmp = static / f"{k}.tmp.npy"
        np.save(tmp, a)
        os.replace(tmp, static / f"{k}.npy")       # atomic: a training run never reads a half-written file
    with open(static / "provenance_clim.txt", "a") as f:
        f.write(f"=== {datetime.now():%F %T}  scripts/make_climatology.py\n{note}; {len(dates)} days "
                f"{dates[0]}..{dates[-1]}; fields {NAMES}\n")
    return (f"{root.name}: {len(dates)} days, mean speed {fields['clim_speed160'][sea].mean():.3f} m/s, "
            f"mean |correction| {np.hypot(fields['clim_du'], fields['clim_dv'])[sea].mean():.3f} m/s")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--fold", required=True, help="training days of this fold are averaged")
    ap.add_argument("--processed_dir", nargs="+", help="only these regions (default: all of the config)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    raw = apply_fold(yaml.safe_load(open(args.config)), args.fold)
    cfg = dict_to_namespace(raw)
    ## /data/prosjekt is the project folder as seen from styx; elsewhere it may only exist under its gpfs path
    real = lambda p: p if p.exists() else Path(str(p).replace("/data/prosjekt/", "/gpfs/gpfs0/prosjekt/.prosjekt1/"))
    roots = [real(Path(p)) for p in (args.processed_dir or processed_dirs(cfg))]
    years = cfg.split.train.years
    sp = raw["split"]
    note = (f"config {args.config} fold {args.fold}: training days of years {list(years)}, "
            f"val_days_of_month {sp.get('val_days_of_month')} gap {sp.get('gap_days', 0)} excluded")
    jobs = []
    for root in roots:
        dates = find_dates(root / "800m_on_160m_grid", root / "160m", ["u", "v"], ["u", "v"], years)
        jobs.append((root, select_days(dates, cfg, "train"), note, args.overwrite))
    with Pool(min(args.workers, len(jobs))) as pool:
        for line in pool.imap_unordered(one, jobs):
            print(line, flush=True)


if __name__ == "__main__":
    main()
