"""Make a processed_dir that is a copy of another one with a different bathymetry, for testing trained
models on a bathymetry they were not trained with (e.g. the unfiltered hraw of the NorFjords grid file).

Everything except static/bathymetry.npy is symlinked to the source processed_dir. The new depth is clipped
to the source's minimum sea depth (so it stays inside the trained range at the shallow end); land cells keep
the source bathymetry. Models evaluated on it still standardize with their own training stats.

    python3 scripts/swap_bathymetry.py --processed_dir /data/prosjekt/15915_RAID/data/processed \
        --grid_file /data/osea/jonal/A01-13_Gridfiles/norfjords_160m_grid.nc_A04 --var hraw --level 1 \
        --out /data/prosjekt/15915_RAID/data/processed_A04_hraw1
    python3 scripts/evaluate.py --config <run config> --fold val2024 --split test --edge_pixels 10 \
        --processed_dir /data/prosjekt/15915_RAID/data/processed_A04_hraw1
"""
import argparse
import os
from pathlib import Path

import numpy as np
import xarray as xr


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--processed_dir", required=True, help="source processed_dir (the one the models were trained on)")
    ap.add_argument("--grid_file", required=True, help="netCDF grid file with the new bathymetry on the same rho grid")
    ap.add_argument("--var", default="hraw")
    ap.add_argument("--level", type=int, default=None, help="index along the first dim if the variable has one (hraw: 'bath')")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    src, out = Path(args.processed_dir).resolve(), Path(args.out)
    h0 = np.load(src / "static" / "bathymetry.npy")
    sea = np.load(src / "static" / "land_mask.npy").astype(bool)
    with xr.open_dataset(args.grid_file) as ds:
        da = ds[args.var]
        if args.level is not None:
            da = da.isel({da.dims[0]: args.level})
        h1 = da.values.astype(h0.dtype)
    if h1.shape != h0.shape:
        raise ValueError(f"{args.var} has shape {h1.shape}, processed bathymetry has {h0.shape}")
    hmin = float(h0[sea].min())
    new = np.where(sea, np.maximum(h1, hmin), h0).astype(h0.dtype)

    (out / "static").mkdir(parents=True, exist_ok=True)
    rel = lambda p, frm: os.path.relpath(p, frm.resolve())
    for d in sorted(src.iterdir()):
        if d.name != "static" and not (out / d.name).exists():
            (out / d.name).symlink_to(rel(d, out))
    for f in sorted((src / "static").iterdir()):
        if f.name != "bathymetry.npy" and not (out / "static" / f.name).exists():
            (out / "static" / f.name).symlink_to(rel(f, out / "static"))
    np.save(out / "static" / "bathymetry.npy", new)
    d = (new - h0)[sea]
    msg = (f"{src.name} with static/bathymetry.npy replaced by {args.var}"
           f"{'' if args.level is None else f'[{args.level}]'} from {args.grid_file},\nclipped to >= {hmin:g} m on sea "
           f"(the source minimum); land keeps the source bathymetry. Everything else is symlinked to {src}.\n"
           f"Difference to the source on sea: mean {d.mean():+.1f} m, RMS {np.sqrt((d ** 2).mean()):.1f} m, "
           f"|diff| > 30 m on {(np.abs(d) > 30).mean():.1%} of sea cells.\n")
    (out / "README.txt").write_text(msg)
    print(msg, end="")


if __name__ == "__main__":
    main()
