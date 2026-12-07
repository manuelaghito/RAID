import time
from datetime import date as _date, timedelta
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, Dataset, DataLoader

from .file_utils import daily_filename


def load_npy(path, tries=6):
    ## np.load that rides out short GPFS hiccups ("Stale file handle" and the like, seen 2026-11-30 18:09, which
    ## killed both training runs at once): retry for up to ~1 min before giving up
    for k in range(tries):
        try:
            return np.load(path)
        except OSError:
            if k == tries - 1:
                raise
            time.sleep(2 ** k)


## work on both numpy arrays and torch tensors
def normalize(arr, mean, std):
    return (arr - mean) / std


def denormalize(arr, mean, std):
    return arr * std + mean



def trim_edges(mask, n):
    """Copy of a 2-D sea mask with a frame of n cells along every grid edge set to False/0.

    Used to keep the 160m model's open-boundary zone out of the loss; n = 0 returns an unchanged copy.
    """
    mask = mask.clone() if isinstance(mask, torch.Tensor) else mask.copy()
    if n > 0:
        mask[:n, :] = 0
        mask[-n:, :] = 0
        mask[:, :n] = 0
        mask[:, -n:] = 0
    return mask


def processed_dirs(cfg):
    """data.processed_dir as a list of Paths: one folder per region (a plain string = one region).

    The first region is the home region: validation (which picks best.pt) and, by default, evaluation use it.
    """
    d = cfg.data.processed_dir
    return [Path(x) for x in ([d] if isinstance(d, (str, Path)) else d)]


def val_processed_dirs(cfg):
    """data.val_processed_dir: regions used ONLY for validation (picks best.pt), as a list of Paths; [] if unset.

    Validating on held-out regions lets training use every non-test year of the training regions (a fold with
    the same train and val years, e.g. split.folds.regionval); without it, validation is the first region's
    val years.
    """
    d = getattr(cfg.data, "val_processed_dir", None)
    if d is None:
        return []
    return [Path(x) for x in ([d] if isinstance(d, (str, Path)) else d)]


def target_dir_name(cfg):
    """data.target_dir: folder under each processed_dir holding the 160m targets (default "160m").

    e.g. "160m_adj" (scripts/make_target_adj.py): the 160m target with the day's large-scale mismatch to the
    800m input removed, so the loss is not driven by eddies the input cannot know about.
    """
    return getattr(cfg.data, "target_dir", None) or "160m"


def loss_mask_name(cfg):
    """data.loss_mask: folder under each processed_dir restricting the training AND validation loss (None = all sea).

    <folder>/static.npy        one 2-D 0/1 mask for every day (e.g. only fjords/sounds), or
    <folder>/YYYYMMDD_mask.npy one 0/1 mask per day (e.g. only cell-days where 800m and 160m agree at large scale);
    either may also hold weights in 0..1 (masked_mse is the weighted mean). Written by scripts/make_loss_masks.py. Combined with the sea mask and edge trimming; inputs are not affected.
    """
    return getattr(cfg.data, "loss_mask", None)


def select_days(dates, cfg, role):
    """Keep the dates of one role ("train" / "val") under a day-of-month split; unchanged without one or role None.

    split.val_days_of_month (set by apply_fold from the fold): those days of every month validate; training
    drops them and every day within split.gap_days calendar days of one (e.g. days 1-5 with gap 1: training also
    loses day 6 and the last day of each month). Test/evaluation (role None) is never filtered.
    """
    dom = getattr(getattr(cfg, "split", None), "val_days_of_month", None)
    if not dom or role is None:
        return dates
    dom, gap = set(dom), getattr(cfg.split, "gap_days", 0) or 0
    day = lambda d: _date(int(d[:4]), int(d[4:6]), int(d[6:]))
    if role == "val":
        return [d for d in dates if day(d).day in dom]
    if role != "train":
        raise ValueError(f"role {role!r}")
    return [d for d in dates
            if not any((day(d) + timedelta(days=k)).day in dom for k in range(-gap, gap + 1))]


def day_split(cfg):
    return bool(getattr(getattr(cfg, "split", None), "val_days_of_month", None))


def build_dataloaders(cfg):
    ## normalisation stats come from this fold's training years only; val reuses them
    ## no val years (--fold full) -> val_loader is None
    ## train.edge_pixels (default 0) drops that many cells along each grid edge from the TRAINING loss.
    ## train.val_edge_pixels (default 0) does the same for the VALIDATION loss, which picks best.pt;
    ## kept separate so runs with different edge_pixels still choose their checkpoint on the same cells
    ## several regions (data.processed_dir a list): training draws from all of them, with the same years in
    ## every region, and one set of stats pooled over all their training sea cells (variables and static
    ## fields alike, so e.g. a depth means the same input everywhere); validation uses the first region only
    edge_pixels = getattr(cfg.train, "edge_pixels", 0)
    val_edge_pixels = getattr(cfg.train, "val_edge_pixels", 0)
    patch_size = getattr(cfg.train, "patch_size", None)
    ## random crops drawn per day and epoch (per region): an epoch is days x crops_per_day samples
    crops_per_day = getattr(cfg.train, "crops_per_day", 20)
    roots = processed_dirs(cfg)
    val_roots = val_processed_dirs(cfg)
    if val_roots and day_split(cfg):
        raise ValueError("use either data.val_processed_dir or a day-of-month split (val_days_of_month), not both")
    if set(val_roots) & set(roots):
        raise ValueError(f"regions {set(val_roots) & set(roots)} in both data.processed_dir and data.val_processed_dir")
    ## train.init_from (fine-tuning): the parent run's normalisation, variables and static fields alike, so the
    ## inputs mean exactly what they meant to the parent model; saved again in this run's norm_stats.npz
    parent = getattr(cfg.train, "init_from", None)
    if parent:
        f = Path(parent) / "norm_stats.npz"
        stats = load_stats(f, dict.fromkeys(cfg.data.input_vars + cfg.data.target_vars))
        ## None for a one-region parent: static fields standardised over their own region, as the parent did
        static_stats = load_static_stats(f, cfg.data.static_inputs)
        parts = [DownscalingDataset(cfg=cfg, years=cfg.split.train.years, patch_size=patch_size,
                                    crops_per_day=crops_per_day, stats=stats,
                                    edge_pixels=edge_pixels, root=root, static_stats=static_stats, role="train")
                 for root in roots]
        train_dataset = parts[0] if len(parts) == 1 else ConcatDataset(parts)
        print("regions (train): " + ", ".join(f"{r} {len(p.dates)} days" for r, p in zip(roots, parts))
              + f"; normalisation of {parent}")
    elif len(roots) == 1 and not val_roots:
        train_dataset = DownscalingDataset(cfg=cfg, years=cfg.split.train.years, patch_size=patch_size,
                                           crops_per_day=crops_per_day, edge_pixels=edge_pixels, role="train")
        stats, static_stats = train_dataset.stats, None
    else:
        iv, tv = cfg.data.input_vars, cfg.data.target_vars
        regions = []
        for root in roots:
            dates = select_days(find_dates(root / "800m_on_160m_grid", root / target_dir_name(cfg), iv, tv,
                                           cfg.split.train.years), cfg, "train")
            if not dates:
                raise RuntimeError(f"no preprocessed samples in {root} for years {cfg.split.train.years}")
            sea = torch.from_numpy(np.load(root / "static" / "land_mask.npy").astype(bool))
            regions.append((dates, root / "800m_on_160m_grid", root / target_dir_name(cfg), sea))
        stats = compute_stats_pooled(regions, iv, tv)
        static_stats = compute_static_stats(roots, cfg.data.static_inputs)
        parts = [DownscalingDataset(cfg=cfg, years=cfg.split.train.years, patch_size=patch_size,
                                    crops_per_day=crops_per_day, stats=stats,
                                    edge_pixels=edge_pixels, root=root, static_stats=static_stats, role="train")
                 for root in roots]
        train_dataset = ConcatDataset(parts)
        print("regions (train): " + ", ".join(f"{r} {len(p.dates)} days" for r, p in zip(roots, parts))
              + f"; val on {', '.join(map(str, val_regions(cfg, roots, val_roots)))}")

    ## train.seed fixes the shuffle order and, through the per-worker seeds drawn from this
    ## generator, the random crops; None leaves both random
    seed = getattr(cfg.train, "seed", None)
    generator = torch.Generator().manual_seed(seed) if seed is not None else None

    out = Path(cfg.output_dir); out.mkdir(parents=True, exist_ok=True)
    ## static_<name>_mean/std only for several regions; a single-region run standardises its static fields
    ## over its own sea cells, as before
    np.savez(out / "norm_stats.npz",
             **{f"{v}_mean": m for v, (m, s) in stats.items()},
             **{f"{v}_std":  s for v, (m, s) in stats.items()},
             **{f"static_{n}_mean": m for n, (m, s) in (static_stats or {}).items()},
             **{f"static_{n}_std":  s for n, (m, s) in (static_stats or {}).items()})

    train_loader = DataLoader(train_dataset, batch_size=cfg.train.batch_size, shuffle=True,
                              num_workers=cfg.train.num_workers, pin_memory=True, generator=generator)
    if not cfg.split.val.years:
        return train_loader, None
    ## validate on the full grid (deterministic, comparable across epochs); full grids only fit batch 1.
    ## data.val_processed_dir: held-out validation regions (with the training regions' stats), else the first
    ## region; train.val_day_stride (default 1) keeps every n-th validation day to bound the cost
    stride = getattr(cfg.train, "val_day_stride", 1)
    vparts = []
    for root in val_regions(cfg, roots, val_roots):
        ds = DownscalingDataset(cfg=cfg, years=cfg.split.val.years, stats=stats,
                                edge_pixels=val_edge_pixels, root=root, static_stats=static_stats, role="val")
        ds.dates = ds.dates[::stride]
        vparts.append(ds)
    val_dataset = vparts[0] if len(vparts) == 1 else ConcatDataset(vparts)
    print("val: " + ", ".join(f"{p.root} {len(p.dates)} days" for p in vparts) + f" (every {stride}. day)")
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False,
                            num_workers=cfg.train.num_workers, pin_memory=True)

    return train_loader, val_loader


def val_regions(cfg, roots, val_roots):
    """Regions that validate: data.val_processed_dir if set; all training regions under a day-of-month split
    (train.val_all_regions, default true then); else the first region."""
    if val_roots:
        return val_roots
    return roots if getattr(cfg.train, "val_all_regions", day_split(cfg)) else roots[:1]


def compute_stats(dates, dir_800m, dir_160m, input_vars, target_vars, sea_mask):
    """Mean/std per variable over sea cells of the given (training) dates."""
    return compute_stats_pooled([(dates, dir_800m, dir_160m, sea_mask)], input_vars, target_vars)


def compute_stats_pooled(regions, input_vars, target_vars):
    """Mean/std per variable over the sea cells of all regions' (training) dates, pooled cell by cell.

    regions: list of (dates, dir_800m, dir_160m, sea_mask); one region gives exactly compute_stats.
    """
    stats = {}
    for v in dict.fromkeys(input_vars + target_vars):          # unique, ordered
        n, s, ss = 0, 0.0, 0.0
        for dates, dir_800m, dir_160m, sea_mask in regions:
            sea = sea_mask.numpy()
            d = dir_160m if v in target_vars else dir_800m
            for date in dates:
                a = np.load(d / daily_filename(v, date))[sea].astype(np.float64)
                a = a[np.isfinite(a)]
                n += a.size; s += a.sum(); ss += (a * a).sum()
        mean = s / n
        stats[v] = (mean, float(np.sqrt(ss / n - mean ** 2)))
    return stats


def _static_raw(static_dir, name):
    arr = np.load(static_dir / f"{name}.npy").astype(np.float32)
    ## distance_to_coast is log1p'd first: the error changes over the first few km, but
    ## distances reach ~100 km, so plain standardising would squash the coastal range
    return np.log1p(arr) if name == "distance_to_coast" else arr


def load_stats(path, names):
    """Per-variable (mean, std) saved by a run in norm_stats.npz."""
    s = np.load(path)
    return {v: (float(s[f"{v}_mean"]), float(s[f"{v}_std"])) for v in names}


def load_static_stats(path, names):
    """Pooled static-field stats saved by a multi-region run in norm_stats.npz; None if it has none (one region)."""
    s = np.load(path)
    names = [n for n in names if n != "land_mask"]
    if not all(f"static_{n}_mean" in s for n in names):
        return None
    return {n: (float(s[f"static_{n}_mean"]), float(s[f"static_{n}_std"])) for n in names}


def compute_static_stats(roots, names):
    """Mean/std of each static field (except land_mask) over the sea cells of all regions together."""
    out = {}
    for name in names:
        if name == "land_mask":
            continue
        vals = []
        for root in roots:
            sea = np.load(root / "static" / "land_mask.npy").astype(bool)
            vals.append(_static_raw(root / "static", name)[sea].astype(np.float64))
        a = np.concatenate(vals)
        out[name] = (float(a.mean()), float(a.std()))
    return out


def find_dates(dir_800m, dir_160m, input_vars, target_vars, years):
    ## dates of the given years for which every input and target file exists
    years = {str(y) for y in years}
    dates = []
    for path in sorted(dir_800m.glob(daily_filename(input_vars[0], "[0-9]" * 8))):
        date = path.name[:8]
        if date[:4] not in years:
            continue
        if all((dir_800m / daily_filename(v, date)).exists() for v in input_vars) and all(
            (dir_160m / daily_filename(v, date)).exists() for v in target_vars
        ):
            dates.append(date)
    return dates


class DownscalingDataset(Dataset):
    """Reads the preprocessed .npy files written by scripts/preprocess.py.

    x: (len(input_vars) + len(static_inputs), H, W)  normalised 800m-on-160m inputs + static fields
    y: (len(target_vars), H, W)                       normalised 160m targets
    mask: (1, H, W)                                  1 = sea, 0 = land, for masked_mse
                                                     (x data.loss_mask if set, see loss_mask_name)
    Land cells are set to 0 in x and y. edge_pixels > 0 also sets a frame of that many cells
    along each grid edge to 0 in mask (inputs keep them); sea_mask itself is not trimmed.
    One region: root (default the first of data.processed_dir). static_stats {name: (mean, std)} standardises
    the static fields with given (pooled multi-region) stats; None = over this region's own sea cells.
    """

    def __init__(self, cfg, years, patch_size=None, crops_per_day=20, stats=None, edge_pixels=0,
                 root=None, static_stats=None, role=None):
        root = Path(root) if root is not None else processed_dirs(cfg)[0]
        self.root = root
        self.dir_800m = root / "800m_on_160m_grid"
        self.dir_160m = root / target_dir_name(cfg)
        static_dir = root / "static"
        self.patch_size = patch_size
        self.crops_per_day = crops_per_day

        self.input_vars = cfg.data.input_vars
        self.target_vars = cfg.data.target_vars

        ## role "train"/"val": the fold's day-of-month split (select_days); None (evaluation) = every day of the years
        self.dates = select_days(self._find_dates(years), cfg, role)
        if not self.dates:
            raise RuntimeError(f"no preprocessed samples in {root} for years {years} ({role or 'all days'})")

        self.sea_mask = torch.from_numpy(np.load(static_dir / "land_mask.npy").astype(bool))
        self.loss_mask = trim_edges(self.sea_mask, edge_pixels)[None].float()
        ## optional extra loss mask (data.loss_mask): fixed -> folded into loss_mask now, per day -> in __getitem__
        self.mask_dir = None
        name = loss_mask_name(cfg)
        if name:
            d = root / name
            if (d / "static.npy").exists():
                self.loss_mask = self.loss_mask * torch.from_numpy(np.load(d / "static.npy").astype(np.float32))[None]
            else:
                missing = [x for x in self.dates if not (d / f"{x}_mask.npy").exists()]
                if missing:
                    raise FileNotFoundError(f"loss mask {d}: no static.npy and {len(missing)} days without "
                                            f"YYYYMMDD_mask.npy (first {missing[0]})")
                self.mask_dir = d

        if stats is None:      # training set: compute from its own dates
            stats = compute_stats(self.dates, self.dir_800m, self.dir_160m,
                                  self.input_vars, self.target_vars, self.sea_mask)
        self.stats = stats
        self.mean = {v: m for v, (m, s) in stats.items()}
        self.std  = {v: s for v, (m, s) in stats.items()}

        self.static = self._load_static(static_dir, cfg.data.static_inputs, static_stats)


    def __len__(self):
        return len(self.dates) * (self.crops_per_day if self.patch_size else 1)


    def __getitem__(self, idx):
        date = self.dates[idx % len(self.dates)]

        x = np.stack([self._load(self.dir_800m, v, date) for v in self.input_vars])
        y = np.stack([self._load(self.dir_160m, v, date) for v in self.target_vars])

        x = torch.cat([torch.from_numpy(x), self.static])
        y = torch.from_numpy(y)
        mask = self.loss_mask
        if self.mask_dir is not None:
            mask = mask * torch.from_numpy(load_npy(self.mask_dir / f"{date}_mask.npy").astype(np.float32))[None]

        if self.patch_size is not None:
            p = self.patch_size
            _, H, W = y.shape
            r = torch.randint(0, H - p + 1, (1,)).item()
            c = torch.randint(0, W - p + 1, (1,)).item()
            x = x[:, r:r + p, c:c + p]
            y = y[:, r:r + p, c:c + p]
            mask = mask[:, r:r + p, c:c + p]

        return x, y, mask

    def _load(self, data_dir, var, date):
        arr = normalize(load_npy(data_dir / daily_filename(var, date)), self.mean[var], self.std[var])
        return np.nan_to_num(arr, nan=0.0).astype(np.float32)

    def _find_dates(self, years):
        return find_dates(self.dir_800m, self.dir_160m, self.input_vars, self.target_vars, years)

    def _load_static(self, static_dir, names, static_stats=None):
        ## land_mask is used as 0/1; other static fields are standardised over sea cells:
        ## this region's own, or with the given (multi-region) static_stats
        sea = self.sea_mask.numpy()
        fields = []
        for name in names:
            arr = _static_raw(static_dir, name)
            if name != "land_mask":
                if static_stats is not None:
                    m, s = static_stats[name]
                    arr = ((arr - m) / s).astype(np.float32)
                else:
                    arr = (arr - arr[sea].mean()) / arr[sea].std()
                arr[~sea] = 0.0
            fields.append(arr)
        if not fields:
            return torch.empty(0, *self.sea_mask.shape)
        return torch.from_numpy(np.stack(fields))
