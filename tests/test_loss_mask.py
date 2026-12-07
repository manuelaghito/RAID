## data.loss_mask (fixed or per-day mask/weights in the loss), scripts/make_loss_masks.py, scripts/score_masked.py
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy import ndimage

from raid.config import apply_fold, dict_to_namespace
from raid.data.dataset import DownscalingDataset
from raid.data.file_utils import daily_filename
from raid.losses import masked_mse

ROOT = Path(__file__).resolve().parents[1]
DATES = ["20231201", "20240301", "20240302", "20250301", "20260101", "20260102"]
H, W = 40, 48


def _data(root, rng):
    for sub in ("800m_on_160m_grid", "160m", "static", "m_fixed", "m_daily"):
        (root / sub).mkdir(parents=True)
    sea = np.ones((H, W), bool)
    sea[:4, :6] = False
    for d in DATES:
        for v in ("u", "v"):
            b = ndimage.gaussian_filter(rng.normal(size=(H, W)), 6)
            t = b + 0.1 * rng.normal(size=(H, W))
            for sub, a in (("800m_on_160m_grid", b), ("160m", t)):
                np.save(root / sub / daily_filename(v, d), np.where(sea, a, np.nan).astype(np.float32))
        np.save(root / "m_daily" / f"{d}_mask.npy", rng.uniform(0, 1, (H, W)).astype(np.float16))
    np.save(root / "m_fixed" / "static.npy", (np.arange(W)[None] < W // 2).repeat(H, 0).astype(np.uint8))
    np.save(root / "static" / "land_mask.npy", sea.astype(np.uint8))
    np.save(root / "static" / "bathymetry.npy", rng.uniform(10, 100, (H, W)).astype(np.float32))
    np.save(root / "static" / "distance_to_coast.npy", rng.uniform(0, 20, (H, W)).astype(np.float32))
    return sea


def _ds(tmp_path, mask, years=(2024,)):
    root = tmp_path / "p"
    if not root.exists():
        _data(root, np.random.default_rng(0))
    cfg = yaml.safe_load((ROOT / "configs" / "step1b_unet_uv.yaml").read_text())
    cfg["data"]["processed_dir"] = str(root)
    cfg["data"]["loss_mask"] = mask
    cfg["output_dir"] = str(tmp_path / "run")
    apply_fold(cfg, "val2024")
    c = dict_to_namespace(cfg)
    return DownscalingDataset(cfg=c, years=list(years), edge_pixels=2), root


def test_fixed_and_daily_masks(tmp_path):
    sea = _ds(tmp_path, None)[0].sea_mask.numpy()
    base = sea.copy()
    base[:2], base[-2:], base[:, :2], base[:, -2:] = 0, 0, 0, 0          # edge_pixels 2
    ds, root = _ds(tmp_path, "m_fixed")
    _, _, m = ds[0]
    np.testing.assert_array_equal(m[0].numpy(), base * np.load(root / "m_fixed" / "static.npy"))
    ds, root = _ds(tmp_path, "m_daily")
    for i, d in enumerate(ds.dates):
        _, _, m = ds[i]
        np.testing.assert_allclose(m[0].numpy(), base * np.load(root / "m_daily" / f"{d}_mask.npy").astype(np.float32))
    ## masked_mse with weights is the weighted mean of the squared error
    p, t, w = torch.randn(1, 2, 5, 5), torch.randn(1, 2, 5, 5), torch.rand(1, 1, 5, 5)
    want = ((p - t) ** 2 * w).sum() / (w.sum() * 2)
    torch.testing.assert_close(masked_mse(p, t, w), want)


def test_missing_daily_mask_fails(tmp_path):
    _ds(tmp_path, None)
    (tmp_path / "p" / "m_daily" / "20240302_mask.npy").unlink()
    try:
        _ds(tmp_path, "m_daily")
    except FileNotFoundError as e:
        assert "20240302" in str(e)
    else:
        raise AssertionError("missing daily mask not detected")


def test_make_loss_masks(tmp_path):
    ## left half: target = input + small-scale noise (keep); right half: + a large blob at a new place every day
    root = tmp_path / "q"
    for sub in ("800m_on_160m_grid", "160m", "static"):
        (root / sub).mkdir(parents=True)
    h, w = 60, 120
    sea = np.ones((h, w), bool)
    np.save(root / "static" / "land_mask.npy", sea.astype(np.uint8))
    rng = np.random.default_rng(2)
    yy, xx = np.mgrid[:h, :w]
    for d in DATES:
        for v in ("u", "v"):
            b = ndimage.gaussian_filter(rng.normal(size=(h, w)), 8)
            cy, cx = rng.uniform(15, 45), rng.uniform(80, 110)
            blob = 3 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 150) * rng.choice([-1, 1])
            t = b + blob + 0.2 * rng.normal(size=(h, w))
            for sub, a in (("800m_on_160m_grid", b), ("160m", t)):
                np.save(root / sub / daily_filename(v, d), a.astype(np.float32))
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_loss_masks.py"), "--processed_dir", str(root),
                    "--sigma", "4", "--workers", "2"], check=True)
    fixed = np.load(root / "loss_mask_uv_fixed" / "static.npy").astype(bool)
    assert fixed[:, 10:50].mean() > 0.9 and fixed[:, 85:105].mean() < 0.3
    for d in DATES:
        k = np.load(root / "loss_mask_uv_daily" / f"{d}_mask.npy").astype(bool)
        wt = np.load(root / "loss_mask_uv_weight" / f"{d}_mask.npy").astype(np.float32)
        assert (wt >= 0).all() and (wt <= 1).all()
        ## hard mask = weight >= 0.5 (up to float16 rounding right at the cut)
        assert ((wt > 0.501) <= k).all() and ((wt < 0.499) <= ~k).all()

    ## score_masked: a perfect "model" (= target) has skill 100 % on every mask
    ev = tmp_path / "ev"
    for v in ("u", "v"):
        (ev / v).mkdir(parents=True)
        test = [d for d in DATES if d.startswith("2026")]
        np.save(ev / v / "dates.npy", np.array(test))
        np.save(ev / v / f"pred_{v}.npy", np.stack([np.load(root / "160m" / daily_filename(v, d)) for d in test]))
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "score_masked.py"), "--processed_dir", str(root),
                          "--eval_dirs", f"perfect={ev}", "--masks", "all", "loss_mask_uv_fixed", "loss_mask_uv_weight",
                          "--csv", str(tmp_path / "s.csv")], check=True, capture_output=True, text=True).stdout
    import csv
    rows = list(csv.DictReader(open(tmp_path / "s.csv")))
    assert len(rows) == 9 and all(abs(float(r["skill"]) - 1) < 1e-9 for r in rows), out
