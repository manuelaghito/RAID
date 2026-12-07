## python -m pytest tests/test_climatology.py
import runpy
from pathlib import Path

import numpy as np

from raid.config import dict_to_namespace
from raid.data.dataset import select_days
from raid.data.file_utils import daily_filename

ROOT = Path(__file__).resolve().parents[1]
mc = runpy.run_path(str(ROOT / "scripts" / "make_climatology.py"))


def make_region(root, dates, shape=(3, 4)):
    for sub in ("800m_on_160m_grid", "160m", "static"):
        (root / sub).mkdir(parents=True)
    sea = np.ones(shape, np.uint8); sea[0, 0] = 0
    np.save(root / "static" / "land_mask.npy", sea)
    for k, d in enumerate(dates):
        for v, a in (("u", 1.0 + k), ("v", -2.0)):
            np.save(root / "160m" / daily_filename(v, d), np.full(shape, a, np.float32))
            np.save(root / "800m_on_160m_grid" / daily_filename(v, d), np.full(shape, 0.5, np.float32))
    return sea.astype(bool)


def test_climatology_is_the_mean_over_training_days_only(tmp_path):
    dates = [f"202401{d:02d}" for d in range(1, 11)]
    sea = make_region(tmp_path, dates)
    cfg = dict_to_namespace({"split": {"val_days_of_month": [1, 2], "gap_days": 1}})
    train = select_days(dates, cfg, "train")
    assert train == [f"202401{d:02d}" for d in range(4, 11)]          # days 1, 2 and the gap day 3 left out
    f, _ = mc["climatology"](tmp_path, train)
    u = np.array([1.0 + k for k in range(3, 10)])                      # u of days 4..10
    assert np.allclose(f["clim_u160"][sea], u.mean()) and np.allclose(f["clim_v160"][sea], -2)
    assert np.allclose(f["clim_speed160"][sea], np.hypot(u, 2).mean())
    assert np.allclose(f["clim_speedstd160"][sea], np.hypot(u, 2).std(), atol=1e-5)
    assert np.allclose(f["clim_du"][sea], u.mean() - 0.5) and np.allclose(f["clim_dv"][sea], -2.5)
    assert all((a[~sea] == 0).all() and a.dtype == np.float32 for a in f.values())
