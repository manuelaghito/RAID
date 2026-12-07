## multi-region training (data.processed_dir a list): pooled stats over all regions' training years,
## validation on the first region only, test years left out everywhere, evaluate.py --processed_dir
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from raid.config import apply_fold, dict_to_namespace
from raid.data.dataset import DownscalingDataset, build_dataloaders, compute_static_stats
from raid.data.file_utils import daily_filename
from raid.models import build_model

ROOT = Path(__file__).resolve().parents[1]
DATES = ["20231201", "20240301", "20240302", "20250301", "20260101", "20260102"]


def _region(root, shape, offset, depth_scale, seed, test_value=None):
    ## one region: u/v around `offset`, its own grid shape and bathymetry range; test_value (if given)
    ## fills the 2026 files, so any use of test years in training would show in the stats
    for sub in ("800m_on_160m_grid", "160m", "static"):
        (root / sub).mkdir(parents=True)
    rng = np.random.default_rng(seed)
    land = np.ones(shape, np.uint8)
    land[:3, :4] = 0
    for d in DATES:
        for v in ("u", "v"):
            if test_value is not None and d.startswith("2026"):
                t = np.full(shape, test_value, np.float32)
            else:
                t = (offset + 0.1 * rng.normal(size=shape)).astype(np.float32)
            t[land == 0] = np.nan
            np.save(root / "160m" / daily_filename(v, d), t)
            np.save(root / "800m_on_160m_grid" / daily_filename(v, d),
                    (t + 0.03 * rng.normal(size=shape)).astype(np.float32))
    np.save(root / "static" / "land_mask.npy", land)
    np.save(root / "static" / "bathymetry.npy", rng.uniform(10, depth_scale, shape).astype(np.float32))
    np.save(root / "static" / "distance_to_coast.npy", rng.uniform(0, 20, shape).astype(np.float32))
    return land


def _setup(tmp_path, n_regions=2):
    a, b = tmp_path / "processed", tmp_path / "processed_B"
    _region(a, (24, 32), 0.0, 100, 0)
    _region(b, (40, 28), 1.0, 1000, 1, test_value=50.0)
    cfg = yaml.safe_load((ROOT / "configs" / "step1b_unet_uv_regions.yaml").read_text())
    cfg["data"]["processed_dir"] = [str(a), str(b)][:n_regions]
    cfg["train"].update(num_workers=0, epochs=1, batch_size=2, patch_size=16, crops_per_day=3)
    cfg["model"].update(base_channels=8, depth=2)
    cfg["output_dir"] = str(tmp_path / "run")
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path, cfg, a, b


def _pooled(roots, years, var="u", sub="160m"):
    vals = []
    for r in roots:
        sea = np.load(r / "static" / "land_mask.npy").astype(bool)
        for d in DATES:
            if int(d[:4]) in years:
                vals.append(np.load(r / sub / daily_filename(var, d))[sea].astype(np.float64))
    a = np.concatenate(vals)
    return a.mean(), a.std()


def test_pooled_stats_test_years_left_out_and_val_on_first_region(tmp_path):
    path, cfg, a, b = _setup(tmp_path)
    apply_fold(cfg, "val2024")
    c = dict_to_namespace(cfg)
    train_loader, val_loader = build_dataloaders(c)

    ## training: both regions, train years only (2023, 2025), crops_per_day crops per day in each
    parts = train_loader.dataset.datasets
    assert [p.root for p in parts] == [a, b]
    assert [p.dates for p in parts] == [["20231201", "20250301"]] * 2
    assert len(train_loader.dataset) == 2 * 2 * 3
    ## validation: first region, val year only
    assert val_loader.dataset.root == a and val_loader.dataset.dates == ["20240301", "20240302"]

    stats = np.load(Path(c.output_dir) / "norm_stats.npz")
    m, s = _pooled([a, b], {2023, 2025})
    np.testing.assert_allclose([stats["u_mean"], stats["u_std"]], [m, s], rtol=1e-6)
    assert stats["u_mean"] < 1.0           # the 2026 value 50 of region B never entered
    ## static fields standardised with the pooled stats in every region, saved for evaluation
    st = compute_static_stats([a, b], ["bathymetry", "distance_to_coast"])
    np.testing.assert_allclose(stats["static_bathymetry_mean"], st["bathymetry"][0])
    for p in parts + [val_loader.dataset]:
        sea = p.sea_mask.numpy()
        h = np.load(p.root / "static" / "bathymetry.npy")
        np.testing.assert_allclose(p.static[0].numpy()[sea], ((h - st["bathymetry"][0]) / st["bathymetry"][1])[sea],
                                   rtol=1e-5, atol=1e-5)

    ## crops from both grid shapes batch together
    x, y, mask = next(iter(train_loader))
    assert x.shape == (2, 5, 16, 16) and y.shape == (2, 2, 16, 16)


def test_single_region_unchanged(tmp_path):
    ## one region: own stats, static fields over its own sea cells, no static_* keys saved (as before)
    path, cfg, a, _ = _setup(tmp_path, n_regions=1)
    cfg["data"]["processed_dir"] = str(a)
    apply_fold(cfg, "val2024")
    c = dict_to_namespace(cfg)
    train_loader, _ = build_dataloaders(c)
    stats = np.load(Path(c.output_dir) / "norm_stats.npz")
    assert not any(k.startswith("static_") for k in stats.files)
    ds = train_loader.dataset
    sea = ds.sea_mask.numpy()
    h = np.load(a / "static" / "bathymetry.npy").astype(np.float32)
    np.testing.assert_array_equal(ds.static[0].numpy()[sea], ((h - h[sea].mean()) / h[sea].std())[sea])


def test_train_and_evaluate_on_each_region(tmp_path):
    path, cfg, a, b = _setup(tmp_path)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "train.py"), "--config", str(path), "--fold", "val2024"],
                   check=True)
    run = tmp_path / "run" / "u_v" / "val2024"
    assert "regions (train)" in (run / "train.log").read_text()
    ## untrained weights so the model equals the baseline; scoring must then match the baseline everywhere
    torch.save(build_model(dict_to_namespace(cfg)).state_dict(), run / "best.pt")
    ev = [sys.executable, str(ROOT / "scripts" / "evaluate.py"), "--config", str(path), "--fold", "val2024"]
    subprocess.run(ev, check=True)
    subprocess.run(ev + ["--processed_dir", str(b)], check=True)

    for out, root in [(run / "eval_test", a), (run / "eval_test_processed_B", b)]:
        assert f"data {root}" in (out / "evaluate.log").read_text()
        for v in ("u", "v"):
            daily = np.load(out / v / "daily_metrics.npy")
            assert daily.shape == (2, 4)                                     # 2026 days of that region
            np.testing.assert_allclose(daily[:, 0], daily[:, 1], rtol=1e-4)
            pred = np.load(out / v / f"pred_{v}.npy")
            assert pred.shape[1:] == np.load(root / "static" / "land_mask.npy").shape


def test_single_region_run_scored_on_other_region_uses_training_static_stats(tmp_path):
    ## an A04-only model on A03 must see A03's bathymetry standardised as in its training (A04's stats)
    path, cfg, a, b = _setup(tmp_path, n_regions=1)
    cfg["data"]["processed_dir"] = str(a)
    path.write_text(yaml.safe_dump(cfg))
    run = tmp_path / "run"
    run.mkdir()
    np.savez(run / "norm_stats.npz", u_mean=0.0, u_std=0.1, v_mean=0.0, v_std=0.1)
    torch.save(build_model(dict_to_namespace(cfg)).state_dict(), run / "best.pt")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate.py"), "--config", str(path),
                    "--processed_dir", str(b)], check=True)
    assert (run / "eval_test_processed_B" / "u" / "daily_metrics.npy").exists()

    ## and the dataset evaluate.py builds: A04's static stats applied to region B's fields
    st = compute_static_stats([a], ["bathymetry", "distance_to_coast"])
    cfg["data"]["processed_dir"] = str(b)
    ds = DownscalingDataset(dict_to_namespace(cfg), years=[2026], stats={v: (0.0, 0.1) for v in ("u", "v")},
                            static_stats=st)
    sea = ds.sea_mask.numpy()
    h = np.load(b / "static" / "bathymetry.npy")
    np.testing.assert_allclose(ds.static[0].numpy()[sea], ((h - st["bathymetry"][0]) / st["bathymetry"][1])[sea],
                               rtol=1e-5, atol=1e-5)


def _setup_val_region(tmp_path):
    ## regions A and B train on every non-test year, region C only validates (data.val_processed_dir)
    path, cfg, a, b = _setup(tmp_path)
    c = tmp_path / "processed_C"
    _region(c, (20, 36), 5.0, 300, 2)
    cfg["data"]["val_processed_dir"] = [str(c)]
    cfg["split"]["folds"] = {"regionval": {"train": [2023, 2024, 2025], "val": [2023, 2024, 2025]}}
    path.write_text(yaml.safe_dump(cfg))
    return path, cfg, a, b, c


def test_val_region_held_out_all_years_train_stats_without_it(tmp_path):
    path, cfg, a, b, c = _setup_val_region(tmp_path)
    cfg["train"]["val_day_stride"] = 2
    apply_fold(cfg, "regionval")
    cfg_ns = dict_to_namespace(cfg)
    train_loader, val_loader = build_dataloaders(cfg_ns)
    ## training: A and B, all non-test years; validation: C only, every 2nd non-test day
    parts = train_loader.dataset.datasets
    assert [p.root for p in parts] == [a, b]
    assert [p.dates for p in parts] == [["20231201", "20240301", "20240302", "20250301"]] * 2
    assert val_loader.dataset.root == c and val_loader.dataset.dates == ["20231201", "20240302"]
    ## stats from the training regions only (C's offset 5 never enters), and C uses them
    stats = np.load(Path(cfg_ns.output_dir) / "norm_stats.npz")
    m, s = _pooled([a, b], {2023, 2024, 2025})
    np.testing.assert_allclose([stats["u_mean"], stats["u_std"]], [m, s], rtol=1e-6)
    st = compute_static_stats([a, b], ["bathymetry", "distance_to_coast"])
    sea = val_loader.dataset.sea_mask.numpy()
    h = np.load(c / "static" / "bathymetry.npy")
    np.testing.assert_allclose(val_loader.dataset.static[0].numpy()[sea],
                               ((h - st["bathymetry"][0]) / st["bathymetry"][1])[sea], rtol=1e-5, atol=1e-5)


def test_val_region_must_not_train(tmp_path):
    path, cfg, a, b, c = _setup_val_region(tmp_path)
    cfg["data"]["val_processed_dir"] = [str(b)]
    apply_fold(cfg, "regionval")
    try:
        build_dataloaders(dict_to_namespace(cfg))
    except ValueError as e:
        assert "both data.processed_dir and data.val_processed_dir" in str(e)
    else:
        raise AssertionError("a region in both lists must be refused")


def test_train_py_val_region_same_years(tmp_path):
    ## same train and val years are allowed with a validation region, still refused without one
    path, cfg, a, b, c = _setup_val_region(tmp_path)
    run = lambda p: subprocess.run([sys.executable, str(ROOT / "scripts" / "train.py"), "--config", str(p),
                                    "--fold", "regionval"], capture_output=True, text=True, cwd=ROOT)
    r = run(path)
    assert r.returncode == 0, r.stderr[-2000:]
    assert (tmp_path / "run" / "u_v" / "regionval" / "best.pt").exists()
    ## score the unseen test region (here C stands in for it) with the training regions' normalisation
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate.py"), "--config", str(path), "--fold",
                        "regionval", "--split", "test", "--processed_dir", str(c)], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    assert (tmp_path / "run" / "u_v" / "regionval" / "eval_test_processed_C" / "u" / "pred_u.npy").exists()
    del cfg["data"]["val_processed_dir"]
    p2 = tmp_path / "cfg2.yaml"
    p2.write_text(yaml.safe_dump(cfg))
    r = run(p2)
    assert r.returncode != 0 and "in both train and val" in r.stderr


## day-of-month split (fold val_days_of_month + gap_days): the same years train and validate, on separate days
DAYS = ["20240101", "20240105", "20240106", "20240107", "20240131", "20240201", "20240215", "20240229",
        "20250301", "20250310", "20260101"]
DAYS_VAL = ["20240101", "20240105", "20240201", "20250301"]
DAYS_TRAIN = ["20240107", "20240215", "20250310"]   # 0106 and 0131 next to a val day, 0229 the day before 0301


def _setup_dayval(tmp_path, monkeypatch):
    monkeypatch.setitem(globals(), "DATES", DAYS)
    path, cfg, a, b = _setup(tmp_path)
    cfg["split"]["folds"] = {"dayval": {"train": [2024, 2025], "val": [2024, 2025],
                                        "val_days_of_month": [1, 2, 3, 4, 5], "gap_days": 1}}
    path.write_text(yaml.safe_dump(cfg))
    return path, cfg, a, b


def test_select_days_month_ends_and_leap_day(tmp_path, monkeypatch):
    from raid.data.dataset import select_days
    _, cfg, _, _ = _setup_dayval(tmp_path, monkeypatch)
    c = dict_to_namespace(apply_fold(cfg, "dayval"))
    assert select_days(DAYS, c, "val") == DAYS_VAL + ["20260101"]
    assert select_days(DAYS, c, "train") == DAYS_TRAIN
    assert select_days(DAYS, c, None) == DAYS                       # evaluation: every day


def test_dayval_all_regions_validate_train_days_and_stats_disjoint(tmp_path, monkeypatch):
    _, cfg, a, b = _setup_dayval(tmp_path, monkeypatch)
    c = dict_to_namespace(apply_fold(cfg, "dayval"))
    train, val = build_dataloaders(c)
    assert [p.root for p in train.dataset.datasets] == [a, b]
    for p in train.dataset.datasets:
        assert p.dates == DAYS_TRAIN
    ## every training region validates (val_all_regions defaults to true with a day split), on val days only
    assert [p.root for p in val.dataset.datasets] == [a, b]
    for p in val.dataset.datasets:
        assert p.dates == DAYS_VAL
    ## stats pooled over the training days only
    m, s = _pooled_days([a, b], DAYS_TRAIN)
    st = np.load(tmp_path / "run" / "u_v" / "dayval" / "norm_stats.npz")
    np.testing.assert_allclose([st["u_mean"], st["u_std"]], [m, s], rtol=1e-6)


def _pooled_days(roots, days, var="u"):
    vals = []
    for r in roots:
        sea = np.load(r / "static" / "land_mask.npy").astype(bool)
        vals += [np.load(r / "160m" / daily_filename(var, d))[sea].astype(np.float64) for d in days]
    a = np.concatenate(vals)
    return a.mean(), a.std()


def test_dayval_and_val_region_refused_together(tmp_path, monkeypatch):
    _, cfg, a, b = _setup_dayval(tmp_path, monkeypatch)
    cfg["data"]["processed_dir"] = [str(a)]
    cfg["data"]["val_processed_dir"] = [str(b)]
    try:
        build_dataloaders(dict_to_namespace(apply_fold(cfg, "dayval")))
    except ValueError as e:
        assert "not both" in str(e)
    else:
        raise AssertionError("val_processed_dir with a day split must be refused")


def test_train_py_dayval_then_evaluate_each_region(tmp_path, monkeypatch):
    path, cfg, a, b = _setup_dayval(tmp_path, monkeypatch)
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "train.py"), "--config", str(path), "--fold", "dayval"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    run = tmp_path / "run" / "u_v" / "dayval"
    assert (run / "best.pt").exists()
    log = (run / "train.log").read_text()
    assert "3 days" in log and "4 days" in log           # train and val day counts per region
    for reg in (a, b):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate.py"), "--config", str(path), "--fold",
                            "dayval", "--split", "test", "--processed_dir", str(reg)], capture_output=True, text=True, cwd=ROOT)
        assert r.returncode == 0, r.stderr[-2000:]
        assert list(np.load(run / f"eval_test_{reg.name}" / "u" / "dates.npy").astype(str)) == ["20260101"]
    ## --split val scores the val days only
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate.py"), "--config", str(path), "--fold",
                        "dayval", "--split", "val"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    assert list(np.load(run / "eval_val" / "u" / "dates.npy").astype(str)) == DAYS_VAL


def test_finetune_one_region_from_multiregion_parent(tmp_path, monkeypatch):
    ## --init_from: start from the parent's weights and keep its pooled normalisation (variables and static
    ## fields), training and validating on the one region given by --processed_dir; evaluate.py then reads it all
    ## from the fine-tuned run. lr 0, so the fine-tuned weights must be exactly the parent's
    path, cfg, a, b = _setup_dayval(tmp_path, monkeypatch)
    train = [sys.executable, str(ROOT / "scripts" / "train.py"), "--config", str(path), "--fold", "dayval"]
    r = subprocess.run(train, capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    parent = tmp_path / "run" / "u_v" / "dayval"
    r = subprocess.run(train + ["--init_from", str(parent), "--processed_dir", str(b), "--lr", "0",
                                "--crops_per_day", "2", "--output_dir", str(tmp_path / "ft")],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    run = tmp_path / "ft" / "u_v" / "dayval"
    log = (run / "train.log").read_text()
    assert f"fine-tuning: weights from {parent / 'best.pt'}" in log
    assert f"regions (train): {b} 3 days; normalisation of {parent}" in log and f"val: {b} 4 days (every" in log
    ps, fs = np.load(parent / "norm_stats.npz"), np.load(run / "norm_stats.npz")
    assert sorted(ps.files) == sorted(fs.files) and any(k.startswith("static_") for k in fs.files)
    for k in ps.files:
        assert ps[k] == fs[k], k
    pw, fw = torch.load(parent / "best.pt"), torch.load(run / "best.pt")
    for k in pw:
        assert torch.equal(pw[k], fw[k]), k
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate.py"), "--config", str(path), "--fold", "dayval",
                        "--split", "test", "--run_dir", str(run), "--processed_dir", str(b)],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    assert (run / f"eval_test_{b.name}" / "u" / "pred_u.npy").exists()
