## like fjord_examples.py, but the A04-trained u+v model on regions it never saw (A03, A05), in boxes outside the
## A04 footprint, next to the model trained on A03+A04+A05. Speed and speed+direction figures, with per-panel
## vector RMSE vs the 160 m target (all sea cells in the box / fjord cells = that region's mask A).
## run from the RAID repo (worktree with scripts/eval_to_netcdf.py), PYTHONPATH=src:
##   python3 scripts/figures/fjord_examples_regions.py [outdir]
import sys, runpy, re
import numpy as np, matplotlib, xarray as xr
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.colorbar import ColorbarBase
from scipy import ndimage
import raid.data.preprocessing as pp
pp.REFERENCE_FILE_800M = pp.REFERENCE_FILE_800M.replace("/data/osea/", "/gpfs/gpfs0/osea/")
nc = runpy.run_path("scripts/eval_to_netcdf.py")
OUTDIR = sys.argv[1] if len(sys.argv) > 1 else "/gpfs/gpfs0/osea/manuel/RAID"
P = "/gpfs/gpfs0/prosjekt/.prosjekt1/15915_RAID"; T = f"{P}/train/step1B/u_v/20261120_plain_regions"
MODELS = {"A04 model, trained on 160 m": ("A04_seed2", "eval_test_trim10_processed_{r}"),
          "A04 model, trained on target_adj": ("../20261126_plain_target_details/detail_seed2", "eval_test_trim10_processed_{r}_target160m")}
## add e.g. "A04 model trained on target_adj": ("../20261126_plain_target_details/detail_seed2", "eval_test_trim10_processed_{r}_target160m")
FOLD = "val2024"
ROWS = [("A03", (120, 595)), ("A03", (120, 819)), ("A05", (814, 750)), ("A05", (917, 1007))]   # fjord boxes outside A04 (+20 cells)
h, w = 150, 225
ink = "#333333"; LAND = np.array([0.55, 0.55, 0.55])

def lch2rgb(L, C, H):
    a = C * np.cos(np.radians(H)); b = C * np.sin(np.radians(H))
    fy = (L + 16) / 116; fx = fy + a / 500; fz = fy - b / 200
    finv = lambda f: np.where(f ** 3 > 0.008856, f ** 3, (f - 16 / 116) / 7.787)
    X, Y, Z = 0.95047 * finv(fx), 1.0 * finv(fy), 1.08883 * finv(fz)
    M = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
    lin = np.clip(np.einsum("ij,j...->...i", M, np.stack([X, Y, Z])), 0, 1)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)
HUE0 = 30.0
speeddir_rgb = lambda d, s: lch2rgb(98 - 55 * s, 62 * s, HUE0 + d)
speed_cmap = plt.get_cmap("YlGnBu")

cache = {}
def region(r):
    if r not in cache:
        R = f"{P}/data/processed_{r}"
        ref = re.findall(r"^raw_160m \S+\s+reference (\S+)", open(f"{R}/preprocess_provenance.txt").read(), re.M)[-1]
        with xr.open_dataset(ref) as ds:
            xt, yt = nc["coords_160m"](ds); ang = ds.angle.values.astype(np.float64)
        ev = {k: f"{T}/{run}/u_v/{FOLD}/{sub.format(r=r)}" for k, (run, sub) in MODELS.items()}
        dates = [str(d) for d in np.load(f"{next(iter(ev.values()))}/u/dates.npy")]
        pred = {k: {v: np.load(f"{p}/{v}/pred_{v}.npy", mmap_mode="r") for v in "uv"} for k, p in ev.items()}
        cache[r] = dict(R=R, xt=xt, yt=yt, ang=ang, dates=dates, pred=pred,
                        sea=np.load(f"{R}/static/land_mask.npy").astype(bool),
                        fj=np.load(f"{R}/loss_mask_uv_fixed/static.npy").astype(bool))
    return cache[r]

def pick_day(g, y0, x0):
    ## test day at the 75th percentile of the target's small-scale variance in the box (as fjord_examples.py)
    sl = (slice(y0, y0 + h), slice(x0, x0 + w)); s = g["sea"][sl]
    wsum = ndimage.gaussian_filter(s.astype(float), 10) + 1e-9
    def sv(d):
        t = np.hypot(np.load(f"{g['R']}/160m/{d}_u.npy"), np.load(f"{g['R']}/160m/{d}_v.npy"))[sl]
        tt = np.where(s, t, 0); return np.var((t - ndimage.gaussian_filter(tt, 10) / wsum)[s])
    dd = g["dates"][::3]; v = np.array([sv(d) for d in dd])
    return dd[np.argsort(v)[int(0.75 * len(v))]]

rows = []
for r, (y0, x0) in ROWS:
    g = region(r); d = pick_day(g, y0, x0); i = g["dates"].index(d); sl = (slice(y0, y0 + h), slice(x0, x0 + w))
    ld = lambda sub, v: np.load(f"{g['R']}/{sub}/{d}_{v}.npy")
    raw = f"/gpfs/gpfs0/osea/s3-osea/Norkyst/avg/{d[:4]}/norkyst_800m_avg.nc4_{d}12"
    uv = [(nc["nk800_on_160m"](raw, "u", -1, g["xt"], g["yt"]), nc["nk800_on_160m"](raw, "v", -1, g["xt"], g["yt"])),
          (ld("800m_on_160m_grid", "u"), ld("800m_on_160m_grid", "v")), (ld("160m", "u"), ld("160m", "v"))]
    uv += [(np.asarray(g["pred"][k]["u"][i]), np.asarray(g["pred"][k]["v"][i])) for k in MODELS]
    tu, tv = uv[2]; s_box, f_box = g["sea"][sl], (g["fj"] & g["sea"])[sl]
    fl = []
    for c, (u, v) in enumerate(uv):
        e = u * np.cos(g["ang"]) - v * np.sin(g["ang"]); n = u * np.sin(g["ang"]) + v * np.cos(g["ang"])
        dd, sp = np.degrees(np.arctan2(e, n)) % 360, np.hypot(u, v)
        land = np.isnan(sp) if c == 0 else ~g["sea"]
        err = None
        if c not in (0, 2):
            e2 = ((u - tu) ** 2 + (v - tv) ** 2)[sl]
            err = (np.sqrt(e2[s_box].mean()), np.sqrt(e2[f_box].mean()) if f_box.any() else np.nan)
        fl.append((dd[sl], sp[sl], land[sl], err))
    rows.append((r, (y0, x0), d, fl, float(np.nanpercentile(fl[2][1][~fl[2][2]], 98)), f_box.sum() / s_box.sum()))
    print(r, (y0, x0), d, [None if e[3] is None else tuple(round(float(x), 4) for x in e[3]) for e in fl])

cols = ["800 m NorKyst, raw cells", "800 m interpolated (model input)", "160 m NorFjords (target)"] + list(MODELS)
K = 3; GAP = 14; LEFT = 170; TOP = 170; ROWGAP = 85; PW, PH = w * K, h * K
def draw(kind, fname, title, note):
    RIGHT = 330 if kind != "speed" else 160; nr = len(rows)
    NC = len(cols); Wpx = LEFT + NC * PW + (NC - 1) * GAP + RIGHT; Hpx = TOP + nr * PH + (nr - 1) * ROWGAP + 70
    fig = plt.figure(figsize=(Wpx / 100, Hpx / 100), dpi=100); fig.patch.set_facecolor("white")
    fx = lambda x: x / Wpx; fy = lambda y: y / Hpx
    fig.text(fx(20), fy(Hpx - 18), title, fontsize=13, color=ink, va="top")
    fig.text(fx(20), fy(Hpx - 45), note, fontsize=12, color=ink, va="top")
    for c, t in enumerate(cols):
        fig.text(fx(LEFT + c * (PW + GAP) + PW / 2), fy(Hpx - TOP + 12), t, ha="center", va="bottom", fontsize=13, color=ink,
                 weight="bold" if c >= 3 else "normal")
    for k, (r, (y0, x0), d, fl, vmax, fshare) in enumerate(rows):
        ybot = Hpx - TOP - (k + 1) * PH - k * ROWGAP
        norm = PowerNorm(0.5, vmin=0, vmax=vmax)
        for c, (dd, sp, land, err) in enumerate(fl):
            if kind == "speed": rgb = speed_cmap(norm(np.clip(np.nan_to_num(sp), 0, vmax)))[..., :3]
            else: rgb = speeddir_rgb(np.nan_to_num(dd), np.sqrt(np.clip(np.nan_to_num(sp) / vmax, 0, 1)))
            rgb[land] = LAND
            x0p = LEFT + c * (PW + GAP)
            fig.figimage(np.repeat(np.repeat(rgb, K, 0), K, 1), xo=x0p, yo=ybot, origin="lower")
            if err is not None:
                base = fl[1][3]
                txt = f"RMSE {err[0]:.3f} / fjords {err[1]:.3f} m/s"
                if c > 1: txt += f"   ({1 - err[0] / base[0]:+.0%} / {1 - err[1] / base[1]:+.0%} vs input)"
                fig.text(fx(x0p + PW / 2), fy(ybot - 8), txt, ha="center", va="top", fontsize=12, color=ink, weight="bold" if c > 1 else "normal")
            elif c == 2:
                fig.text(fx(x0p + PW / 2), fy(ybot - 8), f"reference (fjord cells: {fshare:.0%} of the box's sea)", ha="center", va="top", fontsize=12, color=ink)
        fig.text(fx(LEFT - 15), fy(ybot + PH / 2), f"{r} box {k % 2 + 1}\n{d[:4]}-{d[4:6]}-{d[6:]}", ha="right", va="center", fontsize=13, color=ink, weight="bold")
        L0 = LEFT + NC * PW + (NC - 1) * GAP
        if kind == "speed":
            cax = fig.add_axes([fx(L0 + 20), fy(ybot), fx(18), fy(PH)])
            cb = ColorbarBase(cax, cmap=speed_cmap, norm=norm, extend="max"); cb.set_label("speed (m/s), square-root scale", color=ink, fontsize=12)
            cb.set_ticks([0] + [x for x in (0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.6) if x <= vmax]); continue
        ax = fig.add_axes([fx(L0 + 15), fy(ybot + 10), fx(300), fy(PH - 20)]); ax.set_axis_off()
        n = 401; yy, xx = np.mgrid[-1:1:n * 1j, -1:1:n * 1j]; rr = np.hypot(xx, yy); th = np.degrees(np.arctan2(xx, yy)) % 360
        ax.imshow(np.dstack([speeddir_rgb(th, np.clip(rr, 0, 1)), (rr <= 1).astype(float)]), origin="lower", extent=(-1, 1, -1, 1), interpolation="bilinear")
        for lab, (tx, ty) in {"N": (0, 1.14), "E": (1.16, 0), "S": (0, -1.14), "W": (-1.16, 0)}.items():
            ax.text(tx, ty, lab, ha="center", va="center", fontsize=13, color=ink, weight="bold")
        for sv in [0.05, 0.2, round(vmax, 2)]:
            rad = np.sqrt(sv / vmax); ax.add_patch(plt.Circle((0, 0), rad, fill=False, ec="#444444", lw=0.7, ls=(0, (2, 2))))
            ax.text(-rad * 0.707 - 0.02, -rad * 0.707 - 0.02, f"{sv:g}", fontsize=10, color=ink, ha="right", va="top")
        ax.text(0, -1.38, "flows towards (hue)\nspeed m/s outward (strength)", ha="center", va="top", fontsize=10.5, color=ink)
        ax.set_xlim(-1.45, 1.45); ax.set_ylim(-1.75, 1.3); ax.set_aspect("equal")
    fig.savefig(f"{OUTDIR}/{fname}", dpi=100, facecolor="white")

NOTE = (f"Regions the A04 model never saw, boxes outside the A04 footprint. Both models: u+v U-Net trained on A04 only (2023-2025), seed 2, fold {FOLD}; one on the normal 160 m target, one on target_adj. "
        "Under each panel: that day's vector RMSE vs the 160 m target in the box, all sea cells / fjord cells (that region's mask A). "
        "One 160 m cell = 3 x 3 pixels.")
draw("speed", "regions_examples_speed.png", "A04-trained model on A03 and A05: surface current SPEED, test days 2026.", NOTE)
draw("sd", "regions_examples_speeddir.png", "A04-trained model on A03 and A05: surface current SPEED AND DIRECTION (hue = direction, colour strength = speed), test days 2026.", NOTE)
