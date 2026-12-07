## pixel-exact fjord example figures (one 160 m cell = K x K pixels, no resampling): speed, direction, speed+direction
## for 3 boxes x [800m raw, 800m interpolated, 160m target, model A, model B], with per-panel vector RMSE vs target.
## run from the RAID repo (a worktree with scripts/eval_to_netcdf.py), PYTHONPATH=src:
##   python3 scripts/figures/fjord_examples.py [outdir]
import sys, runpy
import numpy as np, matplotlib, xarray as xr
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.colorbar import ColorbarBase
import raid.data.preprocessing as pp
pp.REFERENCE_FILE_800M = pp.REFERENCE_FILE_800M.replace("/data/osea/", "/gpfs/gpfs0/osea/")
nc = runpy.run_path("scripts/eval_to_netcdf.py")
OUTDIR = sys.argv[1] if len(sys.argv) > 1 else "/gpfs/gpfs0/osea/manuel/RAID"
P = "/gpfs/gpfs0/prosjekt/.prosjekt1/15915_RAID"; R = f"{P}/data/processed"; T = f"{P}/train/step1B/u_v"
MODELS = {"model trained on 160 m": f"{T}/20261120_plain_regions/A04_seed2/u_v/val2024/eval_test_trim10",
          "model trained on target_adj": f"{T}/20261126_plain_target_details/detail_seed2/u_v/val2024/eval_test_trim10_target160m"}
BOXES = [(291, 462), (591, 897), (744, 1155)]; DAYS = ["20260504", "20260606", "20260630"]; h, w = 150, 225
PERIOD = ("Whole test period Jan-Sep 2026, fjord/sound cells (mask A), vector RMSE: interpolation 0.097 m/s, "
          "model on 160 m 0.089 (+9 %), model on target_adj 0.073 (+25 %).")
NOTE = "Both models: seed 2, fold val2024. Under each panel: that day's vector RMSE vs the 160 m target in the box, all sea cells / fjord cells (mask A)."

sea = np.load(f"{R}/static/land_mask.npy").astype(bool)
fj = np.load(f"{R}/loss_mask_uv_fixed/static.npy").astype(bool)
with xr.open_dataset("/gpfs/gpfs0/osea/s3-osea/Norfjords/A04_v3/avg/2025/norfjords_160m_avg.nc4_2025010112") as ref:
    xt, yt = nc["coords_160m"](ref); ang = ref.angle.values.astype(np.float64)
dates = [str(d) for d in np.load(f"{next(iter(MODELS.values()))}/u/dates.npy")]
pred = {k: {v: np.load(f"{p}/{v}/pred_{v}.npy", mmap_mode="r") for v in "uv"} for k, p in MODELS.items()}
ld = lambda sub, v, d: np.load(f"{R}/{sub}/{d}_{v}.npy")
cols = ["800 m NorKyst, raw cells", "800 m interpolated (model input)", "160 m NorFjords (target)"] + list(MODELS)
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
dir_rgb = lambda d: lch2rgb(np.full_like(d, 62.0), np.full_like(d, 55.0), HUE0 + d)
speeddir_rgb = lambda d, s: lch2rgb(98 - 55 * s, 62 * s, HUE0 + d)
speed_cmap = plt.get_cmap("YlGnBu")

def compass(u, v):
    e = u * np.cos(ang) - v * np.sin(ang); n = u * np.sin(ang) + v * np.cos(ang)
    return np.degrees(np.arctan2(e, n)) % 360, np.hypot(u, v)

rows = []
for (y0, x0), d in zip(BOXES, DAYS):
    i = dates.index(d); sl = (slice(y0, y0 + h), slice(x0, x0 + w))
    raw = f"/gpfs/gpfs0/osea/s3-osea/Norkyst/avg/{d[:4]}/norkyst_800m_avg.nc4_{d}12"
    uv = [(nc["nk800_on_160m"](raw, "u", -1, xt, yt), nc["nk800_on_160m"](raw, "v", -1, xt, yt)),
          (ld("800m_on_160m_grid", "u", d), ld("800m_on_160m_grid", "v", d)), (ld("160m", "u", d), ld("160m", "v", d))]
    uv += [(np.asarray(pred[k]["u"][i]), np.asarray(pred[k]["v"][i])) for k in MODELS]
    tu, tv = uv[2]; s_box, f_box = sea[sl], (fj & sea)[sl]
    fl = []
    for c, (u, v) in enumerate(uv):
        dd, sp = compass(u, v); land = np.isnan(sp) if c == 0 else ~sea
        err = None
        if c not in (0, 2):
            e2 = ((u - tu) ** 2 + (v - tv) ** 2)[sl]
            err = (np.sqrt(e2[s_box].mean()), np.sqrt(e2[f_box].mean()))
        fl.append((dd[sl], sp[sl], land[sl], err))
    rows.append((d, fl, float(np.nanpercentile(fl[2][1][~fl[2][2]], 98)), f_box.sum() / s_box.sum()))

K = 3; GAP = 14; LEFT = 170; TOP = 170; ROWGAP = 85; PW, PH = w * K, h * K
def draw(kind, fname, title):
    RIGHT = 330 if kind != "speed" else 160
    Wpx = LEFT + 5 * PW + 4 * GAP + RIGHT; Hpx = TOP + 3 * PH + 2 * ROWGAP + 70
    fig = plt.figure(figsize=(Wpx / 100, Hpx / 100), dpi=100); fig.patch.set_facecolor("white")
    fx = lambda x: x / Wpx; fy = lambda y: y / Hpx
    fig.text(fx(20), fy(Hpx - 18), title, fontsize=13, color=ink, va="top")
    fig.text(fx(20), fy(Hpx - 45), PERIOD + " " + NOTE, fontsize=12, color=ink, va="top")
    for c, t in enumerate(cols):
        fig.text(fx(LEFT + c * (PW + GAP) + PW / 2), fy(Hpx - TOP + 12), t, ha="center", va="bottom", fontsize=13, color=ink)
    for r, (d, fl, vmax, fshare) in enumerate(rows):
        ybot = Hpx - TOP - (r + 1) * PH - r * ROWGAP
        norm = PowerNorm(0.5, vmin=0, vmax=vmax)
        for c, (dd, sp, land, err) in enumerate(fl):
            dd0 = np.nan_to_num(dd); s = np.sqrt(np.clip(np.nan_to_num(sp) / vmax, 0, 1))
            if kind == "speed": rgb = speed_cmap(norm(np.clip(np.nan_to_num(sp), 0, vmax)))[..., :3]
            elif kind == "dir": rgb = dir_rgb(dd0)
            else: rgb = speeddir_rgb(dd0, s)
            rgb[land] = LAND
            x0p = LEFT + c * (PW + GAP)
            fig.figimage(np.repeat(np.repeat(rgb, K, 0), K, 1), xo=x0p, yo=ybot, origin="lower")
            if err is not None:
                base = fl[1][3]
                txt = f"RMSE {err[0]:.3f} / fjords {err[1]:.3f} m/s"
                if c > 1:
                    txt += f"   ({1 - err[0] / base[0]:+.0%} / {1 - err[1] / base[1]:+.0%} vs input)"
                fig.text(fx(x0p + PW / 2), fy(ybot - 8), txt, ha="center", va="top", fontsize=12, color=ink,
                         weight="bold" if c > 1 else "normal")
            elif c == 2:
                fig.text(fx(x0p + PW / 2), fy(ybot - 8), f"reference (fjord cells: {fshare:.0%} of the box's sea)",
                         ha="center", va="top", fontsize=12, color=ink)
        fig.text(fx(LEFT - 15), fy(ybot + PH / 2), f"box {r + 1}\n{d[:4]}-{d[4:6]}-{d[6:]}", ha="right", va="center", fontsize=13, color=ink)
        L0 = LEFT + 5 * PW + 4 * GAP
        if kind == "speed":
            cax = fig.add_axes([fx(L0 + 20), fy(ybot), fx(18), fy(PH)])
            cb = ColorbarBase(cax, cmap=speed_cmap, norm=norm, extend="max"); cb.set_label("speed (m/s), square-root scale", color=ink, fontsize=12)
            cb.set_ticks([0] + [x for x in (0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.6) if x <= vmax])
            continue
        ax = fig.add_axes([fx(L0 + 15), fy(ybot + 10), fx(300), fy(PH - 20)]); ax.set_axis_off()
        n = 401; yy, xx = np.mgrid[-1:1:n * 1j, -1:1:n * 1j]; rr = np.hypot(xx, yy); th = np.degrees(np.arctan2(xx, yy)) % 360
        if kind == "dir": img = dir_rgb(th); a = ((rr <= 1) & (rr >= 0.5)).astype(float)
        else: img = speeddir_rgb(th, np.clip(rr, 0, 1)); a = (rr <= 1).astype(float)
        ax.imshow(np.dstack([img, a]), origin="lower", extent=(-1, 1, -1, 1), interpolation="bilinear")
        for lab, (tx, ty) in {"N": (0, 1.14), "E": (1.16, 0), "S": (0, -1.14), "W": (-1.16, 0)}.items():
            ax.text(tx, ty, lab, ha="center", va="center", fontsize=13, color=ink, weight="bold")
        if kind == "dir":
            ax.text(0, 0, "flows\ntowards", ha="center", va="center", fontsize=11, color=ink)
        else:
            for sv in [0.05, 0.2, round(vmax, 2)]:
                rad = np.sqrt(sv / vmax); ax.add_patch(plt.Circle((0, 0), rad, fill=False, ec="#444444", lw=0.7, ls=(0, (2, 2))))
                ax.text(-rad * 0.707 - 0.02, -rad * 0.707 - 0.02, f"{sv:g}", fontsize=10, color=ink, ha="right", va="top")
            ax.text(0, -1.38, "flows towards (hue)\nspeed m/s outward (strength)", ha="center", va="top", fontsize=10.5, color=ink)
        ax.set_xlim(-1.45, 1.45); ax.set_ylim(-1.75, 1.3); ax.set_aspect("equal")
    fig.savefig(f"{OUTDIR}/{fname}", dpi=100, facecolor="white")

common = "One 160 m cell = 3 x 3 pixels, no resampling."
draw("speed", "fjord_examples_speed.png", "Surface current SPEED, test days 2026, on the 160 m NorFjords grid. " + common)
draw("dir", "fjord_examples_direction.png", "Surface current DIRECTION (true compass, where it flows towards), test days 2026. " + common)
draw("sd", "fjord_examples_speeddir.png", "Surface current SPEED AND DIRECTION: hue = direction, colour strength = speed (white = still water), test days 2026. " + common)
for d, fl, vmax, fshare in rows:
    print(d, [None if e[3] is None else tuple(round(x, 4) for x in e[3]) for e in fl])
