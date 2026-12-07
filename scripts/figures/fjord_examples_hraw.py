## pixel-exact figure: what changes when the A04 models get the unfiltered bathymetry hraw[1] instead of the trained h.
## rows = fjord boxes/days of fjord_examples.py; columns = h, hraw[1], hraw[1]-h, 160 m target speed,
## then for each model: speed with h, speed with hraw[1], speed change (hraw[1] - h). Per-panel vector RMSE vs target.
## run from the RAID repo, PYTHONPATH=src:  python3 scripts/figures/fjord_examples_hraw.py [outdir]
import sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm, LogNorm, Normalize
from matplotlib.colorbar import ColorbarBase
OUTDIR = sys.argv[1] if len(sys.argv) > 1 else "/gpfs/gpfs0/osea/manuel/RAID"
P = "/gpfs/gpfs0/prosjekt/.prosjekt1/15915_RAID"; R = f"{P}/data/processed"; T = f"{P}/train/step1B/u_v"
RUNS = {("a04", "h"): f"{T}/20261120_plain_regions/A04_seed2/u_v/val2024/eval_test_trim10",
        ("a04", "hraw1"): f"{T}/20261120_plain_regions/A04_seed2/u_v/val2024/eval_test_trim10_processed_A04_hraw1",
        ("adj", "h"): f"{T}/20261126_plain_target_details/detail_seed2/u_v/val2024/eval_test_trim10_target160m",
        ("adj", "hraw1"): f"{T}/20261126_plain_target_details/detail_seed2/u_v/val2024/eval_test_trim10_processed_A04_hraw1_target160m"}
MNAME = {"a04": "model trained on 160 m", "adj": "model trained on target_adj"}
BOXES = [(291, 462), (591, 897), (744, 1155)]; DAYS = ["20260504", "20260606", "20260630"]; h, w = 150, 225

sea = np.load(f"{R}/static/land_mask.npy").astype(bool)
fj = np.load(f"{R}/loss_mask_uv_fixed/static.npy").astype(bool)
H0 = np.load(f"{R}/static/bathymetry.npy"); H1 = np.load(f"{P}/data/processed_A04_hraw1/static/bathymetry.npy")
dates = [str(d) for d in np.load(f"{RUNS['a04', 'h']}/u/dates.npy")]
for p in RUNS.values():
    assert [str(d) for d in np.load(f"{p}/u/dates.npy")] == dates, p
pred = {k: {v: np.load(f"{p}/{v}/pred_{v}.npy", mmap_mode="r") for v in "uv"} for k, p in RUNS.items()}
ld = lambda sub, v, d: np.load(f"{R}/{sub}/{d}_{v}.npy")
ink = "#333333"; LAND = np.array([0.55, 0.55, 0.55])

rows = []
for (y0, x0), d in zip(BOXES, DAYS):
    i = dates.index(d); sl = (slice(y0, y0 + h), slice(x0, x0 + w))
    s_box, f_box = sea[sl], (fj & sea)[sl]
    tu, tv = ld("160m", "u", d)[sl], ld("160m", "v", d)[sl]; iu, iv = ld("800m_on_160m_grid", "u", d)[sl], ld("800m_on_160m_grid", "v", d)[sl]
    rmse = lambda u, v: tuple(np.sqrt((((u - tu) ** 2 + (v - tv) ** 2)[m]).mean()) for m in (s_box, f_box))
    base = rmse(iu, iv)
    P_ = {k: (np.asarray(pred[k]["u"][i])[sl], np.asarray(pred[k]["v"][i])[sl]) for k in RUNS}
    sp = {k: np.hypot(*uv) for k, uv in P_.items()}
    dvec = {m: np.hypot(P_[m, "hraw1"][0] - P_[m, "h"][0], P_[m, "hraw1"][1] - P_[m, "h"][1]) for m in MNAME}
    rows.append(dict(d=d, sl=sl, land=~s_box, base=base, tsp=np.hypot(tu, tv), sp=sp,
                     err={k: rmse(*uv) for k, uv in P_.items()}, dvec=dvec,
                     dh=(H1 - H0)[sl], vmax=float(np.nanpercentile(np.hypot(tu, tv)[s_box], 98))))

# columns: (kind, label)
cols = [("dh", "bathymetry difference, hraw[1] - h"), ("tgt", "160 m NorFjords (target)")]
for m in ["adj"]:
    cols += [((m, "h"), f"{MNAME[m]}\nwith h"), ((m, "hraw1"), f"{MNAME[m]}\nwith hraw[1]"), (("d", m), f"{MNAME[m]}\nspeed change, hraw[1] - h")]
NC = len(cols)
K = 3; GAP = 12; GROUPGAP = 40; LEFT = 150; TOP = 210; ROWGAP = 95; PW, PH = w * K, h * K; CBW = 70
xpos = []; x = LEFT
for c, (kind, _) in enumerate(cols):
    if c == 2: x += GROUPGAP
    xpos.append(x); x += PW + GAP
Wpx = x + 30; Hpx = TOP + 3 * PH + 2 * ROWGAP + 150
fig = plt.figure(figsize=(Wpx / 100, Hpx / 100), dpi=100); fig.patch.set_facecolor("white")
fx = lambda x: x / Wpx; fy = lambda y: y / Hpx
fig.text(fx(20), fy(Hpx - 18), "A04 model trained on target_adj, applied with the unfiltered bathymetry hraw[1] instead of the filtered h it was trained with "
         "(surface current speed, test days 2026). One 160 m cell = 3 x 3 pixels, no resampling.", fontsize=14, color=ink, va="top")
fig.text(fx(20), fy(Hpx - 48), "Whole test period, vector skill vs interpolation: fjord cells (mask A) +25.1 % with h, +24.7 % with hraw[1]; "
         "all sea +4.9 % / +4.8 %. Seed 2, fold val2024.",
         fontsize=12, color=ink, va="top")
fig.text(fx(20), fy(Hpx - 72), "Under the model panels: that day's vector RMSE vs the target in the box, all sea / fjord cells (skill vs interpolation). "
         "Under the change panel: RMS of the vector change over the box's sea cells.", fontsize=12, color=ink, va="top")
for c, (kind, lab) in enumerate(cols):
    fig.text(fx(xpos[c] + PW / 2), fy(Hpx - TOP + 10), lab, ha="center", va="bottom", fontsize=12.5, color=ink)

hnorm = LogNorm(10, 600); hcm = plt.get_cmap("viridis_r"); dhnorm = Normalize(-60, 60); dhcm = plt.get_cmap("BrBG_r")
scm = plt.get_cmap("YlGnBu"); dcm = plt.get_cmap("RdBu_r")
for r, row in enumerate(rows):
    ybot = Hpx - TOP - (r + 1) * PH - r * ROWGAP
    snorm = PowerNorm(0.5, vmin=0, vmax=row["vmax"])
    dmax = 0.03
    row["dmax"] = dmax; dnorm = Normalize(-dmax, dmax)
    for c, (kind, _) in enumerate(cols):
        txt = None; bold = False
        if kind == "h": rgb = hcm(hnorm(np.clip(H0[row["sl"]], 10, 600)))
        elif kind == "hraw": rgb = hcm(hnorm(np.clip(H1[row["sl"]], 10, 600)))
        elif kind == "dh":
            rgb = dhcm(dhnorm(row["dh"])); dh = row["dh"][~row["land"]]
            txt = f"RMS {np.sqrt((dh ** 2).mean()):.0f} m, |diff| > 30 m on {(np.abs(dh) > 30).mean():.0%} of sea"
        elif kind == "tgt": rgb = scm(snorm(np.clip(np.nan_to_num(row["tsp"]), 0, row["vmax"])))
        elif kind[0] == "d":
            m = kind[1]; rgb = dcm(dnorm(np.nan_to_num(row["sp"][m, "hraw1"] - row["sp"][m, "h"])))
            dv = row["dvec"][m][~row["land"]]; txt = f"RMS vector change {np.sqrt((dv ** 2).mean()):.4f} m/s, max {dv.max():.3f}"
        else:
            rgb = scm(snorm(np.clip(np.nan_to_num(row["sp"][kind]), 0, row["vmax"])))
            e, b = row["err"][kind], row["base"]
            txt = f"RMSE {e[0]:.3f} / {e[1]:.3f} m/s ({1 - e[0] / b[0]:+.1%} / {1 - e[1] / b[1]:+.1%})"; bold = True
        rgb = rgb[..., :3].copy(); rgb[row["land"]] = LAND
        fig.figimage(np.repeat(np.repeat(rgb, K, 0), K, 1), xo=xpos[c], yo=ybot, origin="lower")
        if txt: fig.text(fx(xpos[c] + PW / 2), fy(ybot - 8), txt, ha="center", va="top", fontsize=10.5, color=ink, weight="bold" if bold else "normal")
    d = row["d"]
    fig.text(fx(LEFT - 15), fy(ybot + PH / 2), f"box {r + 1}\n{d[:4]}-{d[4:6]}-{d[6:]}\nspeed max\n{row['vmax']:.2f} m/s",
             ha="right", va="center", fontsize=12, color=ink)

# colour bars along the bottom (speed and change scales differ per row: printed in the row label)
def cbar(x0, x1, y, cmap, norm, label, ticks=None, extend="neither"):
    cax = fig.add_axes([fx(x0), fy(y), fx(x1 - x0), fy(16)])
    cb = ColorbarBase(cax, cmap=cmap, norm=norm, orientation="horizontal", extend=extend)
    cb.set_label(label, color=ink, fontsize=12)
    if ticks is not None: cb.set_ticks(ticks); cb.set_ticklabels([f"{t:g}" for t in ticks])
yb = 50
cbar(xpos[0] + 40, xpos[0] + PW - 40, yb, dhcm, dhnorm, "hraw[1] - h (m)", [-60, -30, 0, 30, 60], "both")
cbar(xpos[1] + 40, xpos[1] + PW - 40, yb, scm, PowerNorm(0.5, 0, 1), "speed / row max (sqrt scale)", [0, 0.1, 0.25, 0.5, 1], "max")
cbar(xpos[4] + 40, xpos[4] + PW - 40, yb, dcm, Normalize(-0.03, 0.03), "speed change (m/s)", [-0.03, -0.015, 0, 0.015, 0.03], "both")
fig.savefig(f"{OUTDIR}/fjord_examples_hraw.png", dpi=100, facecolor="white")
for row in rows:
    print(row["d"], "base", np.round(row["base"], 4), {f"{k[0]}_{k[1]}": np.round(v, 4) for k, v in row["err"].items()},
          "dvecRMS", {m: round(float(np.sqrt((row["dvec"][m][~row["land"]] ** 2).mean())), 4) for m in MNAME}, "dmax", row["dmax"])
