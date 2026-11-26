"""Overlay experimental taps vs inviscid panel method (+ XFOIL if data/xfoil_cp.csv exists). Writes figures/ and data/errors.csv."""
import os, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from panel import solve, cp_at
d = pd.read_csv("data/exp_cp.csv", dtype={"foil": str})
xf = pd.read_csv("data/xfoil_cp.csv", dtype={"foil": str}) if os.path.exists("data/xfoil_cp.csv") else None
d["x"], d["y"] = d.x_mm / 90.0, d.y_mm / 90.0
d["Cp_panel"] = np.nan
for (foil, al), g in d.groupby(["foil", "alpha"]):
    d.loc[g.index, "Cp_panel"] = cp_at(solve(foil, al), g.x.values, g.y.values)
if xf is not None:
    d["Cp_xfoil"] = np.nan
    for (foil, al, rpm), g in d.groupby(["foil", "alpha", "rpm"]):
        s = xf[(xf.foil == foil) & (xf.alpha == al) & (xf.rpm == rpm)]
        if len(s):
            vals = []
            for surf, xc in zip(g.surface, g.x_c):
                sub = s[s.surface == ("lower" if surf == "lower" else "upper")].sort_values("x")
                vals.append(np.interp(xc, sub.x.values, sub.Cp.values))
            d.loc[g.index, "Cp_xfoil"] = vals
d["err_panel"] = d.Cp - d.Cp_panel
cols = ["err_panel"] + (["Cp_xfoil"] if xf is not None else [])
if xf is not None: d["err_xfoil"] = d.Cp - d.Cp_xfoil
rms = lambda s: np.sqrt(np.nanmean(s**2))
summ = d.groupby(["foil", "alpha", "rpm"]).agg(Re=("Re", "first"), sigma=("sigma_Cp", "median"), rmse_panel=("err_panel", rms),
        **({"rmse_xfoil": ("err_xfoil", rms)} if xf is not None else {})).round(3)
print(summ.to_string()); summ.to_csv("data/errors.csv")

for foil, gf in d.groupby("foil"):
    als = sorted(gf.alpha.unique())
    fig, ax = plt.subplots(1, len(als), figsize=(5 * len(als), 4.2), squeeze=False, sharey=True)
    for a, al in zip(ax[0], als):
        r = solve(foil, al)
        i_le = np.argmin(r["xc"])
        a.plot(r["xc"][:i_le + 1], r["Cp"][:i_le + 1], "k-", lw=1, label="panel (upper)")
        a.plot(r["xc"][i_le:], r["Cp"][i_le:], "k--", lw=1, label="panel (lower)")

        if xf is not None:
            s_xf = xf[(xf.foil == foil) & (xf.alpha == al) & (xf.rpm == gf.rpm.max())]
            for surf, ls in [("upper", "-"), ("lower", "--")]:
                sub_xf = s_xf[s_xf.surface == surf].sort_values("x")
                lbl = f"XFOIL ({int(gf.rpm.max())} rpm)" if surf == "upper" else None
                a.plot(sub_xf.x, sub_xf.Cp, color="0.45", ls=ls, lw=1.4, label=lbl)

        for (rpm, g), c in zip(gf[gf.alpha == al].groupby("rpm"), ["C3", "C1", "C2", "C0"]):
            up = g[g.surface != "lower"]
            lo = g[g.surface == "lower"]
            a.errorbar(up.x_c, up.Cp, up.sigma_Cp, fmt="o", ms=4, color=c, capsize=2, alpha=0.85,
                       label=f"{int(rpm)} rpm (Re~{g.Re.iloc[0]/1e3:.0f}k)")
            a.errorbar(lo.x_c, lo.Cp, lo.sigma_Cp, fmt="s", ms=4, color=c, mfc="none", capsize=2, alpha=0.85)

        a.set_title(f"NACA {foil}, $\\alpha$={al:g}°")
        a.set_xlabel("x/c")
        a.grid(alpha=0.3)
        a.set_ylim(1.3, -3.2 if foil == "0012" and al > 4 else -1.8)
    ax[0, 0].set_ylabel("$C_p$")
    ax[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"figures/cp_{foil}.png", dpi=170)
    plt.close(fig)
d.to_csv("data/exp_cp_compared.csv", index=False)