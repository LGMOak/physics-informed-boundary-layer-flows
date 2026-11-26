"""Calibrated multi-fidelity analysis of tap Cp.
   Cp_exp = s * Cp_xfoil(alpha + a0, Re, surf, x/c) + delta(x),  a0 = turntable zero offset, s = scale, delta = GP discrepancy.
   Fits with a robust loss and honest per-point sigma (manometer + alpha uncertainty). Cross-validated by alpha, tap and rpm.
   Usage: python calibrate.py [data/xfoil_grid.csv]"""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.interpolate import RegularGridInterpolator
from sklearn.gaussian_process import GaussianProcessRegressor as GPR
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C

SIG_ALPHA = 0.5          # deg, turntable reading uncertainty (assumed -- state in thesis)
XMAX_TAP = 0.865
XG = (1 - np.cos(np.linspace(0, np.pi, 160))) / 2           # cosine-spaced common x grid
exp = pd.read_csv("data/exp_cp.csv", dtype={"foil": str})
xf = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "data/xfoil_grid.csv", dtype={"foil": str})
exp["surf"] = np.where(exp.surface == "lower", -1, 1)     # LE tap (surface 'le') treated as upper, x/c=0

# ---- XFOIL surrogate: Cp(alpha, logRe, surf, x) by multilinear interpolation on the XFOIL grid ----
def build(foil):
    d = xf[xf.foil == foil]
    A, R = np.sort(d.alpha.unique()), np.sort(d.Re.unique())
    T = {}
    for s, name in ((1, "upper"), (-1, "lower")):
        T[s] = np.full((len(A), len(R), len(XG)), np.nan)
        for (a, re), g in d[d.surface == name].groupby(["alpha", "Re"]):
            g = g.sort_values("x").drop_duplicates("x")
            T[s][np.searchsorted(A, a), np.searchsorted(R, re)] = np.interp(XG, g.x, g.Cp)
    for s in T:                                   # fill unconverged/missing (alpha, Re) cells by interpolation
        for ax_ in (1, 0):
            T[s] = np.moveaxis(T[s], ax_, 0)
            for idx in np.ndindex(T[s].shape[1:]):
                col = T[s][(slice(None),) + idx]; ok = np.isfinite(col)
                if ok.any() and not ok.all(): col[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), col[ok])
            T[s] = np.moveaxis(T[s], 0, ax_)
    return A, np.log10(R), {s: RegularGridInterpolator((A, np.log10(R), XG), T[s], bounds_error=False, fill_value=None) for s in T}
MODELS = {f: build(f) for f in exp.foil.unique()}

def cp_xf(foil, alpha, Re, surf, xc):
    A, LR, I = MODELS[foil]
    alpha = np.clip(alpha, A[0], A[-1]); lr = np.clip(np.log10(Re), LR[0], LR[-1])
    out = np.empty(len(xc))
    for s in (1, -1):
        m = surf == s
        if m.any(): out[m] = I[s](np.c_[alpha[m], lr[m], xc[m]])
    return out

# ---- uncertainty: manometer sigma + alpha uncertainty propagated through dCp/dalpha ----
def add_sigma(d):
    h = 0.25
    dcp = (cp_xf_df(d, h) - cp_xf_df(d, -h)) / (2 * h)
    d["sig_eff"] = np.sqrt(d.sigma_Cp ** 2 + (dcp * SIG_ALPHA) ** 2)
def cp_xf_df(d, da=0.0, a0=0.0):
    out = np.empty(len(d))
    for f in d.foil.unique():
        m = (d.foil == f).values
        out[m] = cp_xf(f, d.alpha.values[m] + a0 + da, d.Re.values[m], d.surf.values[m], d.x_c.values[m])
    return out
add_sigma(exp)

# ---- calibration fit (shared a0 and s across foils; robust soft-L1) ----
def fit(d):
    r = lambda p: (d.Cp.values - p[1] * cp_xf_df(d, a0=p[0])) / d.sig_eff.values
    sol = least_squares(r, [0.0, 1.0], loss="soft_l1", f_scale=1.5, bounds=([-4, 0.5], [4, 1.5]))
    J = sol.jac; cov = np.linalg.pinv(J.T @ J); return sol.x, np.sqrt(np.diag(cov))

def fit_gp(d, p):
    res = d.Cp.values - p[1] * cp_xf_df(d, a0=p[0])
    k = C(0.1, (1e-3, 1)) * RBF([0.3, 1.0, 3.0], (0.05, 10)) + WhiteKernel(0.01, (1e-4, 1))
    X = np.c_[d.x_c, d.surf, d.alpha / 6]
    g = GPR(k, alpha=0.5 * d.sig_eff.values ** 2, normalize_y=False, n_restarts_optimizer=2, random_state=0).fit(X, res)
    return g

def predict(train, test, kind):
    if kind == "XFOIL (raw)": return cp_xf_df(test)
    p, _ = fit(train)
    base = p[1] * cp_xf_df(test, a0=p[0])
    if kind == "XFOIL calibrated": return base
    g = fit_gp(train, p)
    return base + g.predict(np.c_[test.x_c, test.surf, test.alpha / 6])
KINDS = ["XFOIL (raw)", "XFOIL calibrated", "Calibrated + GP discrepancy"]

# ---- cross-validation ----
def split_iter(d, scheme):
    key = {"leave-one-alpha-out": ["foil", "alpha"], "leave-one-tap-out": ["tap"], "leave-one-rpm-out": ["rpm"]}[scheme]
    for k, g in d.groupby(key):
        yield g, d.drop(g.index)

use = exp[exp.rpm >= 600].copy()            # 400 rpm: sigma_Cp ~0.25, carries almost no information
rows = []
for scheme in ("leave-one-alpha-out", "leave-one-tap-out", "leave-one-rpm-out"):
    pred = {k: pd.Series(np.nan, index=use.index) for k in KINDS}
    for te, tr in split_iter(use, scheme):
        for k in KINDS: pred[k].loc[te.index] = predict(tr, te, k)
    for k in KINDS:
        e = (use.Cp - pred[k]).values
        rows.append(dict(scheme=scheme, model=k, RMSE=np.sqrt(np.nanmean(e**2)),
                         z=np.sqrt(np.nanmean((e / use.sig_eff) ** 2)),
                         RMSE_LE=np.sqrt(np.nanmean(e[(use.x_c <= 0.1).values] ** 2)),
                         RMSE_aft=np.sqrt(np.nanmean(e[(use.x_c >= 0.5).values] ** 2))))
cv = pd.DataFrame(rows).round(3); cv.to_csv("data/cv_calibrated.csv", index=False)
print("noise floor (RMS sigma_Cp):", round(float(np.sqrt((use.sigma_Cp**2).mean())), 3), " incl. alpha unc.:", round(float(np.sqrt((use.sig_eff**2).mean())), 3))
print(cv.to_string(index=False))

# ---- calibration parameters, with bootstrap CI over runs; also per foil ----
p, se = fit(use); print(f"\nGlobal: a0 = {p[0]:+.2f} +/- {se[0]:.2f} deg, scale s = {p[1]:.3f} +/- {se[1]:.3f}")
runs = use.groupby(["foil", "alpha", "rpm"]).ngroup(); rng = np.random.default_rng(0); bs = []
for _ in range(100):
    pick = rng.choice(runs.unique(), runs.nunique()); b = pd.concat([use[runs == r] for r in pick]); bs.append(fit(b)[0])
bs = np.array(bs); print(f"Bootstrap (runs): a0 = {bs[:,0].mean():+.2f} [{np.percentile(bs[:,0],2.5):+.2f},{np.percentile(bs[:,0],97.5):+.2f}]  s = {bs[:,1].mean():.3f} [{np.percentile(bs[:,1],2.5):.3f},{np.percentile(bs[:,1],97.5):.3f}]")
for f, g in use.groupby("foil"): q, s_ = fit(g); print(f"  NACA {f}: a0 = {q[0]:+.2f} +/- {s_[0]:.2f}, s = {q[1]:.3f}")
use["Cp_cal"] = p[1] * cp_xf_df(use, a0=p[0]); use["Cp_raw"] = cp_xf_df(use)

# ================= FIGURES =================
# Fig 1: load distribution dCp = Cp_lower - Cp_upper at matched tap pairs. One panel per (foil, alpha); 1000 rpm only.
def pairs(d):
    u, l = d[d.surface == "upper"].set_index("x_c"), d[d.surface == "lower"].set_index("x_c")
    ix = u.index.intersection(l.index)
    return ix.values, (l.loc[ix, "Cp"] - u.loc[ix, "Cp"]).values, np.hypot(l.loc[ix, "sig_eff"], u.loc[ix, "sig_eff"]).values
def dcp_xf(foil, alpha, Re, x, a0=0.0, s=1.0):
    n = len(x); f = lambda surf: s * cp_xf(foil, np.full(n, alpha + a0), np.full(n, Re), np.full(n, surf), x)
    return f(-1) - f(1)
cases = [(f, a) for f in ("0012", "2412") for a in sorted(use[use.foil == f].alpha.unique())]
fig, ax = plt.subplots(2, 3, figsize=(11, 6), sharex=True); xs = np.linspace(0.005, 0.99, 200)
for a_, (f, al) in zip(ax.ravel(), cases):
    g = use[(use.foil == f) & (use.alpha == al)]
    for rpm, c, mk in ((800, "C2", "s"), (1000, "C0", "o")):
        h = g[g.rpm == rpm]
        if len(h):
            x, dc, sg = pairs(h); a_.errorbar(x, dc, sg, fmt=mk, color=c, ms=4, capsize=2, label=f"experiment {rpm} rpm")
    Re = g[g.rpm == 1000].Re.iloc[0]
    a_.plot(xs, dcp_xf(f, al, Re, xs), color="0.5", lw=1.5, label="XFOIL (nominal alpha)")
    a_.plot(xs, dcp_xf(f, al, Re, xs, p[0], p[1]), color="C3", lw=1.8, label=f"XFOIL calibrated (a0={p[0]:+.2f} deg)")
    a_.axvspan(XMAX_TAP, 1, color="0.92"); a_.set_title(f"NACA {f}, alpha={al:g} deg", fontsize=10); a_.grid(alpha=.3)
    a_.axhline(0, color="k", lw=.5)
for a_ in ax[1]: a_.set_xlabel("x/c")
for a_ in ax[:, 0]: a_.set_ylabel(r"$\Delta C_p = C_{p,lower} - C_{p,upper}$")
ax[0, 0].legend(fontsize=7); fig.suptitle("Chordwise load: experiment vs XFOIL (grey band = beyond last tap)"); fig.tight_layout(); fig.savefig("figures/dcp_load.png", dpi=200); plt.close(fig)

# Fig 2: standardised residuals vs x/c, raw vs calibrated
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for a_, col, ttl in zip(ax, ("Cp_raw", "Cp_cal"), ("XFOIL raw", "XFOIL calibrated")):
    for f, mk in (("0012", "o"), ("2412", "s")):
        g = use[use.foil == f]; sc = a_.scatter(g.x_c, (g.Cp - g[col]) / g.sig_eff, c=g.alpha, cmap="coolwarm", marker=mk, s=22, vmin=-6, vmax=6, edgecolor="k", lw=.3, label=f"NACA {f}")
    a_.axhspan(-2, 2, color="0.9"); a_.axhline(0, color="k", lw=.6); a_.set_title(ttl); a_.set_xlabel("x/c"); a_.grid(alpha=.3)
    a_.text(.02, .95, f"RMS z = {np.sqrt(np.mean(((use.Cp-use[col])/use.sig_eff)**2)):.2f}", transform=a_.transAxes, va="top")
ax[0].set_ylabel(r"(exp $-$ model)/$\sigma_{eff}$"); ax[0].legend(fontsize=8); fig.colorbar(sc, ax=ax, label="alpha (deg)", shrink=.9)
fig.savefig("figures/residuals.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# Fig 3: CV heatmap (z-score = RMSE/sigma_eff; 1 = at the noise floor)
pv = cv.pivot(index="model", columns="scheme", values="z").loc[KINDS]
fig, a_ = plt.subplots(figsize=(6.5, 2.6)); im = a_.imshow(pv.values, cmap="viridis_r", vmin=1, vmax=max(3, pv.values.max()))
a_.set_xticks(range(3), pv.columns, fontsize=8); a_.set_yticks(range(3), pv.index, fontsize=8)
for i in range(3):
    for j in range(3): a_.text(j, i, f"{pv.values[i,j]:.2f}", ha="center", va="center", color="w", fontsize=10)
fig.colorbar(im, label="held-out RMSE / sigma_eff"); fig.tight_layout(); fig.savefig("figures/cv_heatmap.png", dpi=200); plt.close(fig)

# Fig 4: Cn vs alpha. Symmetry test for the offset a0.
Re0 = 150000; al = np.linspace(-5, 7, 60)
cn = lambda f, a, a0=0, s=1: np.trapezoid(dcp_xf(f, a, Re0, xs, a0, s), xs) if hasattr(np, "trapezoid") else np.trapz(dcp_xf(f, a, Re0, xs, a0, s), xs)
fig, a_ = plt.subplots(figsize=(6, 4))
for f, c in (("0012", "C0"), ("2412", "C1")):
    a_.plot(al, [cn(f, a) for a in al], color=c, lw=1.5, label=f"XFOIL {f}")
    a_.plot(al, [cn(f, a, p[0], p[1]) for a in al], color=c, ls="--", lw=1.5, label=f"calibrated {f}")
    g = use[(use.foil == f) & (use.rpm == 1000)]
    pts = [(a, np.trapezoid(*(lambda x, dc, s: (dc, x))(*pairs(h)))) for a, h in g.groupby("alpha") if len(pairs(h)[0]) > 2]
    a_.plot(*zip(*pts), "o", color=c, mfc="none", ms=7, label=f"tap-integrated {f} (<=0.865 only)")
a_.axhline(0, color="k", lw=.5); a_.axvline(0, color="k", lw=.5); a_.set_xlabel("alpha (deg)"); a_.set_ylabel("Cn"); a_.grid(alpha=.3); a_.legend(fontsize=7)
fig.tight_layout(); fig.savefig("figures/cn_vs_alpha.png", dpi=200); plt.close(fig)
print("figures written")