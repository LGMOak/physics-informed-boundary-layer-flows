"""
NACA 2412 wind-tunnel Cp comparison against XFOIL (with NACA 0012 at alpha = 0 as symmetry check).

Outputs:
  - data/exp_summary.csv
  - data/exp_uncertainty.csv
  - figures/exp_fig1_cp.png
  - figures/exp_fig2_loads.png
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Configuration
SIG_ALPHA = 0.5         # Assumed manual turntable uncertainty (deg)
RPM_HEADLINE = 1000     # Headline speed (Re ~ 151,000)
RE_XFOIL = 150000       # Nearest XFOIL grid Reynolds number
RPM_REP = (600, 800, 1000)
XMAX_TAP = 0.865

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

exp = pd.read_csv("data/exp_cp.csv", dtype={"foil": str})
xf = pd.read_csv("data/xfoil_grid.csv", dtype={"foil": str})


def get_xfoil_curve(foil, alpha, surface):
    sub = xf[
        (xf["foil"] == foil)
        & np.isclose(xf["alpha"], alpha)
        & (xf["Re"] == RE_XFOIL)
        & (xf["surface"] == surface)
    ]
    return sub.sort_values("x").drop_duplicates("x")


def interp_xfoil(foil, alpha, surface, x):
    surf_name = "lower" if surface == "lower" else "upper"
    curve = get_xfoil_curve(foil, alpha, surf_name)
    return np.interp(x, curve["x"].values, curve["Cp"].values)


def estimate_repeatability(foil="2412"):
    """Estimate across-RPM repeatability beyond manometer reading uncertainty."""
    sub = exp[(exp["foil"] == foil) & (exp["rpm"].isin(RPM_REP))]
    grouped = sub.groupby(["alpha", "tap"]).agg(
        sd=("Cp", "std"),
        si=("sigma_Cp", "mean"),
    )
    var_extra = max((grouped["sd"] ** 2).mean() - (grouped["si"] ** 2).mean(), 0.0)
    return float(np.sqrt(var_extra))


S_REP = estimate_repeatability("2412")


def build_dataset(foil, s_rep=S_REP):
    """Attach XFOIL values, total uncertainty sigma_tot, and residuals to 1000 RPM taps."""
    df = exp[(exp["foil"] == foil) & (exp["rpm"] == RPM_HEADLINE)].copy()

    df["xf"] = [
        interp_xfoil(foil, a, s, x)
        for a, s, x in zip(df["alpha"], df["surface"], df["x_c"])
    ]

    # Sensitivity dCp / d(alpha) from XFOIL central difference
    dc_da = []
    for a, s, x in zip(df["alpha"], df["surface"], df["x_c"]):
        cp_plus = interp_xfoil(foil, a + 0.5, s, x)
        cp_minus = interp_xfoil(foil, a - 0.5, s, x)
        dc_da.append((cp_plus - cp_minus) / 1.0)

    df["sig_instr"] = df["sigma_Cp"]
    df["sig_alpha"] = np.abs(dc_da) * SIG_ALPHA
    df["sig_tot"] = np.sqrt(df["sig_instr"] ** 2 + df["sig_alpha"] ** 2 + s_rep ** 2)
    df["res"] = df["Cp"] - df["xf"]
    return df


def compute_cn(foil, alpha, n_mc=4000, seed=42):
    """Integrate normal force Cn over the instrumented chord (x/c <= 0.865)."""
    df = build_dataset(foil)
    g = df[np.isclose(df["alpha"], alpha)]
    up = g[g["surface"] == "upper"].sort_values("x_c")
    lo = g[g["surface"] == "lower"].sort_values("x_c")

    x = np.r_[0.0, up["x_c"].values]
    integrate = lambda cu, cl: float(np.trapezoid(np.r_[0.0, cl - cu], x))

    cn_exp = integrate(up["Cp"].values, lo["Cp"].values)

    rng = np.random.default_rng(seed)
    mc_samples = []
    for _ in range(n_mc):
        cu_draw = up["Cp"].values + rng.normal(0.0, up["sig_tot"].values)
        cl_draw = lo["Cp"].values + rng.normal(0.0, lo["sig_tot"].values)
        mc_samples.append(integrate(cu_draw, cl_draw))

    x_grid = np.linspace(0.0, XMAX_TAP, 300)
    dcp_xf = interp_xfoil(foil, alpha, "lower", x_grid) - interp_xfoil(foil, alpha, "upper", x_grid)
    cn_xf = float(np.trapezoid(dcp_xf, x_grid))

    return {
        "foil": foil,
        "alpha": alpha,
        "Cn_exp": cn_exp,
        "Cn_exp_sd": float(np.std(mc_samples)),
        "Cn_xfoil": cn_xf,
    }


def make_summary_table(foil, alphas):
    df = build_dataset(foil)
    rows = []
    for a in alphas:
        g = df[np.isclose(df["alpha"], a)]
        sub_xf = xf[
            (xf["foil"] == foil)
            & np.isclose(xf["alpha"], a)
            & (xf["Re"] == RE_XFOIL)
            ]
        cp_range = float(sub_xf["Cp"].max() - sub_xf["Cp"].min())
        rmse = float(np.sqrt((g["res"] ** 2).mean()))
        cn = compute_cn(foil, a)
        rows.append({
            "foil": foil,
            "alpha": a,
            "RMSE": rmse,
            "NRMSE_%": 100.0 * rmse / cp_range,
            "Cn_exp": cn["Cn_exp"],
            "Cn_exp_sd": cn["Cn_exp_sd"],
            "Cn_xfoil": cn["Cn_xfoil"],
        })
    return pd.DataFrame(rows)


def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    # 1. Summary & uncertainty tables
    summary_df = pd.concat([
        make_summary_table("2412", (-3.0, 0.0, 3.0)),
        make_summary_table("0012", (0.0, 2.0, 6.0)),
    ]).round(3)
    summary_df.to_csv("data/exp_summary.csv", index=False)
    print("=== Summary (1000 RPM) ===")
    print(summary_df.to_string(index=False))

    df_2412 = build_dataset("2412")
    unc_df = pd.DataFrame([
        ("Manometer reading", df_2412["sig_instr"].median()),
        ("Turntable angle (0.5 deg)", df_2412["sig_alpha"].median()),
        ("Across-RPM repeatability", S_REP),
        ("Total uncertainty (quadrature)", df_2412["sig_tot"].median()),
    ], columns=["Source", "Median_Cp_sigma"]).round(3)
    unc_df.to_csv("data/exp_uncertainty.csv", index=False)
    print("\n=== Uncertainty Budget (NACA 2412) ===")
    print(unc_df.to_string(index=False))

    # 2. Figure 1: NACA 2412 Cp profiles and residuals
    fig, axes = plt.subplots(
        2, 3, figsize=(12, 5.8),
        gridspec_kw={"height_ratios": [2.2, 1]},
        sharex=True,
    )

    for col, a in enumerate((-3.0, 0.0, 3.0)):
        g = df_2412[np.isclose(df_2412["alpha"], a)]
        ax_top, ax_bot = axes[0, col], axes[1, col]

        for surf, color, marker in (("upper", "C0", "o"), ("lower", "C3", "s")):
            curve = get_xfoil_curve("2412", a, surf)
            ax_top.plot(curve["x"], curve["Cp"], color=color, lw=1.6, label=f"XFOIL ({surf})")

            taps = g[g["surface"].isin([surf, "le"])]
            mfc = color if surf == "upper" else "white"
            ax_top.errorbar(
                taps["x_c"], taps["Cp"], taps["sig_tot"],
                fmt=marker, color=color, mfc=mfc, ms=5, capsize=3,
                label=f"Experiment ({surf})",
            )
            ax_bot.errorbar(
                taps["x_c"], taps["res"], taps["sig_tot"],
                fmt=marker, color=color, mfc=mfc, ms=5, capsize=3,
            )

        ax_top.axvspan(XMAX_TAP, 1.0, color="0.93", zorder=0, label="No taps" if col == 0 else None)
        ax_bot.axvspan(XMAX_TAP, 1.0, color="0.93", zorder=0)

        ax_top.set_ylim(1.2, -1.6)
        ax_top.set_title(f"NACA 2412, $\\alpha = {a:g}^\\circ$")
        ax_top.grid(alpha=0.3)

        ax_bot.axhline(0.0, color="k", lw=0.8)
        ax_bot.set_ylim(-0.9, 0.9)
        ax_bot.set_xlabel("$x/c$")
        ax_bot.grid(alpha=0.3)

    axes[0, 0].set_ylabel("$C_p$")
    axes[1, 0].set_ylabel("Experiment $-$ XFOIL")
    axes[0, 0].legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    fig.savefig("figures/exp_fig1_cp.png", dpi=200)
    plt.close(fig)

    # 3. Figure 2: Normal force polar (2412) and symmetry check (0012)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))

    alpha_grid = np.arange(-5.0, 7.01, 0.5)
    x_grid = np.linspace(0.0, XMAX_TAP, 300)
    cn_xf_curve = [
        np.trapezoid(
            interp_xfoil("2412", a, "lower", x_grid) - interp_xfoil("2412", a, "upper", x_grid),
            x_grid,
        )
        for a in alpha_grid
    ]

    cn_2412 = pd.DataFrame([compute_cn("2412", a) for a in (-3.0, 0.0, 3.0)])
    ax1.plot(alpha_grid, cn_xf_curve, color="0.45", lw=1.6, label="XFOIL")
    ax1.errorbar(
        cn_2412["alpha"], cn_2412["Cn_exp"], yerr=cn_2412["Cn_exp_sd"],
        fmt="o", color="C0", ms=6, capsize=4, label="Experiment",
    )
    ax1.axhline(0.0, color="k", lw=0.6)
    ax1.set_title("NACA 2412 Normal Force ($x/c \\leq 0.865$)")
    ax1.set_xlabel("Angle of attack $\\alpha$ (deg)")
    ax1.set_ylabel("$C_n$")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8.5)

    # Symmetry check: NACA 0012 at alpha = 0 deg
    df_0012 = build_dataset("0012")
    g0 = df_0012[np.isclose(df_0012["alpha"], 0.0)]
    up0 = g0[g0["surface"] == "upper"].sort_values("x_c")
    lo0 = g0[g0["surface"] == "lower"].sort_values("x_c")

    ax2.plot([-0.3, 1.0], [-0.3, 1.0], "k-", lw=0.8, label="Symmetry ($C_{p,\\mathrm{upper}} = C_{p,\\mathrm{lower}}$)")
    ax2.plot(up0["xf"], lo0["xf"], "D", color="0.45", mfc="white", ms=6, label="XFOIL")
    ax2.errorbar(
        up0["Cp"], lo0["Cp"], xerr=up0["sig_tot"], yerr=lo0["sig_tot"],
        fmt="o", color="C0", ms=5, capsize=2.5, label="Experiment",
    )
    ax2.set_title("NACA 0012 Symmetry Check ($\\alpha = 0^\\circ$)")
    ax2.set_xlabel("$C_p$ (upper)")
    ax2.set_ylabel("$C_p$ (lower)")
    ax2.set_aspect("equal")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig("figures/exp_fig2_loads.png", dpi=200)
    plt.close(fig)
    print("\nSaved data/exp_summary.csv, data/exp_uncertainty.csv, figures/exp_fig1_cp.png, and figures/exp_fig2_loads.png")


if __name__ == "__main__":
    main()