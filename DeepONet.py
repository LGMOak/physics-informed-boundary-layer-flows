"""
Hybrid Multi-Fidelity DeepONet Surface-Pressure Operator:
    G: (alpha, log10(Re)) -> Cp(surface, x/c)

Compares:
  1. XFOIL DeepONet (Zero-Shot): AdamW + Strong-Wolfe L-BFGS on dense XFOIL Cp.
  2. Purely Data-Driven DeepONet: Trained strictly on sparse taps (1/sigma_Cp^2 weighted).
  3. Hybrid Multi-Fidelity DeepONet: XFOIL-pretrained + L2-anchored tap fine-tuning
     with trailing-edge Kutta continuity, leading-edge continuity, and Bernoulli bounds.
  4. RBF Gaussian Process Baseline: Non-neural heteroscedastic kernel regression.
"""
import copy
import os
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel

warnings.filterwarnings("ignore")

SEEDS = [11, 22, 33, 44, 55]
XMAX_TAP = 0.865
device = torch.device("cuda" if torch.cuda.is_available() else
                      "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu")
print(f"Training on {device}")


def make_features(df, x_col="x_c"):
    """Map (alpha, Re, surface, x/c) to normalized branch and trunk inputs."""
    alpha_norm = df["alpha"].values / 6.0
    log_re_norm = (np.log10(df["Re"].values) - 5.0) / 0.25
    xc = np.clip(df[x_col].values, 0.0, 1.0)
    surf = np.where(df["surface"] == "upper", 1.0,
                    np.where(df["surface"] == "lower", -1.0, 0.0))
    branch_x = np.column_stack([alpha_norm, log_re_norm]).astype(np.float32)
    trunk_x = np.column_stack([xc, np.sqrt(xc), surf]).astype(np.float32)
    return branch_x, trunk_x


class CpDeepONet(nn.Module):
    def __init__(self, branch_in=2, trunk_in=3, width=48, latent=24):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Linear(branch_in, width), nn.Tanh(),
            nn.Linear(width, width), nn.Tanh(),
            nn.Linear(width, latent),
        )
        self.trunk = nn.Sequential(
            nn.Linear(trunk_in, width), nn.Tanh(),
            nn.Linear(width, width), nn.Tanh(),
            nn.Linear(width, latent),
        )
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, b_in, t_in):
        return (self.branch(b_in) * self.trunk(t_in)).sum(dim=-1) + self.bias


def boundary_physics_loss(model, b_coloc):
    """Enforce trailing-edge Kutta continuity, leading-edge continuity, and Bernoulli Cp <= 1."""
    n = b_coloc.shape[0]
    # 1. Trailing-edge Kutta continuity: Cp_upper(1) == Cp_lower(1)
    t_te_up = torch.tensor([[1.0, 1.0, 1.0]], device=device).expand(n, -1)
    t_te_lo = torch.tensor([[1.0, 1.0, -1.0]], device=device).expand(n, -1)
    kutta_loss = torch.mean((model(b_coloc, t_te_up) - model(b_coloc, t_te_lo)) ** 2)

    # 2. Leading-edge contour continuity: Cp_upper(0) == Cp_lower(0) == Cp_le(0)
    t_le_up = torch.tensor([[0.0, 0.0, 1.0]], device=device).expand(n, -1)
    t_le_lo = torch.tensor([[0.0, 0.0, -1.0]], device=device).expand(n, -1)
    t_le_0 = torch.tensor([[0.0, 0.0, 0.0]], device=device).expand(n, -1)
    le_loss = 0.5 * (
        torch.mean((model(b_coloc, t_le_up) - model(b_coloc, t_le_lo)) ** 2)
        + torch.mean((model(b_coloc, t_le_up) - model(b_coloc, t_le_0)) ** 2)
    )

    # 3. Incompressible Bernoulli ceiling: Cp <= 1.0 everywhere
    x_rand = torch.rand(n, 1, device=device) ** 2
    s_rand = torch.where(torch.rand(n, 1, device=device) > 0.5, 1.0, -1.0)
    t_rand = torch.cat([x_rand, torch.sqrt(x_rand), s_rand], dim=-1)
    bernoulli_loss = torch.mean(torch.relu(model(b_coloc, t_rand) - 1.0) ** 2)

    return kutta_loss + le_loss + bernoulli_loss


def train_model(model, b_tr, t_tr, y_tr, w_tr=None,
                adam_epochs=1500, lr=3e-3, wd=1e-5,
                use_lbfgs=False, lbfgs_steps=200,
                phys_weight=0.05, anchor_model=None, anchor_weight=0.0,
                label="", log_every=500):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=adam_epochs, eta_min=1e-4)

    b_t = torch.tensor(b_tr, device=device)
    t_t = torch.tensor(t_tr, device=device)
    y_t = torch.tensor(y_tr, dtype=torch.float32, device=device)
    if w_tr is None:
        w_t = torch.ones_like(y_t)
    else:
        w_t = torch.tensor(w_tr, dtype=torch.float32, device=device)
        w_t = w_t / w_t.mean()

    b_unique = torch.unique(b_t, dim=0)
    anchor_params = [p.detach().clone() for p in anchor_model.parameters()] if anchor_model is not None else None

    def total_loss():
        pred = model(b_t, t_t)
        data_l = torch.mean(w_t * (pred - y_t) ** 2)
        loss = data_l
        if phys_weight > 0.0:
            loss = loss + phys_weight * boundary_physics_loss(model, b_unique)
        if anchor_params is not None and anchor_weight > 0.0:
            anc = sum(torch.sum((p - p0) ** 2) for p, p0 in zip(model.parameters(), anchor_params))
            loss = loss + anchor_weight * anc
        return loss, data_l

    model.train()
    for ep in range(1, adam_epochs + 1):
        opt.zero_grad()
        loss, data_l = total_loss()
        loss.backward()
        opt.step()
        sched.step()
        if label and (ep == 1 or ep % log_every == 0 or ep == adam_epochs):
            print(f"  [{label}] Adam {ep:4d}/{adam_epochs} | data MSE = {data_l.item():.5f}")

    if use_lbfgs:
        lbfgs = torch.optim.LBFGS(
            model.parameters(), lr=1.0, max_iter=lbfgs_steps,
            history_size=50, line_search_fn="strong_wolfe"
        )
        def closure():
            lbfgs.zero_grad()
            loss, _ = total_loss()
            loss = loss + wd * sum(torch.sum(p ** 2) for p in model.parameters()) / len(y_t)
            loss.backward()
            return loss
        lbfgs.step(closure)
        if label:
            _, data_l = total_loss()
            print(f"  [{label}] Post-LBFGS ({lbfgs_steps} iters) | data MSE = {data_l.item():.5f}")

    model.eval()


@torch.no_grad()
def predict_net(model, b_in, t_in):
    model.eval()
    return model(torch.tensor(b_in, device=device), torch.tensor(t_in, device=device)).cpu().numpy()


def eval_surface_loads(model, alpha, Re):
    """Return truncated Cn (0..0.865), full-chord Cn (0..1), and trailing-edge Kutta gap."""
    x_full = np.linspace(0.0, 1.0, 200)
    x_trunc = np.linspace(0.0, XMAX_TAP, 174)
    df_up = pd.DataFrame({"alpha": alpha, "Re": Re, "surface": "upper", "x_c": x_full})
    df_lo = pd.DataFrame({"alpha": alpha, "Re": Re, "surface": "lower", "x_c": x_full})
    cp_up = predict_net(model, *make_features(df_up))
    cp_lo = predict_net(model, *make_features(df_lo))
    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    cn_full = float(trapz(cp_lo - cp_up, x_full))
    cn_trunc = float(trapz(np.interp(x_trunc, x_full, cp_lo - cp_up), x_trunc))
    kutta_gap = float(abs(cp_up[-1] - cp_lo[-1]))
    return cn_trunc, cn_full, kutta_gap


def compute_empirical_cn(exp_df, xf_df):
    """Compare empirical 5-tap Cn against XFOIL truncated (<=0.865) and full-chord (0..1) Cn."""
    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    rows = []
    for (foil, alpha, rpm), g in exp_df.groupby(["foil", "alpha", "rpm"]):
        up = g[g.surface == "upper"].sort_values("x_c")
        lo = g[g.surface == "lower"].sort_values("x_c")
        xc = up["x_c"].values
        dcp = lo["Cp"].values - up["Cp"].values
        cn_5tap = float(trapz(dcp, xc))

        s_xf = xf_df[(xf_df.foil == foil) & (xf_df.alpha == alpha) & (xf_df.rpm == rpm)]
        xf_up = s_xf[s_xf.surface == "upper"].sort_values("x")
        xf_lo = s_xf[s_xf.surface == "lower"].sort_values("x")
        x_trunc = np.linspace(0.0, XMAX_TAP, 174)
        x_full = np.linspace(0.0, 1.0, 200)
        cn_xf_trunc = float(trapz(
            np.interp(x_trunc, xf_lo["x"].values, xf_lo["Cp"].values)
            - np.interp(x_trunc, xf_up["x"].values, xf_up["Cp"].values), x_trunc
        ))
        cn_xf_full = float(trapz(
            np.interp(x_full, xf_lo["x"].values, xf_lo["Cp"].values)
            - np.interp(x_full, xf_up["x"].values, xf_up["Cp"].values), x_full
        ))
        rows.append({
            "foil": foil, "alpha": alpha, "rpm": int(rpm), "Re": round(g["Re"].iloc[0], 0),
            "Cn_exp_5tap": round(cn_5tap, 3),
            "Cn_xf_trunc_0.865": round(cn_xf_trunc, 3),
            "Cn_xf_full_1.0": round(cn_xf_full, 3),
        })
    return pd.DataFrame(rows)


def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    exp_df = pd.read_csv("data/exp_cp.csv", dtype={"foil": str})
    xf_df = pd.read_csv("data/xfoil_cp.csv", dtype={"foil": str})

    cn_df = compute_empirical_cn(exp_df, xf_df)
    cn_df.to_csv("data/cn_summary.csv", index=False)
    print("=== Integrated Cn: Instrumented Domain (<=0.865) vs Full Chord (1000 RPM) ===")
    print(cn_df[cn_df.rpm == 1000].to_string(index=False))

    cv_rows = []
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.8), sharey="row")

    for row_idx, foil in enumerate(["2412", "0012"]):
        print(f"\n==================== FOIL {foil} ====================")
        ef = exp_df[exp_df.foil == foil].copy()
        xf = xf_df[xf_df.foil == foil].copy()
        b_xf, t_xf = make_features(xf, x_col="x")
        y_xf = xf["Cp"].values.astype(np.float32)

        for hold_rpm in [800.0, 1000.0]:
            tr_df = ef[ef.rpm != hold_rpm]
            te_df = ef[ef.rpm == hold_rpm]
            b_tr, t_tr = make_features(tr_df)
            y_tr = tr_df["Cp"].values.astype(np.float32)
            w_tr = 1.0 / (tr_df["sigma_Cp"].values ** 2)
            b_te, t_te = make_features(te_df)
            y_te = te_df["Cp"].values
            cp_rng = xf[xf.rpm == hold_rpm]["Cp"].max() - xf[xf.rpm == hold_rpm]["Cp"].min()

            # Classical GP baseline
            X_tr_gp = np.hstack([b_tr, t_tr])
            X_te_gp = np.hstack([b_te, t_te])
            kernel = ConstantKernel(1.0) * RBF(length_scale=[0.5, 0.5, 0.25, 0.25, 0.5])
            gp = GaussianProcessRegressor(kernel=kernel, alpha=(tr_df["sigma_Cp"].values ** 2), random_state=42)
            gp.fit(X_tr_gp, y_tr)
            pred_gp = gp.predict(X_te_gp)
            rmse_gp = float(np.sqrt(np.mean((pred_gp - y_te) ** 2)))
            cv_rows.append({
                "foil": foil, "holdout_rpm": int(hold_rpm), "model": "GP Baseline (Data-Driven)",
                "RMSE_mean": round(rmse_gp, 3), "RMSE_std": 0.0,
                "NRMSE_mean_%": round(100 * rmse_gp / cp_rng, 1), "NRMSE_std_%": 0.0,
                "Kutta_gap": np.nan, "Cn_trunc": np.nan, "Cn_full": np.nan,
            })

            metrics = {m: {"rmse": [], "nrmse": [], "kutta": [], "cn_tr": [], "cn_fl": []} for m in [
                "XFOIL DeepONet (Zero-Shot)",
                "Purely Data-Driven DeepONet",
                "Hybrid Multi-Fidelity DeepONet",
            ]}
            rep_models = {}

            for s_idx, seed in enumerate(SEEDS):
                torch.manual_seed(seed)
                np.random.seed(seed)
                lbl = f"{foil} seed={seed}" if (hold_rpm == 1000.0 and s_idx == 0) else ""

                # 1. XFOIL Pretrain (AdamW + L-BFGS + Boundary BCs)
                xf_net = CpDeepONet()
                train_model(xf_net, b_xf, t_xf, y_xf, adam_epochs=1500, lr=3e-3, wd=1e-5,
                            use_lbfgs=True, lbfgs_steps=200, phys_weight=0.05, label=lbl)

                # 2. Purely Data-Driven DeepONet (no Kutta/XFOIL prior, tap-only)
                torch.manual_seed(seed)
                tap_net = CpDeepONet()
                train_model(tap_net, b_tr, t_tr, y_tr, w_tr=w_tr, adam_epochs=1400, lr=3e-3, wd=1e-2,
                            use_lbfgs=False, phys_weight=0.0)

                # 3. Hybrid Multi-Fidelity DeepONet (XFOIL + L2 Anchor + Kutta/LE/Bernoulli BCs)
                ft_net = copy.deepcopy(xf_net)
                train_model(ft_net, b_tr, t_tr, y_tr, w_tr=w_tr, adam_epochs=700, lr=8e-4, wd=2e-3,
                            use_lbfgs=False, phys_weight=0.08,
                            anchor_model=xf_net, anchor_weight=2e-4)

                al_max = te_df["alpha"].max()
                re_val = te_df["Re"].iloc[0]
                for m_name, net in [
                    ("XFOIL DeepONet (Zero-Shot)", xf_net),
                    ("Purely Data-Driven DeepONet", tap_net),
                    ("Hybrid Multi-Fidelity DeepONet", ft_net),
                ]:
                    pr = predict_net(net, b_te, t_te)
                    rmse = float(np.sqrt(np.mean((pr - y_te) ** 2)))
                    cn_tr, cn_fl, kg = eval_surface_loads(net, al_max, re_val)
                    metrics[m_name]["rmse"].append(rmse)
                    metrics[m_name]["nrmse"].append(100.0 * rmse / cp_rng)
                    metrics[m_name]["kutta"].append(kg)
                    metrics[m_name]["cn_tr"].append(cn_tr)
                    metrics[m_name]["cn_fl"].append(cn_fl)

                if hold_rpm == 1000.0 and s_idx == 0:
                    rep_models = {"zs": xf_net, "tap": tap_net, "ft": ft_net}

            for m_name, v in metrics.items():
                cv_rows.append({
                    "foil": foil, "holdout_rpm": int(hold_rpm), "model": m_name,
                    "RMSE_mean": round(float(np.mean(v["rmse"])), 3),
                    "RMSE_std": round(float(np.std(v["rmse"])), 3),
                    "NRMSE_mean_%": round(float(np.mean(v["nrmse"])), 1),
                    "NRMSE_std_%": round(float(np.std(v["nrmse"])), 1),
                    "Kutta_gap": round(float(np.mean(v["kutta"])), 3),
                    "Cn_trunc": round(float(np.mean(v["cn_tr"])), 3),
                    "Cn_full": round(float(np.mean(v["cn_fl"])), 3),
                })

            if hold_rpm == 1000.0:
                als = sorted(te_df.alpha.unique())
                x_grid = np.linspace(0.0, 1.0, 160)
                re_val = te_df["Re"].iloc[0]
                for col_idx, al in enumerate(als):
                    ax = axes[row_idx, col_idx]
                    ax.axvspan(XMAX_TAP, 1.0, color="0.93", label="No taps (>0.865)" if (row_idx == 0 and col_idx == 0) else None)
                    g_al = te_df[te_df.alpha == al]
                    up_t = g_al[g_al.surface != "lower"]
                    lo_t = g_al[g_al.surface == "lower"]
                    ax.errorbar(up_t.x_c, up_t.Cp, up_t.sigma_Cp, fmt="ko", ms=4.5, capsize=2, label="Exp (upper)")
                    ax.errorbar(lo_t.x_c, lo_t.Cp, lo_t.sigma_Cp, fmt="ks", ms=4.5, mfc="white", capsize=2, label="Exp (lower)")

                    for surf, ls in [("upper", "-"), ("lower", "--")]:
                        gdf = pd.DataFrame({"alpha": al, "Re": re_val, "surface": surf, "x_c": x_grid})
                        bg, tg = make_features(gdf)
                        ax.plot(x_grid, predict_net(rep_models["zs"], bg, tg), color="0.55", ls=ls, lw=1.2,
                                label="XFOIL DeepONet (ZS)" if surf == "upper" else None)
                        ax.plot(x_grid, predict_net(rep_models["ft"], bg, tg), color="C0", ls=ls, lw=1.9,
                                label="Hybrid Multi-Fidelity" if surf == "upper" else None)
                        ax.plot(x_grid, predict_net(rep_models["tap"], bg, tg), color="C3", ls=ls, lw=1.3, alpha=0.85,
                                label="Data-Driven (Tap-Only)" if surf == "upper" else None)

                    ax.set_title(f"NACA {foil}, $\\alpha={al:g}^\\circ$ (Held-out 1000 RPM)")
                    ax.set_xlabel("$x/c$")
                    if col_idx == 0:
                        ax.set_ylabel("$C_p$")
                    ax.set_ylim(1.25, -2.8 if foil == "0012" else -1.6)
                    ax.grid(alpha=0.25)
                    if row_idx == 0 and col_idx == 0:
                        ax.legend(fontsize=7, loc="lower right")

    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv("data/operator_cv_results.csv", index=False)
    print("\n=== 5-Seed Leave-One-RPM-Out Hybrid vs Data-Driven Benchmark ===")
    print(cv_df.to_string(index=False))

    fig.tight_layout()
    fig.savefig("figures/operator_profiles.png", dpi=170)
    plt.close(fig)
    print("\nSaved data/cn_summary.csv, data/operator_cv_results.csv, and figures/operator_profiles.png")


if __name__ == "__main__":
    main()