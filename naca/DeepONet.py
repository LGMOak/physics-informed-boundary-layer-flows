"""
Single-seed DeepONet surface-pressure operator G: (alpha, Re) -> Cp(x/c, surface) for NACA 2412.

Compares three models:
  1. XFOIL-only : Pretrained on dense XFOIL Cp grid.
  2. Tap-only   : Trained from scratch strictly on wind-tunnel taps.
  3. Hybrid     : XFOIL-pretrained network fine-tuned on wind-tunnel taps with
                  trailing-edge Kutta closure and Bernoulli bounds.

Outputs:
  - data/op_results.csv
  - figures/exp_fig3_operator.png
"""
import copy
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from exp_analysis import build_dataset, get_xfoil_curve, exp, S_REP, RE_XFOIL, XMAX_TAP

SEED = 111
FOIL = "2412"
XG = np.linspace(0.0, 1.0, 200)

torch.manual_seed(SEED)
np.random.seed(SEED)
device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "xpu" if torch.xpu.is_available()
    else "cpu"
)


def make_features(df, x_col="x_c"):
    alpha_norm = df["alpha"].values / 6.0
    log_re_norm = (np.log10(df["Re"].values) - 5.0) / 0.25
    xc = np.clip(df[x_col].values, 0.0, 1.0)
    surf = np.where(
        df["surface"] == "upper", 1.0,
        np.where(df["surface"] == "lower", -1.0, 0.0),
    )
    branch_x = np.column_stack([alpha_norm, log_re_norm]).astype(np.float32)
    trunk_x = np.column_stack([xc, np.sqrt(xc), surf]).astype(np.float32)
    return branch_x, trunk_x


class CpDeepONet(nn.Module):
    def __init__(self, width=48, latent=24):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Linear(2, width), nn.Tanh(),
            nn.Linear(width, width), nn.Tanh(),
            nn.Linear(width, latent),
        )
        self.trunk = nn.Sequential(
            nn.Linear(3, width), nn.Tanh(),
            nn.Linear(width, width), nn.Tanh(),
            nn.Linear(width, latent),
        )
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, b_in, t_in):
        return (self.branch(b_in) * self.trunk(t_in)).sum(dim=-1) + self.bias


def boundary_loss(model, b_coloc):
    """Enforce trailing-edge Kutta continuity, leading-edge continuity, and Cp <= 1."""
    n = b_coloc.shape[0]
    row = lambda x, s: torch.tensor([[x, x ** 0.5, s]], device=device, dtype=torch.float32).expand(n, -1)

    kutta = torch.mean((model(b_coloc, row(1.0, 1.0)) - model(b_coloc, row(1.0, -1.0))) ** 2)
    le_cont = torch.mean((model(b_coloc, row(0.0, 1.0)) - model(b_coloc, row(0.0, -1.0))) ** 2)

    x_rand = torch.rand(n, 1, device=device) ** 2
    s_rand = torch.where(torch.rand(n, 1, device=device) > 0.5, 1.0, -1.0)
    t_rand = torch.cat([x_rand, torch.sqrt(x_rand), s_rand], dim=-1)
    bernoulli = torch.mean(torch.relu(model(b_coloc, t_rand) - 1.0) ** 2)

    return kutta + le_cont + bernoulli


def train_model(
    model, b_tr, t_tr, y_tr, w_tr=None,
    epochs=1500, lr=3e-3, wd=1e-5,
    use_lbfgs=False, phys_weight=0.05,
    anchor_model=None, anchor_weight=0.0,
):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    b_t = torch.tensor(b_tr, device=device)
    t_t = torch.tensor(t_tr, device=device)
    y_t = torch.tensor(y_tr, dtype=torch.float32, device=device)
    w_t = torch.ones_like(y_t) if w_tr is None else torch.tensor(w_tr, dtype=torch.float32, device=device)
    w_t = w_t / w_t.mean()

    b_unique = torch.unique(b_t, dim=0)
    anchor = [p.detach().clone() for p in anchor_model.parameters()] if anchor_model is not None else None

    def loss_fn():
        loss = torch.mean(w_t * (model(b_t, t_t) - y_t) ** 2)
        if phys_weight > 0.0:
            loss = loss + phys_weight * boundary_loss(model, b_unique)
        if anchor is not None and anchor_weight > 0.0:
            loss = loss + anchor_weight * sum(
                torch.sum((p - p0) ** 2) for p, p0 in zip(model.parameters(), anchor)
            )
        return loss

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn()
        loss.backward()
        opt.step()
        sched.step()

    if use_lbfgs:
        lbfgs = torch.optim.LBFGS(
            model.parameters(), lr=1.0, max_iter=200,
            history_size=50, line_search_fn="strong_wolfe",
        )
        def closure():
            lbfgs.zero_grad()
            loss = loss_fn()
            loss.backward()
            return loss
        lbfgs.step(closure)

    model.eval()


@torch.no_grad()
def predict(model, b_in, t_in):
    model.eval()
    return model(torch.tensor(b_in, device=device), torch.tensor(t_in, device=device)).cpu().numpy()


def predict_chord(model, alpha, Re=RE_XFOIL):
    out = {}
    for surf in ("upper", "lower"):
        df = pd.DataFrame({"alpha": alpha, "Re": Re, "surface": surf, "x_c": XG})
        out[surf] = predict(model, *make_features(df))
    return out


def evaluate_model(model, test_taps):
    pred_taps = predict(model, *make_features(test_taps))
    rmse_taps = float(np.sqrt(np.mean((pred_taps - test_taps["Cp"].values) ** 2)))

    # Compare full-chord shape & trailing-edge Kutta gap against XFOIL at 1000 RPM
    chord_sq_err = []
    kutta_gaps = []
    for a in (-3.0, 0.0, 3.0):
        cp = predict_chord(model, a)
        xf_up = np.interp(XG, get_xfoil_curve(FOIL, a, "upper")["x"], get_xfoil_curve(FOIL, a, "upper")["Cp"])
        xf_lo = np.interp(XG, get_xfoil_curve(FOIL, a, "lower")["x"], get_xfoil_curve(FOIL, a, "lower")["Cp"])
        chord_sq_err.extend((cp["upper"] - xf_up) ** 2)
        chord_sq_err.extend((cp["lower"] - xf_lo) ** 2)
        kutta_gaps.append(abs(cp["upper"][-1] - cp["lower"][-1]))

    return {
        "HeldOut_1000RPM_Tap_RMSE": rmse_taps,
        "FullChord_XFOIL_RMSE": float(np.sqrt(np.mean(chord_sq_err))),
        "TE_Kutta_Gap": float(np.mean(kutta_gaps)),
    }


def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    # Load XFOIL grid and experimental taps (RPM >= 600)
    grid = pd.read_csv("data/xfoil_grid.csv", dtype={"foil": str})
    grid = grid[grid["foil"] == FOIL]
    b_xf, t_xf = make_features(grid, x_col="x")
    y_xf = grid["Cp"].values.astype(np.float32)

    taps_all = exp[(exp["foil"] == FOIL) & (exp["rpm"] >= 600)].copy()
    taps_all["w"] = 1.0 / (taps_all["sigma_Cp"] ** 2 + S_REP ** 2)
    taps_1000 = build_dataset(FOIL)

    # 1. Pretrain XFOIL-only DeepONet
    torch.manual_seed(SEED)
    xf_net = CpDeepONet()
    train_model(xf_net, b_xf, t_xf, y_xf, epochs=1500, lr=3e-3, wd=1e-5, use_lbfgs=True, phys_weight=0.05)

    # 2. Hold-out check: train on 600 & 800 RPM, test on unseen 1000 RPM
    tr_sub = taps_all[taps_all["rpm"] < 1000]
    b_sub, t_sub = make_features(tr_sub)
    y_sub = tr_sub["Cp"].values.astype(np.float32)
    w_sub = tr_sub["w"].values

    torch.manual_seed(SEED)
    tap_hold = CpDeepONet()
    train_model(tap_hold, b_sub, t_sub, y_sub, w_tr=w_sub, epochs=1400, lr=3e-3, wd=1e-2, phys_weight=0.0)

    hyb_hold = copy.deepcopy(xf_net)
    train_model(
        hyb_hold, b_sub, t_sub, y_sub, w_tr=w_sub,
        epochs=700, lr=8e-4, wd=2e-3, phys_weight=0.08,
        anchor_model=xf_net, anchor_weight=2e-4,
    )

    rows = []
    for name, net in (
        ("XFOIL-only DeepONet", xf_net),
        ("Tap-only DeepONet", tap_hold),
        ("Hybrid DeepONet", hyb_hold),
    ):
        metrics = evaluate_model(net, taps_1000)
        rows.append({"Model": name, **metrics})

    res_df = pd.DataFrame(rows).round(3)
    res_df.to_csv("data/op_results.csv", index=False)
    print("=== NACA 2412 DeepONet Operator Summary ===")
    print(res_df.to_string(index=False))

    # 3. Fit final models on all reliable taps (600, 800, 1000 RPM) for continuous chord profiles
    b_all, t_all = make_features(taps_all)
    y_all = taps_all["Cp"].values.astype(np.float32)
    w_all = taps_all["w"].values

    torch.manual_seed(SEED)
    tap_full = CpDeepONet()
    train_model(tap_full, b_all, t_all, y_all, w_tr=w_all, epochs=1400, lr=3e-3, wd=1e-2, phys_weight=0.0)

    hyb_full = copy.deepcopy(xf_net)
    train_model(
        hyb_full, b_all, t_all, y_all, w_tr=w_all,
        epochs=700, lr=8e-4, wd=2e-3, phys_weight=0.08,
        anchor_model=xf_net, anchor_weight=2e-4,
    )

    # 4. Figure 3: Continuous full-chord Cp predictions at 1000 RPM
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.0), sharey=True)
    styles = {
        "XFOIL-only": ("0.5", 1.4),
        "Tap-only": ("C3", 1.4),
        "Hybrid": ("C0", 2.0),
    }

    for col, a in enumerate((-3.0, 0.0, 3.0)):
        ax = axes[col]
        ax.axvspan(XMAX_TAP, 1.0, color="0.93", zorder=0, label="No taps" if col == 0 else None)

        for name, (color, lw) in styles.items():
            net = {"XFOIL-only": xf_net, "Tap-only": tap_full, "Hybrid": hyb_full}[name]
            cp = predict_chord(net, a)
            ax.plot(XG, cp["upper"], color=color, lw=lw, label=name if col == 0 else None)
            ax.plot(XG, cp["lower"], color=color, lw=lw, ls="--")

        g = taps_1000[np.isclose(taps_1000["alpha"], a)]
        for surf, marker in (("upper", "o"), ("lower", "s")):
            t = g[g["surface"].isin([surf, "le"])]
            ax.errorbar(
                t["x_c"], t["Cp"], t["sig_tot"],
                fmt=marker, color="k", mfc="k" if surf == "upper" else "white",
                ms=5, capsize=2.5,
                label="Experiment" if (col == 0 and surf == "upper") else None,
            )

        ax.set_ylim(1.2, -1.6)
        ax.set_xlabel("$x/c$")
        ax.set_title(f"$\\alpha = {a:g}^\\circ$")
        ax.grid(alpha=0.3)

    axes[0].set_ylabel("$C_p$")
    axes[0].legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    fig.savefig("figures/exp_fig3_operator.png", dpi=200)
    plt.close(fig)
    print("\nSaved data/op_results.csv and figures/exp_fig3_operator.png")


if __name__ == "__main__":
    main()