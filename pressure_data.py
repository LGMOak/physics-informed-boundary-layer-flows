import numpy as np
import matplotlib.pyplot as plt
import torch
from naca_pinn import load_wall_pressure_values, OPENFOAM_SURFACE

def diagnose_exact_wall_pressure():
    # Load exact CFD points
    x_cfd, y_cfd, p_cfd = load_wall_pressure_values(OPENFOAM_SURFACE)

    # Convert to numpy for matplotlib and diagnostics
    x_np = x_cfd.cpu().detach().numpy().flatten()
    y_np = y_cfd.cpu().detach().numpy().flatten()
    p_np = p_cfd.cpu().detach().numpy().flatten()

    print(f"p_cfd stats: min={p_np.min():.4f} max={p_np.max():.4f} "
          f"mean={p_np.mean():.4f} std={p_np.std():.4f}")

    # Sort strictly by the angular parameter to inspect consecutive points
    # Branch cut at x=0.5 (mid-chord) so the LE (x=0) and TE (x=1) are continuous
    theta = np.arctan2(y_np, 0.5 - x_np)
    order = np.argsort(theta)

    x_sorted = x_np[order]
    y_sorted = y_np[order]
    p_sorted = p_np[order]

    # Calculate physical jumps
    dp = np.abs(np.diff(p_sorted))
    jump_thresh = np.percentile(dp, 99)
    suspect_idx = np.where(dp > jump_thresh)[0]

    print(f"\n99th percentile point-to-point |dP|: {jump_thresh:.4f}")
    print(f"Points flagged as suspect jumps: {len(suspect_idx)}")

    for i in suspect_idx[:10]:
        print(f"  x={x_sorted[i]:.4f} -> x={x_sorted[i+1]:.4f} | "
              f"p={p_sorted[i]:.4f} -> p={p_sorted[i+1]:.4f} | jump={dp[i]:.4f}")

    # Plotting
    fig, axes = plt.subplots(3, 1, figsize=(10, 12))

    # 1. Overlay
    axes[0].scatter(x_sorted, p_sorted, s=4)
    if len(suspect_idx) > 0:
        axes[0].scatter(x_sorted[suspect_idx], p_sorted[suspect_idx], color='red', s=30, label='suspect jump', zorder=5)
    axes[0].set_xlabel('x')
    axes[0].set_ylabel('p_cfd')
    axes[0].legend()
    axes[0].set_title('Exact CFD Wall Pressure vs x')

    # 2. Distance from LE
    dist_from_le = np.abs(x_np)
    axes[1].scatter(dist_from_le, p_np, s=4)
    axes[1].set_xlabel('distance from LE (|x|)')
    axes[1].set_ylabel('p_cfd')
    axes[1].set_title('p_cfd vs distance from LE')

    # 3. TE Zoom
    te_zoom_mask = x_np > 0.95
    upper_mask = te_zoom_mask & (y_np >= 0)
    lower_mask = te_zoom_mask & (y_np < 0)
    dist_from_te = np.abs(x_np - 1.0)

    axes[2].scatter(dist_from_te[upper_mask], p_np[upper_mask], s=10, color='tab:blue', label='upper surface')
    axes[2].scatter(dist_from_te[lower_mask], p_np[lower_mask], s=10, color='tab:orange', label='lower surface')
    axes[2].set_xlabel('distance from TE (|x - 1|)')
    axes[2].set_ylabel('p_cfd')
    axes[2].set_title('Exact CFD TE zoom, split by surface')
    axes[2].legend()
    axes[2].invert_xaxis()

    plt.tight_layout()
    plt.savefig('figures/exact_wall_p_diagnostic.png', dpi=150)
    print("\nSaved figures/exact_wall_p_diagnostic.png")
    plt.show()

if __name__ == "__main__":
    diagnose_exact_wall_pressure()