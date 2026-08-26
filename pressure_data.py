"""
Diagnostic: inspect OpenFOAM-derived wall pressure targets BEFORE training,
to check whether loss_wall_p is being corrupted by outlier/noisy targets
near the LE (sharp curvature -> worst KD-tree match -> least reliable target),
as opposed to a genuine "needs more weight there" story.

Run standalone, no training required - only needs x_bnd/y_bnd + the surface VTK.
"""
import numpy as np
import matplotlib.pyplot as plt
from naca_pinn import generate_naca_polygon, load_wall_pressure_values, OPENFOAM_SURFACE

def diagnose_wall_pressure(m=0.0, p=0.0, t=0.12, c=1.0):
    x_bnd, y_bnd, _ = generate_naca_polygon(1000, m, p, t, c)
    p_target = load_wall_pressure_values(OPENFOAM_SURFACE, x_bnd, y_bnd)

    x_np = x_bnd.cpu().numpy().flatten()
    y_np = y_bnd.cpu().numpy().flatten()
    p_np = p_target.cpu().numpy().flatten()

    print(f"p_target stats: min={p_np.min():.4f} max={p_np.max():.4f} "
          f"mean={p_np.mean():.4f} std={p_np.std():.4f}")

    # sort by x for a clean surface-traverse view (upper/lower separately would
    # be better long-term but this catches gross outliers immediately)
    order = np.argsort(x_np)
    x_sorted, p_sorted = x_np[order], p_np[order]

    # local smoothness check: Cp should vary smoothly along arc length except
    # at true stagnation/LE - large point-to-point jumps flag suspect targets
    dp = np.abs(np.diff(p_sorted))
    jump_thresh = np.percentile(dp, 99)
    suspect_idx = np.where(dp > jump_thresh)[0]

    print(f"\n99th percentile point-to-point |dP|: {jump_thresh:.4f}")
    print(f"Points flagged as suspect jumps: {len(suspect_idx)}")
    for i in suspect_idx[:15]:
        print(f"  x={x_sorted[i]:.4f} -> x={x_sorted[i+1]:.4f} | "
              f"p={p_sorted[i]:.4f} -> p={p_sorted[i+1]:.4f} | jump={dp[i]:.4f}")

    dist_from_le = np.abs(x_np)
    top10_idx = np.argsort(np.abs(p_np))[-10:]
    print("\nTop 10 |p_target| values and their distance from LE (x=0):")
    for i in top10_idx:
        print(f"  x={x_np[i]:.4f} y={y_np[i]:.4f} p={p_np[i]:.4f} dist_from_LE={dist_from_le[i]:.4f}")

    fig, axes = plt.subplots(3, 1, figsize=(10, 12))
    axes[0].scatter(x_sorted, p_sorted, s=4)
    axes[0].scatter(x_sorted[suspect_idx], p_sorted[suspect_idx], color='red', s=30,
                     label='suspect jump', zorder=5)
    axes[0].set_xlabel('x'); axes[0].set_ylabel('p_target'); axes[0].legend()
    axes[0].set_title('Wall pressure target vs x (both surfaces overlaid)')

    axes[1].scatter(dist_from_le, p_np, s=4)
    axes[1].set_xlabel('distance from LE (|x|)'); axes[1].set_ylabel('p_target')
    axes[1].set_title('p_target vs distance from LE')

    # Zoomed TE view: plot upper/lower surfaces SEPARATELY (by sign of y, not
    # sorted by x) so oscillation from cross-surface KD-tree mismatches is
    # visually distinguishable from genuine near-TE Cp behaviour. Also mark
    # a dist_from_te reference line at a few candidate exclusion radii.
    te_zoom_mask = x_np > 0.95
    upper_mask = te_zoom_mask & (y_np >= 0)
    lower_mask = te_zoom_mask & (y_np < 0)
    dist_from_te = np.abs(x_np - 1.0)

    axes[2].scatter(dist_from_te[upper_mask], p_np[upper_mask], s=10, color='tab:blue', label='upper surface')
    axes[2].scatter(dist_from_te[lower_mask], p_np[lower_mask], s=10, color='tab:orange', label='lower surface')
    for r in [0.002, 0.005, 0.01, 0.02]:
        axes[2].axvline(r, color='gray', linestyle=':', alpha=0.5)
        axes[2].text(r, axes[2].get_ylim()[1] if axes[2].get_ylim()[1] else 0, f'{r}',
                     fontsize=7, rotation=90, va='top')
    axes[2].set_xlabel('distance from TE (|x - 1|)'); axes[2].set_ylabel('p_target')
    axes[2].set_title('TE zoom, split by surface (upper/lower) - oscillation = KD-tree cross-surface mismatch')
    axes[2].legend()
    axes[2].invert_xaxis()  # so TE (dist=0) is on the right, matching panel 1/2 orientation

    plt.tight_layout()
    plt.savefig('figures/wall_p_diagnostic.png', dpi=150)
    # Numeric estimate of exclusion radius: compare point-to-point noise within
    # candidate radii of the TE against a clean reference band further away,
    # UPPER AND LOWER SURFACES SORTED SEPARATELY throughout (mixing them by
    # sorting on raw x reintroduces the exact cross-surface artifact this is
    # meant to detect).
    def diff_std_by_surface(mask):
        stds = []
        for surf_mask in [mask & (y_np >= 0), mask & (y_np < 0)]:
            if surf_mask.sum() > 3:
                order_s = np.argsort(x_np[surf_mask])
                stds.append(np.std(np.diff(p_np[surf_mask][order_s])))
        return np.mean(stds) if stds else np.nan

    print("\nTE oscillation check (std of consecutive p_target diffs, per-surface, by radius):")
    reference_band = (dist_from_te > 0.05) & (dist_from_te < 0.15)
    ref_std = diff_std_by_surface(reference_band)
    print(f"  reference (dist 0.05-0.15 from TE) diff std: {ref_std:.4f}")
    for r in [0.002, 0.005, 0.01, 0.02, 0.03]:
        band = dist_from_te < r
        band_std = diff_std_by_surface(band)
        flag = '<- still noisy' if (not np.isnan(band_std) and band_std > 2 * ref_std) else '<- looks clean'
        print(f"  dist < {r:<6} ({band.sum():3d} pts) diff std: {band_std:.4f}  {flag}")

    print("\nSaved figures/wall_p_diagnostic.png")
    plt.show()

if __name__ == "__main__":
    diagnose_wall_pressure(m=0.0, p=0.0, t=0.12)