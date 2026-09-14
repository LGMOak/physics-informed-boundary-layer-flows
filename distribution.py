import matplotlib.pyplot as plt
import numpy as np
import os
import shapely
from naca_operator import generate_naca_polygon, generate_collocation_points


# ---------------------------------------------------------------------------
# OLD (naca_operator.py's current sampler): fixed near_body_scale, un-rotated
# wake kernel evaluated at raw y (dense corridor pinned to y=0 regardless of
# alpha), no Re-dependence at all. Kept here as-is so you can diff against it.
# ---------------------------------------------------------------------------
def plot_collocation_distribution(m=0.0, p=0.0, t=0.12,
                                   x_min=-5.0, x_max=8.0, y_min=-5.0, y_max=5.0,
                                   near_body_scale=0.25, wake_y_scale=1.2,
                                   wake_x_center=1.5, wake_x_scale=2.0, floor_prob=0.05,
                                   n_grid=400, n_sample_points=15000):
    """
    Pure visualization of the OLD collocation sampler -- the continuous
    acceptance-probability field plus the discrete points it produces.
    No alpha rotation, no Re dependence. Baseline for comparison only.
    """
    wake_x_scale_up = 4.0
    wake_x_scale_down = 6.0
    xb, yb, airfoil_poly = generate_naca_polygon(num_points=600, m=m, p=p, t=t)
    xb_plot = xb.cpu().numpy().flatten()
    yb_plot = yb.cpu().numpy().flatten()

    gx = np.linspace(x_min, x_max, n_grid)
    gy = np.linspace(y_min, y_max, n_grid)
    X, Y = np.meshgrid(gx, gy)
    pts = shapely.points(X.flatten(), Y.flatten())

    dist = shapely.distance(airfoil_poly, pts).reshape(X.shape)
    inside_mask = shapely.contains(airfoil_poly, pts).reshape(X.shape)

    dx = X - wake_x_center
    scale = np.where(dx >= 0, wake_x_scale_down, wake_x_scale_up)
    wake_prob = np.exp(-np.abs(Y) / wake_y_scale) * np.exp(-(dx / scale) ** 2)

    near_body_prob = np.exp(-dist / near_body_scale)
    accept_prob = np.maximum(np.maximum(near_body_prob, wake_prob), floor_prob)
    accept_prob[inside_mask] = np.nan

    x_coloc, y_coloc = generate_collocation_points(
        n_sample_points, airfoil_poly,
        x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max,
        near_body_scale=near_body_scale, wake_y_scale=wake_y_scale,
        wake_x_center=wake_x_center, wake_x_scale=wake_x_scale)
    x_plot = x_coloc.cpu().numpy().flatten()
    y_plot = y_coloc.cpu().numpy().flatten()

    fig, axes = plt.subplots(1, 2, figsize=(18, 6))

    im = axes[0].pcolormesh(X, Y, accept_prob, shading='auto', cmap='inferno', vmin=0, vmax=1)
    axes[0].plot(xb_plot, yb_plot, color='cyan', linewidth=1.5)
    axes[0].set_xlim(x_min, x_max)
    axes[0].set_ylim(y_min, y_max)
    axes[0].set_title('OLD sampler: continuous acceptance probability field')
    axes[0].set_xlabel('x')
    axes[0].set_ylabel('y')
    fig.colorbar(im, ax=axes[0], label='accept_prob')

    axes[1].scatter(x_plot, y_plot, s=1, alpha=0.3, color='blue')
    axes[1].plot(xb_plot, yb_plot, color='black', linewidth=2)
    axes[1].fill(xb_plot, yb_plot, color='white', zorder=5)
    axes[1].set_xlim(x_min, x_max)
    axes[1].set_ylim(y_min, y_max)
    axes[1].set_title(f'OLD sampler: actual sampled points (n={n_sample_points})')
    axes[1].set_xlabel('x')
    axes[1].set_ylabel('y')

    fig.suptitle(
        f'[OLD] near_body_scale={near_body_scale} | wake_y_scale={wake_y_scale} | '
        f'wake_x_center={wake_x_center} | wake_x_scale={wake_x_scale} | floor_prob={floor_prob}',
        fontsize=10)
    plt.tight_layout()
    os.makedirs('figures', exist_ok=True)
    plt.savefig('figures/collocation_density_check_old.png', dpi=150)
    plt.show()

    y0_idx = np.argmin(np.abs(gy - 0.0))
    centerline_prob = accept_prob[y0_idx, :]
    print("\n[OLD] Wake-centerline (y=0) acceptance probability at sampled x locations:")
    for x_check in [-5.0, -2.5, 0.0, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]:
        x_idx = np.argmin(np.abs(gx - x_check))
        print(f"  x={x_check:4.1f} : accept_prob={centerline_prob[x_idx]:.4f}"
              f"{'  <-- at floor' if abs(centerline_prob[x_idx] - floor_prob) < 1e-3 else ''}")

    return x_coloc, y_coloc, airfoil_poly


# ---------------------------------------------------------------------------
# INTERMEDIATE (alpha-aware only): wake kernel rotated with alpha, still no
# Re-dependence. This is what you already had in distribution.py -- kept
# unchanged so you can isolate "did rotating the wake help" on its own.
# ---------------------------------------------------------------------------
def generate_collocation_points_alpha(n_points, airfoil_poly, alpha_rad=0.0,
                                       x_min=-2.0, x_max=5.0, y_min=-3.0, y_max=3.0,
                                       near_body_scale=0.25, wake_y_scale=0.35,
                                       wake_x_center=1.5, wake_x_scale=2.0,
                                       floor_prob=0.05, oversample=3.0, max_rounds=25):
    """
    Alpha-aware version: wake kernel evaluated in coordinates rotated by
    alpha_rad, so its dense corridor tracks the true (tilted) wake direction
    instead of always hugging y=0. near-body kernel untouched (still
    Re-independent -- see generate_collocation_points_full below for that).
    """
    cos_a, sin_a = np.cos(alpha_rad), np.sin(alpha_rad)

    accepted_x, accepted_y = [], []
    n_have = 0
    rounds = 0

    while n_have < n_points and rounds < max_rounds:
        n_draw = int((n_points - n_have) * oversample) + 200
        x = np.random.uniform(x_min, x_max, n_draw)
        y = np.random.uniform(y_min, y_max, n_draw)
        pts = shapely.points(x, y)

        inside_mask = shapely.contains(airfoil_poly, pts)
        dist = shapely.distance(airfoil_poly, pts)
        near_body_prob = np.exp(-dist / near_body_scale)

        dx = x - wake_x_center
        d_wake = cos_a * dx + sin_a * y
        y_perp = -sin_a * dx + cos_a * y
        wake_prob = np.exp(-np.abs(y_perp) / wake_y_scale) * np.exp(-((d_wake) / wake_x_scale) ** 2)

        accept_prob = np.maximum(np.maximum(near_body_prob, wake_prob), floor_prob)

        u = np.random.uniform(0, 1, n_draw)
        keep = (~inside_mask) & (u < accept_prob)

        accepted_x.append(x[keep])
        accepted_y.append(y[keep])
        n_have += keep.sum()
        rounds += 1

    x_all = np.concatenate(accepted_x)[:n_points]
    y_all = np.concatenate(accepted_y)[:n_points]

    if len(x_all) < n_points:
        raise RuntimeError(f"Only collected {len(x_all)}/{n_points} points after {max_rounds} rounds.")

    return x_all, y_all


def plot_collocation_distribution_alpha(m=0.0, p=0.0, t=0.12, alpha_deg_list=(-6.0, 0.0, 6.0),
                                        x_min=-2.0, x_max=5.0, y_min=-3.0, y_max=3.0,
                                        near_body_scale=0.25, wake_y_scale=0.35,
                                        wake_x_center=1.5, wake_x_scale=2.0, floor_prob=0.05,
                                        n_grid=400, n_sample_points=15000):
    """Side-by-side across alpha only, using the rotated wake kernel above."""
    xb, yb, airfoil_poly = generate_naca_polygon(num_points=600, m=m, p=p, t=t)
    xb_plot = xb.cpu().numpy().flatten()
    yb_plot = yb.cpu().numpy().flatten()

    n = len(alpha_deg_list)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 6), sharex=True, sharey=True)
    if n == 1:
        axes = [axes]

    for ax, alpha_deg in zip(axes, alpha_deg_list):
        alpha_rad = np.deg2rad(alpha_deg)
        x_s, y_s = generate_collocation_points_alpha(
            n_sample_points, airfoil_poly, alpha_rad=alpha_rad,
            x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max,
            near_body_scale=near_body_scale, wake_y_scale=wake_y_scale,
            wake_x_center=wake_x_center, wake_x_scale=wake_x_scale, floor_prob=floor_prob)

        ax.scatter(x_s, y_s, s=1, alpha=0.3, color='blue')
        ax.plot(xb_plot, yb_plot, color='black', linewidth=2)
        ax.fill(xb_plot, yb_plot, color='white', zorder=5)

        x_line = np.linspace(x_min, x_max, 50)
        y_line = np.tan(alpha_rad) * x_line
        ax.plot(x_line, y_line, color='red', linestyle='--', linewidth=1, alpha=0.7,
                label='nominal wake direction')

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_title(f'alpha = {alpha_deg:.1f}°')
        ax.set_xlabel('x')
        ax.set_aspect('equal')
    axes[0].set_ylabel('y')
    axes[0].legend(fontsize=8, loc='upper right')

    plt.tight_layout()
    os.makedirs('figures', exist_ok=True)
    plt.savefig('figures/collocation_density_check_alpha.png', dpi=150)
    plt.show()


# ---------------------------------------------------------------------------
# NEW (full): combines the alpha-rotated wake kernel above WITH a Re-scaled
# near-body kernel, so both "the wake tilts with alpha" and "the boundary
# layer band shrinks with Re" are handled at once. This is the candidate to
# actually port into naca_operator.py if the plots below look right.
# ---------------------------------------------------------------------------
def re_scaled_near_body(near_body_scale_ref, Re, Re_ref=200.0, power=0.5, scale_min=0.05):
    """
    near_body_scale ~ 1/sqrt(Re) matches laminar BL thickness scaling
    (delta ~ 5x/sqrt(Re_x)). Re_ref is the Re at which near_body_scale_ref
    was tuned (your validated single-Re PINN value, 0.25, was tuned near the
    low-Re end of this sweep -- so Re_ref defaults to 200, not the sweep
    midpoint). scale_min prevents the rejection sampler from having to fight
    an near-empty acceptance kernel at the high-Re end -- if you hit the
    scale_min floor a lot (check the printed diagnostic below), that Re case
    needs either a bigger n_points budget or a dedicated dense wall-band
    sampler rather than pushing this kernel any thinner.
    """
    raw = near_body_scale_ref * (Re_ref / Re) ** power
    return max(raw, scale_min)


def generate_collocation_points_full(n_points, airfoil_poly, alpha_rad=0.0, Re=200.0,
                                      x_min=-2.0, x_max=5.0, y_min=-3.0, y_max=3.0,
                                      near_body_scale_ref=0.25, Re_ref=200.0, re_power=0.5,
                                      near_body_scale_min=0.05,
                                      wake_y_scale=0.35, wake_x_center=1.5, wake_x_scale=2.0,
                                      floor_prob=0.05, oversample=3.0, max_rounds=40):
    """
    Combined alpha + Re aware rejection sampler.
      - wake kernel: same rotated-frame construction as generate_collocation_points_alpha
        (dense corridor tracks (cos a, sin a) direction from wake_x_center).
      - near-body kernel: scale shrinks with Re via re_scaled_near_body, so the
        acceptance band hugging the surface narrows at higher Re instead of
        staying fixed at 0.25 regardless of Re.

    Returns (x_all, y_all, near_body_scale_used) -- the third value is handy
    to log/print per-batch so you can confirm what scale a given (alpha, Re)
    pair actually got, rather than assuming.
    """
    near_body_scale = re_scaled_near_body(near_body_scale_ref, Re, Re_ref=Re_ref,
                                           power=re_power, scale_min=near_body_scale_min)
    cos_a, sin_a = np.cos(alpha_rad), np.sin(alpha_rad)

    accepted_x, accepted_y = [], []
    n_have = 0
    rounds = 0

    while n_have < n_points and rounds < max_rounds:
        n_draw = int((n_points - n_have) * oversample) + 200
        x = np.random.uniform(x_min, x_max, n_draw)
        y = np.random.uniform(y_min, y_max, n_draw)
        pts = shapely.points(x, y)

        inside_mask = shapely.contains(airfoil_poly, pts)
        dist = shapely.distance(airfoil_poly, pts)
        near_body_prob = np.exp(-dist / near_body_scale)

        dx = x - wake_x_center
        d_wake = cos_a * dx + sin_a * y
        y_perp = -sin_a * dx + cos_a * y
        wake_prob = np.exp(-np.abs(y_perp) / wake_y_scale) * np.exp(-((d_wake) / wake_x_scale) ** 2)

        accept_prob = np.maximum(np.maximum(near_body_prob, wake_prob), floor_prob)

        u = np.random.uniform(0, 1, n_draw)
        keep = (~inside_mask) & (u < accept_prob)

        accepted_x.append(x[keep])
        accepted_y.append(y[keep])
        n_have += keep.sum()
        rounds += 1

    x_all = np.concatenate(accepted_x)[:n_points]
    y_all = np.concatenate(accepted_y)[:n_points]

    if len(x_all) < n_points:
        raise RuntimeError(
            f"Only collected {len(x_all)}/{n_points} points after {max_rounds} rounds "
            f"(near_body_scale={near_body_scale:.4f} at Re={Re:.0f}). "
            f"Raise oversample/max_rounds, or raise near_body_scale_min if this Re is "
            f"just too thin to sample directly -- see docstring."
        )

    return x_all, y_all, near_body_scale


def plot_collocation_distribution_full(m=0.0, p=0.0, t=0.12,
                                        alpha_deg_list=(-6.0, 0.0, 6.0),
                                        Re_list=(200.0, 2000.0),
                                        x_min=-2.0, x_max=5.0, y_min=-3.0, y_max=3.0,
                                        near_body_scale_ref=0.25, Re_ref=200.0, re_power=0.5,
                                        near_body_scale_min=0.05,
                                        wake_y_scale=0.35, wake_x_center=1.5, wake_x_scale=2.0,
                                        floor_prob=0.05, n_sample_points=15000):
    """
    Grid: rows = Re, columns = alpha. This is the plot to eyeball before
    touching naca_operator.py -- two things to check visually:
      1. Does the near-body point band visibly get thinner going down each
         column (Re increasing)?
      2. Does the dense wake corridor visibly tilt going across each row
         (alpha increasing), while staying anchored at the trailing edge?
    Each panel's title reports the near_body_scale actually used for that
    (alpha, Re) pair, so you don't have to guess it from the picture.
    """
    xb, yb, airfoil_poly = generate_naca_polygon(num_points=600, m=m, p=p, t=t)
    xb_plot = xb.cpu().numpy().flatten()
    yb_plot = yb.cpu().numpy().flatten()

    n_rows, n_cols = len(Re_list), len(alpha_deg_list)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.5 * n_cols, 5.5 * n_rows),
                              sharex=True, sharey=True, squeeze=False)

    print("\nnear_body_scale used per panel (BL band should shrink as Re rises):")
    for i, Re in enumerate(Re_list):
        for j, alpha_deg in enumerate(alpha_deg_list):
            alpha_rad = np.deg2rad(alpha_deg)
            x_s, y_s, nbs_used = generate_collocation_points_full(
                n_sample_points, airfoil_poly, alpha_rad=alpha_rad, Re=Re,
                x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max,
                near_body_scale_ref=near_body_scale_ref, Re_ref=Re_ref, re_power=re_power,
                near_body_scale_min=near_body_scale_min,
                wake_y_scale=wake_y_scale, wake_x_center=wake_x_center, wake_x_scale=wake_x_scale,
                floor_prob=floor_prob)

            print(f"  Re={Re:7.0f} | alpha={alpha_deg:+5.1f} deg | near_body_scale={nbs_used:.4f}"
                  f"{'  <-- at floor, consider raising near_body_scale_min' if abs(nbs_used - near_body_scale_min) < 1e-6 else ''}")

            ax = axes[i, j]
            ax.scatter(x_s, y_s, s=1, alpha=0.3, color='blue')
            ax.plot(xb_plot, yb_plot, color='black', linewidth=2)
            ax.fill(xb_plot, yb_plot, color='white', zorder=5)

            x_line = np.linspace(x_min, x_max, 50)
            y_line = np.tan(alpha_rad) * x_line
            ax.plot(x_line, y_line, color='red', linestyle='--', linewidth=1, alpha=0.7)

            ax.set_xlim(x_min, x_max)
            ax.set_ylim(y_min, y_max)
            ax.set_aspect('equal')
            ax.set_title(f'Re={Re:.0f}, α={alpha_deg:+.1f}°\nnear_body_scale={nbs_used:.3f}', fontsize=10)
            if i == n_rows - 1:
                ax.set_xlabel('x')
            if j == 0:
                ax.set_ylabel('y')

    fig.suptitle(
        f'Combined alpha+Re sampler | near_body_scale_ref={near_body_scale_ref} @ Re_ref={Re_ref:.0f} '
        f'(power={re_power}, min={near_body_scale_min}) | wake_x_scale={wake_x_scale}, '
        f'wake_y_scale={wake_y_scale}, floor_prob={floor_prob}',
        fontsize=10)
    plt.tight_layout()
    os.makedirs('figures', exist_ok=True)
    plt.savefig('figures/collocation_density_check_full.png', dpi=150)
    plt.show()


def report_point_budget_split_full(x, y, airfoil_poly, near_body_scale, wake_y_scale):
    """
    Same idea as report_point_budget_split, but takes the ACTUAL (Re-scaled)
    near_body_scale for this batch, since the old fixed-0.25 version would
    silently mis-report the near-body fraction at higher Re.
    """
    pts = shapely.points(x, y)
    dist = shapely.distance(airfoil_poly, pts)

    near_body_frac = np.mean(dist < near_body_scale * 2)
    wake_frac = np.mean((np.abs(y) < wake_y_scale * 2) & (x > 0))
    far_field_frac = 1.0 - near_body_frac - wake_frac

    print(f"  Near-body region (~2x length scale, scale={near_body_scale:.4f}): {100*near_body_frac:.1f}% of points")
    print(f"  Wake band (~2x y-scale, x>0):                                     {100*wake_frac:.1f}% of points")
    print(f"  Remainder (background/freestream):                                {100*far_field_frac:.1f}% of points")


# ---------------------------------------------------------------------------
# Existing diagnostics, unchanged
# ---------------------------------------------------------------------------
def plot_loss_history(loss_path='data/loss_history.npy',
                       log_interval=10,
                       restart_epochs=(4000, 12000, 28000),
                       reassign_interval=100):
    """
    Loss curve with cosine-restart boundaries marked, so you can visually
    separate "restart LR shock" from "trend improving/worsening".
    """
    if not os.path.exists(loss_path):
        print(f"No loss history found at {loss_path}")
        return

    loss = np.load(loss_path)
    epochs = np.arange(len(loss)) * log_interval

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    axes[0].plot(epochs, loss, linewidth=0.8, color='steelblue')
    for r in restart_epochs:
        axes[0].axvline(r, color='red', linestyle='--', alpha=0.6, linewidth=1)
    axes[0].set_yscale('log')
    axes[0].set_ylabel('Total loss (log scale)')
    axes[0].set_title('Loss history (red dashed = cosine-annealing warm restart)')
    axes[0].grid(alpha=0.3)

    if len(loss) > 0 and restart_epochs[0] < epochs[-1]:
        window = 800
        r0 = restart_epochs[0]
        mask = (epochs >= r0 - window) & (epochs <= r0 + window)
        axes[1].plot(epochs[mask], loss[mask], linewidth=1.0, color='darkorange')
        axes[1].axvline(r0, color='red', linestyle='--', alpha=0.6)
        axes[1].set_title(f'Zoom around first restart (epoch {r0})')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Total loss')
        axes[1].grid(alpha=0.3)
    else:
        axes[1].set_visible(False)

    plt.tight_layout()
    os.makedirs('figures', exist_ok=True)
    plt.savefig('figures/loss_history_annotated.png', dpi=150)
    plt.show()


def plot_ema_weights(weights_path='data/final_ema_weights.npy',
                      x_path='data/coloc_points_0012_Re200_2000.npz'):
    """
    EMA weight spatial map + histogram. NOTE: naca_operator.py's train() does
    not currently save ema_weights -- see original docstring / add the save
    line near the end of train() if you want this populated.
    """
    if not os.path.exists(weights_path):
        print(f"No EMA weights found at {weights_path}. "
              f"train() needs a save line added for this -- see docstring.")
        return

    weights = np.load(weights_path).flatten()

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    axes[0].hist(weights, bins=100, color='steelblue', edgecolor='none')
    axes[0].axvline(0.2, color='blue', linestyle='--', label='clamp floor (0.2)')
    axes[0].axvline(20.0, color='red', linestyle='--', label='clamp ceiling (20.0)')
    axes[0].set_yscale('log')
    axes[0].set_xlabel('EMA weight value')
    axes[0].set_ylabel('Count (log scale)')
    axes[0].set_title('EMA weight distribution')
    axes[0].legend()

    pct_floor = 100 * np.mean(weights <= 0.2 + 1e-6)
    pct_ceil = 100 * np.mean(weights >= 20.0 - 1e-6)
    print(f"Pinned at floor (0.2): {pct_floor:.2f}%")
    print(f"Pinned at ceiling (20.0): {pct_ceil:.2f}%")
    print(f"Mean: {weights.mean():.4f} | Median: {np.median(weights):.4f} | Max: {weights.max():.4f}")

    if os.path.exists(x_path):
        data = np.load(x_path)
        x, y = data['x'], data['y']
        if len(x) == len(weights):
            sc = axes[1].scatter(x, y, c=np.log10(weights + 1e-3), s=2, cmap='inferno')
            axes[1].set_xlabel('x')
            axes[1].set_ylabel('y')
            axes[1].set_title('EMA weight spatial map (log10 scale)')
            fig.colorbar(sc, ax=axes[1], label='log10(weight)')
        else:
            axes[1].text(0.5, 0.5, 'x/y and weights length mismatch',
                          ha='center', va='center', transform=axes[1].transAxes)
    else:
        axes[1].text(0.5, 0.5, f'No coloc points found at {x_path}',
                      ha='center', va='center', transform=axes[1].transAxes)

    plt.tight_layout()
    os.makedirs('figures', exist_ok=True)
    plt.savefig('figures/ema_weights_diagnostic.png', dpi=150)
    plt.show()


def report_point_budget_split(x, y, airfoil_poly, near_body_scale=0.25, wake_y_scale=0.35):
    """Original fixed-near_body_scale version, kept for the OLD/alpha-only samplers."""
    pts = shapely.points(x, y)
    dist = shapely.distance(airfoil_poly, pts)

    near_body_frac = np.mean(dist < near_body_scale * 2)
    wake_frac = np.mean((np.abs(y) < wake_y_scale * 2) & (x > 0))
    far_field_frac = 1.0 - near_body_frac - wake_frac

    print(f"Near-body region (~2x length scale): {100*near_body_frac:.1f}% of points")
    print(f"Wake band (~2x y-scale, x>0):         {100*wake_frac:.1f}% of points")
    print(f"Remainder (background/freestream):    {100*far_field_frac:.1f}% of points")


if __name__ == "__main__":
    os.makedirs('figures', exist_ok=True)

    # --- Main check: does the near-body band thin with Re AND the wake tilt
    # with alpha, at the same time? This is the plot that actually answers
    # your question. Tune near_body_scale_ref / re_power / near_body_scale_min
    # here and re-run -- nothing gets touched in naca_operator.py yet.
    plot_collocation_distribution_full(
        alpha_deg_list=(-6.0, 0.0, 6.0),
        Re_list=(200.0, 2000.0),
        near_body_scale_ref=0.25,   # matches your validated single-Re PINN value
        Re_ref=200.0,               # Re at which that 0.25 value was implicitly tuned
        re_power=0.5,               # BL thickness ~ 1/sqrt(Re); try 0.0 to disable Re-scaling for comparison
        near_body_scale_min=0.05,   # floor -- watch the printed diagnostic for hits
        wake_x_center=1.5,
        wake_x_scale=2.0,
        wake_y_scale=0.35,
        floor_prob=0.05,
        n_sample_points=15000,
    )

    # --- Point-budget sanity check at the two Re extremes, using the ACTUAL
    # (Re-scaled) near_body_scale rather than assuming 0.25 everywhere.
    xb, yb, airfoil_poly = generate_naca_polygon(num_points=600, m=0.0, p=0.0, t=0.12)
    for Re in (200.0, 2000.0):
        nbs = re_scaled_near_body(0.25, Re, Re_ref=200.0, power=0.5, scale_min=0.05)
        x_s, y_s, _ = generate_collocation_points_full(
            15000, airfoil_poly, alpha_rad=0.0, Re=Re,
            near_body_scale_ref=0.25, Re_ref=200.0, re_power=0.5, near_body_scale_min=0.05,
            wake_x_center=1.5, wake_x_scale=2.0, wake_y_scale=0.35, floor_prob=0.05)
        print(f"\n--- Point budget at Re={Re:.0f} (near_body_scale={nbs:.4f}) ---")
        report_point_budget_split_full(x_s, y_s, airfoil_poly, near_body_scale=nbs, wake_y_scale=0.35)

    # --- Uncomment to also regenerate the old (non-Re-aware) and
    # alpha-only baselines for a direct before/after comparison:
    #
    # plot_collocation_distribution(
    #     near_body_scale=0.35, wake_x_center=1.0, wake_x_scale=6.0,
    #     wake_y_scale=1.2, floor_prob=0.15)
    #
    # plot_collocation_distribution_alpha(
    #     alpha_deg_list=(-6.0, 0.0, 6.0),
    #     near_body_scale=0.30, wake_x_center=2.0, wake_x_scale=3.0,
    #     wake_y_scale=1.2, floor_prob=0.15)

    plot_loss_history()
    plot_ema_weights()