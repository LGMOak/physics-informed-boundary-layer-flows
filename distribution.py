import matplotlib.pyplot as plt
import numpy as np
import os
import shapely
from naca_operator import generate_naca_polygon, generate_collocation_points


def plot_collocation_distribution(m=0.0, p=0.0, t=0.12,
                                   x_min=-5.0, x_max=8.0, y_min=-5.0, y_max=5.0,
                                   near_body_scale=0.25, wake_y_scale=1.2,
                                   wake_x_center=1.5, wake_x_scale=2.0, floor_prob=0.05,
                                   n_grid=400, n_sample_points=15000):
    """
    Pure visualization of the collocation sampler itself -- the continuous
    acceptance-probability field (what actually controls density) plus the
    discrete points it actually produces. No training, no residuals, no
    weights -- just "what does this sampler generate given these params."

    Intended for checking a candidate parameter change (e.g. widening
    wake_x_scale) BEFORE spending a training run on it. The printed
    centerline readout answers "has the wake kernel decayed to floor by the
    outlet?" numerically, without having to eyeball a heatmap or scatter.
    """
    wake_x_scale_up = 4.0
    wake_x_scale_down = 6.0
    xb, yb, airfoil_poly = generate_naca_polygon(num_points=600, m=m, p=p, t=t)
    xb_plot = xb.cpu().numpy().flatten()
    yb_plot = yb.cpu().numpy().flatten()

    # Continuous acceptance-probability field, evaluated on a regular grid
    # (same formula the sampler uses, but no Monte Carlo noise)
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

    # Actual sampled points, for a direct cross-check against the continuous field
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
    axes[0].set_title('Continuous acceptance probability field')
    axes[0].set_xlabel('x')
    axes[0].set_ylabel('y')
    fig.colorbar(im, ax=axes[0], label='accept_prob')

    axes[1].scatter(x_plot, y_plot, s=1, alpha=0.3, color='blue')
    axes[1].plot(xb_plot, yb_plot, color='black', linewidth=2)
    axes[1].fill(xb_plot, yb_plot, color='white', zorder=5)
    axes[1].set_xlim(x_min, x_max)
    axes[1].set_ylim(y_min, y_max)
    axes[1].set_title(f'Actual sampled points (n={n_sample_points})')
    axes[1].set_xlabel('x')
    axes[1].set_ylabel('y')

    fig.suptitle(
        f'near_body_scale={near_body_scale} | wake_y_scale={wake_y_scale} | '
        f'wake_x_center={wake_x_center} | wake_x_scale={wake_x_scale} | floor_prob={floor_prob}',
        fontsize=10)
    plt.tight_layout()
    plt.savefig('figures/collocation_density_check.png', dpi=150)
    plt.show()

    # Numeric check: has the wake kernel decayed to floor by the outlet?
    y0_idx = np.argmin(np.abs(gy - 0.0))
    centerline_prob = accept_prob[y0_idx, :]
    print("\nWake-centerline (y=0) acceptance probability at sampled x locations:")
    for x_check in [-5.0, -2.5, 0.0, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]:
        x_idx = np.argmin(np.abs(gx - x_check))
        print(f"  x={x_check:4.1f} : accept_prob={centerline_prob[x_idx]:.4f}"
              f"{'  <-- at floor' if abs(centerline_prob[x_idx] - floor_prob) < 1e-3 else ''}")

    return x_coloc, y_coloc, airfoil_poly


def generate_collocation_points_alpha(n_points, airfoil_poly, alpha_rad=0.0,
                                       x_min=-2.0, x_max=5.0, y_min=-3.0, y_max=3.0,
                                       near_body_scale=0.25, wake_y_scale=0.35,
                                       wake_x_center=1.5, wake_x_scale=2.0,
                                       floor_prob=0.05, oversample=3.0, max_rounds=25):
    """
    Alpha-aware version of naca_operator.generate_collocation_points. The
    only change: the wake kernel is evaluated in coordinates rotated by
    alpha_rad, so its dense corridor tracks the true (tilted) wake direction
    instead of always hugging y=0. near-body kernel is untouched since it's
    already alpha-independent (distance to the foil doesn't care about
    inflow angle).

    (x - wake_x_center, y) is rotated by -alpha_rad, i.e. into the frame
    where the wake direction IS the local x-axis -- this matches the
    "rotate the inflow, not the geometry" convention used everywhere else
    (model, compute_pde_residuals): the wake trails along the inflow
    direction (cos a, sin a), so we measure "along-wake" / "across-wake"
    distance relative to that direction, not relative to the raw grid axes.
    """
    floor_prob = floor_prob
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

        # project onto the (rotated) wake axis: d_wake = along-wake distance
        # from wake_x_center, y_perp = across-wake (transverse) distance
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
    """
    Same idea as plot_collocation_distribution, but side-by-side across
    several alpha values, using the rotated wake kernel above. This is the
    thing to eyeball before touching naca_operator.py: does the dense wake
    corridor visibly tilt with alpha now, instead of staying pinned at y=0?
    """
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

        # overlay the nominal wake centerline (y = tan(alpha) * (x - wake_x_center)
        # in the un-rotated sense, i.e. the line through the LE at angle alpha)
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


def plot_loss_history(loss_path='data/loss_history.npy',
                       log_interval=10,  # matches `if epoch % 10 == 0: loss_history.append(...)`
                       restart_epochs=(4000, 12000, 28000),
                       reassign_interval=100):
    """
    Loss curve with cosine-restart boundaries marked, so you can visually
    separate "restart LR shock" from "trend improving/worsening" -- currently
    only visible in printed stdout, not plotted anywhere.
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

    # Zoomed view of a restart window, if training ran long enough
    if len(loss) > 0 and restart_epochs[0] < epochs[-1]:
        window = 800  # epochs either side of first restart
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
    plt.savefig('figures/loss_history_annotated.png', dpi=150)
    plt.show()


def plot_ema_weights(weights_path='data/final_ema_weights.npy',
                      x_path='data/coloc_points_0012_Re200_2000.npz'):
    """
    EMA weight spatial map (does it look like the near-body/wake kernel, or
    has it drifted / pinned somewhere unexpected) + histogram (how much mass
    is sitting at the clamp floor/ceiling right now, as a single-run snapshot
    rather than only the printed per-Re summary stats).

    NOTE: naca_operator.py's train() does not currently save ema_weights at
    the end of training -- add this near the end of train(), after the
    Re-sweep eval loop:

        np.save(f'data/final_ema_weights_{tag}.npy', ema_weights.detach().cpu().numpy().flatten())

    and adjust `weights_path` below to match the saved filename.
    """
    if not os.path.exists(weights_path):
        print(f"No EMA weights found at {weights_path}. "
              f"See docstring -- train() needs a save line added for this.")
        return

    weights = np.load(weights_path).flatten()

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Histogram: how much mass is pinned at floor (0.2) / ceiling (20.0)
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

    # Spatial map, if coloc point coordinates are available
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
    plt.savefig('figures/ema_weights_diagnostic.png', dpi=150)
    plt.show()

def report_point_budget_split(x, y, airfoil_poly, near_body_scale=0.25, wake_y_scale=0.35):
    import shapely
    pts = shapely.points(x, y)
    dist = shapely.distance(airfoil_poly, pts)

    near_body_frac = np.mean(dist < near_body_scale * 2)  # ~2 length-scales out
    wake_frac = np.mean((np.abs(y) < wake_y_scale * 2) & (x > 0))
    far_field_frac = 1.0 - near_body_frac - wake_frac  # rough, will overlap slightly

    print(f"Near-body region (~2x length scale): {100*near_body_frac:.1f}% of points")
    print(f"Wake band (~2x y-scale, x>0):         {100*wake_frac:.1f}% of points")
    print(f"Remainder (background/freestream):    {100*far_field_frac:.1f}% of points")


if __name__ == "__main__":
    os.makedirs('figures', exist_ok=True)

    # Playground check: does the wake corridor tilt with alpha now?
    # plot_collocation_distribution_alpha(
    #     alpha_deg_list=(-6.0, 0.0, 6.0),
    #     near_body_scale=0.30,
    #     wake_x_center=2.0,
    #     wake_x_scale=3.0,
    #     wake_y_scale=1.2,
    #     floor_prob=0.15
    # )

    x_coloc, y_coloc, airfoil_poly = plot_collocation_distribution(
        near_body_scale=0.25,
        wake_x_center=1.0,  # Pulls the dense wake back to hug the trailing edge
        wake_x_scale=1.25,  # Stretches the wake smoothly all the way to the outlet
        wake_y_scale=1.25,  # Fattens the wake to catch the +/- 5 degree alpha swing
        floor_prob=0.15  # Anchors the outer pressure field
    )

    # x_np = x_coloc.cpu().numpy().flatten()
    # y_np = y_coloc.cpu().numpy().flatten()
    # report_point_budget_split(x_np, y_np, airfoil_poly)
    #
    # plot_loss_history()
    # plot_ema_weights()