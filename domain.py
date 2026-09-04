"""
domain_diagnostic.py

Determines how far the training/eval domain (x_min, x_max, y_min, y_max)
needs to extend from the airfoil before the flow is within a chosen
tolerance of freestream, using your OpenFOAM Re=200 alpha-sweep VTKs as
ground truth. Because the operator shares one domain across all trained
AoA, the recommended bound on each side is the WORST CASE (max) over every
alpha you pass in - whichever alpha pushes the wake/upwash furthest in
that direction sets the requirement for everyone.

Method: for a grid of candidate boundary locations, take a thin slab of
OpenFOAM cells near that coordinate and compute the max deviation from the
freestream vector (u_inf, v_inf) = (cos(alpha), sin(alpha)) and from
p_inf = 0. This is a local check ("if I put a Dirichlet freestream / p=0
BC right here, how wrong would it be"), not a cumulative one - it's the
right question for choosing a boundary location, not for e.g. total force
convergence.

Note: each axis is scanned independently (a slab in x uses points across
the FULL y-range of the mesh, and vice versa). This ignores that the real
domain is bounded in the other direction too, so it's slightly
conservative (real corner regions would show smaller deviation than an
unbounded slab) - appropriate for picking a safe starting bound rather
than a tightly-optimized one.

Usage:
    python domain_diagnostic.py --openfoam-dir openFOAM/results --re 200

Requires: pyvista, numpy, matplotlib
"""
import argparse
import os
import re as _re
import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt


def build_vtk_dict(openfoam_dir, re_value=200):
    """Scans openfoam_dir for openFOAM_Re_{re_value}_alpha_{a}.vtk files."""
    pattern = _re.compile(rf"openFOAM_Re_{re_value}_alpha_(-?\d+)\.vtk$")
    vtk_dict = {}
    for fname in os.listdir(openfoam_dir):
        m = pattern.match(fname)
        if m:
            vtk_dict[float(m.group(1))] = os.path.join(openfoam_dir, fname)
    if not vtk_dict:
        raise FileNotFoundError(
            f"No files matching openFOAM_Re_{re_value}_alpha_*.vtk in {openfoam_dir}"
        )
    return dict(sorted(vtk_dict.items()))


def load_field(vtk_path):
    mesh = pv.read(vtk_path)
    centers = mesh.cell_centers().points
    x, y = centers[:, 0], centers[:, 1]
    U = mesh.cell_data['U']
    u, v = U[:, 0], U[:, 1]
    p = np.asarray(mesh.cell_data['p'])
    return x, y, u, v, p


def slab_deviation(coord, u, v, p, alpha_deg, grid, half_width):
    """
    For each candidate g in `grid`, finds cells with |coord - g| < half_width
    and returns the max velocity-vector deviation from freestream and max
    |p| within that slab. NaN where no cells fall in the slab (mesh too
    coarse / candidate outside the mesh extent).
    """
    alpha = np.deg2rad(alpha_deg)
    u_inf, v_inf = np.cos(alpha), np.sin(alpha)
    vel_dev_all = np.sqrt((u - u_inf) ** 2 + (v - v_inf) ** 2)
    p_dev_all = np.abs(p)

    max_vel = np.full(len(grid), np.nan)
    max_p = np.full(len(grid), np.nan)
    for i, g in enumerate(grid):
        mask = np.abs(coord - g) < half_width
        if np.any(mask):
            max_vel[i] = np.max(vel_dev_all[mask])
            max_p[i] = np.max(p_dev_all[mask])
    return max_vel, max_p


def recommend_bound(grid_dist, deviation, tol):
    """
    grid_dist: distances from the body (increasing = farther out), same
               order as `deviation`.
    Finds the smallest distance beyond which deviation stays below tol for
    every remaining point THAT HAS DATA (NaNs, e.g. past the edge of the
    OpenFOAM mesh, are skipped rather than treated as failures - no data
    means "unknown", not "still diverging").

    Returns:
        bound   - the recommended distance, or np.nan if never satisfied
                  within the available (non-NaN) data
        limited - True if the scan ran out of real mesh data before/without
                  ever finding a satisfied window (i.e. the mesh itself is
                  the limiting factor, not necessarily the physics)
    """
    has_data = ~np.isnan(deviation)
    last_data_idx = np.where(has_data)[0]
    if len(last_data_idx) == 0:
        return np.nan, True
    last_data_idx = last_data_idx[-1]

    below = deviation < tol  # NaN < tol is False, but we'll only check has_data points
    for i in range(last_data_idx + 1):
        window_has_data = has_data[i:last_data_idx + 1]
        window_below = below[i:last_data_idx + 1]
        # satisfied if every point that HAS data in [i, last_data_idx] is below tol
        if np.all(window_below[window_has_data]):
            return grid_dist[i], False
    return np.nan, True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--openfoam-dir', default='openFOAM/results')
    ap.add_argument('--re', type=int, default=200)
    ap.add_argument('--vel-tol', type=float, default=0.01,
                     help='Max allowed |U - U_inf| at the boundary, as a fraction of U_inf (default 1%%).')
    ap.add_argument('--p-tol', type=float, default=0.01,
                     help='Max allowed |p| at the boundary (p_inf = 0). Default 0.01 (~2%% of dynamic pressure 0.5*U_inf^2).')
    ap.add_argument('--half-width', type=float, default=0.15,
                     help='Half-width of the slab used at each candidate distance (in chord lengths).')
    ap.add_argument('--max-scan', type=float, default=8.0,
                     help='Farthest distance from the body to scan, in chord lengths. '
                          'Set this near (but not exceeding) your OpenFOAM mesh extent - '
                          'scanning past the actual mesh just produces "mesh-lim" entries.')
    ap.add_argument('--step', type=float, default=0.1,
                     help='Grid spacing for the scan, in chord lengths.')
    ap.add_argument('--alpha-min', type=float, default=None,
                     help='Only include alphas >= this value (degrees). Default: no lower filter.')
    ap.add_argument('--alpha-max', type=float, default=None,
                     help='Only include alphas <= this value (degrees). Default: no upper filter.')
    ap.add_argument('--out', default='figures/domain_diagnostic.png')
    args = ap.parse_args()

    vtk_dict = build_vtk_dict(args.openfoam_dir, args.re)
    if args.alpha_min is not None:
        vtk_dict = {a: p for a, p in vtk_dict.items() if a >= args.alpha_min}
    if args.alpha_max is not None:
        vtk_dict = {a: p for a, p in vtk_dict.items() if a <= args.alpha_max}
    print(f"Found {len(vtk_dict)} alphas: {sorted(vtk_dict.keys())}\n")

    directions = ['x_min', 'x_max', 'y_min', 'y_max']
    grid_dist = np.arange(0.5, args.max_scan, args.step)  # distance from body, chord lengths

    # results[direction][alpha] = (dist_array, vel_dev, p_dev)
    results = {d: {} for d in directions}

    for alpha_deg, path in vtk_dict.items():
        x, y, u, v, p = load_field(path)
        for d in directions:
            if d == 'x_min':
                coord, sign = x, -1.0
            elif d == 'x_max':
                coord, sign = x, +1.0
            elif d == 'y_min':
                coord, sign = y, -1.0
            else:
                coord, sign = y, +1.0

            candidates = sign * grid_dist  # actual x or y coordinate for each distance
            vel_dev, p_dev = slab_deviation(coord, u, v, p, alpha_deg, candidates, args.half_width)
            results[d][alpha_deg] = (grid_dist, vel_dev, p_dev)

    # --- Recommend per-alpha bound, then take worst case over alpha ---
    print(f"{'':10s}" + "".join(f"{a:>8.1f}" for a in vtk_dict) + f"{'WORST':>10s}")
    final_bounds = {}
    any_mesh_limited = False
    for d in directions:
        per_alpha_bounds = []
        per_alpha_limited = []
        for alpha_deg in vtk_dict:
            dist, vel_dev, p_dev = results[d][alpha_deg]
            b_vel, lim_vel = recommend_bound(dist, vel_dev, args.vel_tol)
            b_p, lim_p = recommend_bound(dist, p_dev, args.p_tol)
            b = np.nanmax([b_vel, b_p])  # need both velocity AND pressure settled
            limited = (np.isnan(b_vel) and lim_vel) or (np.isnan(b_p) and lim_p)
            per_alpha_bounds.append(b)
            per_alpha_limited.append(limited)
        worst = np.nanmax(per_alpha_bounds) if not np.all(np.isnan(per_alpha_bounds)) else np.nan
        final_bounds[d] = worst
        cells = []
        for b, lim in zip(per_alpha_bounds, per_alpha_limited):
            if not np.isnan(b):
                cells.append(f"{b:>8.2f}")
            elif lim:
                cells.append(f"{'mesh-lim':>8s}")
                any_mesh_limited = True
            else:
                cells.append(f"{'>'+str(args.max_scan):>8s}")
        worst_str = f"{worst:>10.2f}" if not np.isnan(worst) else f"{'N/A':>10s}"
        print(f"{d:10s}" + "".join(cells) + worst_str)

    # --- Report actual deviation magnitude at the edge of the scan, per alpha ---
    # (severity check for any "mesh-lim"/">max_scan" cell: how far off is it
    # really at the mesh edge, not just pass/fail against tol)
    print(f"\nActual |U-U_inf| (%% of U_inf) at farthest available data point, per alpha:")
    header = f"{'':10s}" + "".join(f"{a:>8.1f}" for a in vtk_dict)
    print(header)
    for d in directions:
        row = []
        for alpha_deg in vtk_dict:
            dist, vel_dev, p_dev = results[d][alpha_deg]
            valid = ~np.isnan(vel_dev)
            if np.any(valid):
                last_i = np.where(valid)[0][-1]
                row.append(f"{vel_dev[last_i]*100:>7.1f}%")
            else:
                row.append(f"{'no data':>8s}")
        print(f"{d:10s}" + "".join(row))

    print("\nRecommended domain (chord = 1, worst case over all alphas):")
    for d in directions:
        sign = '-' if d in ('x_min', 'y_min') else ' '
        val = final_bounds[d]
        print(f"  {d} = {sign}{val:.2f}" if not np.isnan(val) else f"  {d} = N/A (see below)")
    print(f"\n(tolerances: vel_tol={args.vel_tol} of U_inf, p_tol={args.p_tol})")
    if any_mesh_limited:
        print("\nNOTE: 'mesh-lim' entries mean the OpenFOAM mesh itself doesn't extend far enough\n"
              "in that direction to confirm convergence within tolerance - this is a statement\n"
              "about your CFD mesh extent, not necessarily the physics. Check the plot: if the\n"
              "curve is clearly flat and near-zero right up to the mesh edge, it likely converged\n"
              "just outside the meshed region and you can extrapolate; if it's still trending down\n"
              "at the mesh edge, you'd need a bigger OpenFOAM mesh to know for sure.")

    # --- Plot ---
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    fig, axes = plt.subplots(2, 4, figsize=(20, 8), sharex=True)
    cmap = plt.cm.coolwarm
    alphas_sorted = sorted(vtk_dict.keys())
    norm = plt.Normalize(min(alphas_sorted), max(alphas_sorted))

    for col, d in enumerate(directions):
        for alpha_deg in alphas_sorted:
            dist, vel_dev, p_dev = results[d][alpha_deg]
            color = cmap(norm(alpha_deg))
            axes[0, col].plot(dist, vel_dev, color=color, label=f"{alpha_deg:.0f}°")
            axes[1, col].plot(dist, p_dev, color=color)

        axes[0, col].axhline(args.vel_tol, color='k', ls='--', lw=1)
        axes[1, col].axhline(args.p_tol, color='k', ls='--', lw=1)
        axes[0, col].axvline(final_bounds[d], color='green', ls=':', lw=1.5)
        axes[1, col].axvline(final_bounds[d], color='green', ls=':', lw=1.5)
        axes[0, col].set_title(d)
        axes[0, col].set_yscale('log')
        axes[1, col].set_yscale('log')
        axes[1, col].set_xlabel('distance from body (chords)')

    axes[0, 0].set_ylabel('|U - U_inf|')
    axes[1, 0].set_ylabel('|p|')
    axes[0, -1].legend(title='AoA', bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
    plt.tight_layout()
    plt.savefig(args.out, dpi=150, bbox_inches='tight')
    print(f"\nSaved {args.out}")
    plt.show()


if __name__ == '__main__':
    main()