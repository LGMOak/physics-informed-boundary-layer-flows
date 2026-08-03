"""
Temporary visualisation: PINN fields only, no OpenFOAM comparison / error panels.
Use this while OpenFOAM runs for the corresponding case aren't available yet.
Delete or fold into vis.py once compare_foam_and_pinn() has real VTK data to run against.
"""
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import shapely

from naca_pinn import ViscousPINN, generate_naca_polygon, device


def plot_pinn_fields_grid(model_specs, resolution=200, x_range=(-1.5, 5.0), y_range=(-1.5, 1.5)):
    """
    Plot multiple PINN checkpoints in ONE figure: rows = models, columns = (u, v, p).

    model_specs: list of dicts, each with keys:
        model_path, Re, m, p, t, label (label is optional, defaults to "NACA{tag} Re={Re}")
    """
    x_grid = np.linspace(*x_range, resolution)
    y_grid = np.linspace(*y_range, resolution)
    X, Y = np.meshgrid(x_grid, y_grid)
    x_flat, y_flat = X.flatten(), Y.flatten()
    x_t = torch.tensor(x_flat, dtype=torch.float32).view(-1, 1).to(device)
    y_t = torch.tensor(y_flat, dtype=torch.float32).view(-1, 1).to(device)

    n_rows = len(model_specs)
    fig, axes = plt.subplots(n_rows, 3, figsize=(13, 3.6 * n_rows), squeeze=False)

    col_titles = ['Streamwise Velocity (u)', 'Transverse Velocity (v)', 'Pressure (p)']
    col_cmaps = ['RdYlBu_r', 'RdBu_r', 'coolwarm']

    for ax, title in zip(axes[0], col_titles):
        ax.set_title(title, fontsize=12, fontweight='bold')

    for row, spec in enumerate(model_specs):
        Re, m, p, t = spec['Re'], spec['m'], spec['p'], spec['t']
        label = spec.get('label', None) or f"NACA {int(m*100)}{int(p*10)}{int(t*100):02d}, Re={int(Re)}"

        print(f"Loading {spec['model_path']} (Re={Re})...")
        model = ViscousPINN(Re=Re).to(device)
        model.load_state_dict(torch.load(spec['model_path'], map_location=device))
        model.eval()

        with torch.no_grad():
            u_pinn, v_pinn, p_pinn = model(x_t, y_t)
        U = u_pinn.cpu().numpy().reshape(X.shape)
        V = v_pinn.cpu().numpy().reshape(X.shape)
        P = p_pinn.cpu().numpy().reshape(X.shape)

        _, _, airfoil_poly = generate_naca_polygon(num_points=600, m=m, p=p, t=t)
        is_inside = shapely.contains(airfoil_poly, shapely.points(x_flat, y_flat)).reshape(X.shape)
        for grid in [U, V, P]:
            grid[is_inside] = np.nan
        poly_x, poly_y = airfoil_poly.exterior.xy

        for col, (field, cmap) in enumerate(zip([U, V, P], col_cmaps)):
            ax = axes[row, col]
            vmin, vmax = np.nanmin(field), np.nanmax(field)
            cf = ax.contourf(X, Y, field, levels=50, cmap=cmap, vmin=vmin, vmax=vmax)
            fig.colorbar(cf, ax=ax, shrink=0.85)
            ax.plot(poly_x, poly_y, color='black', linewidth=1.2)
            ax.fill(poly_x, poly_y, color='white')
            ax.set_aspect('equal')
            if col == 0:
                ax.set_ylabel(label + '\n$y$', fontsize=10)
            if row == n_rows - 1:
                ax.set_xlabel('$x$', fontsize=11)

    fig.suptitle("PINN Prediction Only (no OpenFOAM yet)", fontsize=14, fontweight='bold', y=1.005)
    os.makedirs('figures', exist_ok=True)
    out_path = 'figures/pinn_only_grid.png'
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Saved {out_path}")
    plt.show()


def plot_pinn_fields(model_path, Re=200.0, m=0.0, p=0.0, t=0.12, resolution=250,
                      x_range=(-1.5, 5.0), y_range=(-1.5, 1.5)):
    print("Loading PINN model...")
    model = ViscousPINN(Re=Re).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    x_grid = np.linspace(*x_range, resolution)
    y_grid = np.linspace(*y_range, resolution)
    X, Y = np.meshgrid(x_grid, y_grid)

    print("Evaluating PINN on grid...")
    x_flat, y_flat = X.flatten(), Y.flatten()
    x_t = torch.tensor(x_flat, dtype=torch.float32).view(-1, 1).to(device)
    y_t = torch.tensor(y_flat, dtype=torch.float32).view(-1, 1).to(device)

    with torch.no_grad():
        u_pinn, v_pinn, p_pinn = model(x_t, y_t)

    U = u_pinn.cpu().numpy().reshape(X.shape)
    V = v_pinn.cpu().numpy().reshape(X.shape)
    P = p_pinn.cpu().numpy().reshape(X.shape)

    # Mask the airfoil interior
    _, _, airfoil_poly = generate_naca_polygon(num_points=600, m=m, p=p, t=t)
    test_points = shapely.points(x_flat, y_flat)
    is_inside = shapely.contains(airfoil_poly, test_points).reshape(X.shape)
    for grid in [U, V, P]:
        grid[is_inside] = np.nan

    poly_x, poly_y = airfoil_poly.exterior.xy

    fields = [
        (U, 'Streamwise Velocity (u)', 'RdYlBu_r'),
        (V, 'Transverse Velocity (v)', 'RdBu_r'),
        (P, 'Pressure (p)', 'coolwarm'),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(9, 11), sharex=True)
    tag = f"{int(m * 100)}{int(p * 10)}{int(t * 100):02d}"
    fig.suptitle(f"PINN Prediction Only (no OpenFOAM yet) — NACA {tag}, Re={int(Re)}",
                 fontsize=13, fontweight='bold')

    for ax, (field, title, cmap) in zip(axes, fields):
        vmin, vmax = np.nanmin(field), np.nanmax(field)
        cf = ax.contourf(X, Y, field, levels=50, cmap=cmap, vmin=vmin, vmax=vmax)
        fig.colorbar(cf, ax=ax, shrink=0.85)
        ax.plot(poly_x, poly_y, color='black', linewidth=1.5)
        ax.fill(poly_x, poly_y, color='white')
        ax.set_aspect('equal')
        ax.set_ylabel(title + '\n$y$', fontsize=11)

    axes[-1].set_xlabel('$x$', fontsize=12)

    os.makedirs('figures', exist_ok=True)
    out_path = f'figures/pinn_only_{tag}_Re{int(Re)}.png'
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Saved {out_path}")
    plt.show()

    # Quick sanity numbers -- freestream recovery, wall BC satisfaction
    print(f"Max |u| in domain: {np.nanmax(np.abs(U)):.4f} (freestream target ~1.0 far upstream/outside wake)")
    print(f"Min u in domain (wake core / stagnation): {np.nanmin(U):.4f}")
    print(f"Max |v|: {np.nanmax(np.abs(V)):.4f}")


if __name__ == "__main__":
    plot_pinn_fields_grid([
        # {"model_path": "data/viscous_pinn_0012_Re200.pth", "Re": 200, "m": 0.0, "p": 0.0, "t": 0.12},
        # {"model_path": "data/viscous_pinn_2412_Re200.pth", "Re": 200, "m": 0.02, "p": 0.4, "t": 0.12},
        {"model_path": "data/curriculum_pinn_0012_Re200.pth", "Re": 200, "m": 0.0, "p": 0.0, "t": 0.12,
         "label": "curriculum NACA 0012, Re=200"},
        {"model_path": "data/curriculum_pinn_0012_Re1000.pth", "Re": 1000, "m": 0.0, "p": 0.0, "t": 0.12},
        {"model_path": "data/curriculum_pinn_0012_Re5000.pth", "Re": 5000, "m": 0.0, "p": 0.0, "t": 0.12},
        {"model_path": "data/curriculum_pinn_0012_Re20000.pth", "Re": 20000, "m": 0.0, "p": 0.0, "t": 0.12},
        {"model_path": "data/curriculum_pinn_0012_Re45000.pth", "Re": 45000, "m": 0.0, "p": 0.0, "t": 0.12},
    ], resolution=200)