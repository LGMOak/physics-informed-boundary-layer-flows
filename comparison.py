import torch
import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt
from naca_pinn import ViscousPINN, generate_naca_polygon, device
import os


def compute_pinn_metrics(model_path, Re=200.0, m=0.0, p=0.0, t=0.12):
    print("\n--- Evaluating PINN Physical Metrics ---")
    model = ViscousPINN(Re=Re).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 1. GENERATE DENSE BOUNDARY FOR FORCE INTEGRATION
    x_bnd, y_bnd, _ = generate_naca_polygon(num_points=2000, m=m, p=p, t=t)
    x_np = x_bnd.cpu().numpy().flatten()
    y_np = y_bnd.cpu().numpy().flatten()

    # Calculate midpoints, segment lengths (ds), and outward normals (into the fluid)
    x_mid = (x_np[:-1] + x_np[1:]) / 2.0
    x_mid = np.append(x_mid, (x_np[-1] + x_np[0]) / 2.0)
    y_mid = (y_np[:-1] + y_np[1:]) / 2.0
    y_mid = np.append(y_mid, (y_np[-1] + y_np[0]) / 2.0)

    dx = np.append(np.diff(x_np), x_np[0] - x_np[-1])
    dy = np.append(np.diff(y_np), y_np[0] - y_np[-1])
    ds = np.sqrt(dx ** 2 + dy ** 2)

    # Normal vector pointing outward from airfoil (into fluid)
    nx = -dy / ds
    ny = dx / ds

    # 2. EVALUATE PINN AT SURFACE
    x_t = torch.tensor(x_mid, dtype=torch.float32).view(-1, 1).to(device).requires_grad_(True)
    y_t = torch.tensor(y_mid, dtype=torch.float32).view(-1, 1).to(device).requires_grad_(True)

    u, v, press = model(x_t, y_t)
    u_x = torch.autograd.grad(u, x_t, torch.ones_like(u), create_graph=True)[0]
    u_y = torch.autograd.grad(u, y_t, torch.ones_like(u), create_graph=True)[0]
    v_x = torch.autograd.grad(v, x_t, torch.ones_like(v), create_graph=True)[0]
    v_y = torch.autograd.grad(v, y_t, torch.ones_like(v), create_graph=True)[0]

    p_val = press.detach().cpu().numpy().flatten()
    ux_val = u_x.detach().cpu().numpy().flatten()
    uy_val = u_y.detach().cpu().numpy().flatten()
    vx_val = v_x.detach().cpu().numpy().flatten()
    vy_val = v_y.detach().cpu().numpy().flatten()

    # 3. CALCULATE STRESSES & FORCES
    nu = 1.0 / Re
    tau_xx = 2 * nu * ux_val
    tau_yy = 2 * nu * vy_val
    tau_xy = nu * (uy_val + vx_val)

    # Traction vector: t = -p*n + tau*n
    t_x = -p_val * nx + tau_xx * nx + tau_xy * ny
    t_y = -p_val * ny + tau_xy * nx + tau_yy * ny

    F_x_total = np.sum(t_x * ds)
    F_y_total = np.sum(t_y * ds)
    F_x_press = np.sum(-p_val * nx * ds)

    # Coefficients (Cd = 2*Fx / (rho * U^2 * c)) -> rho=1, U=1, c=1
    Cd = 2.0 * F_x_total
    Cdp = 2.0 * F_x_press
    Cdf = Cd - Cdp
    Cl = 2.0 * F_y_total

    print(f"PINN Total Drag (Cd):    {Cd:.5f}")
    print(f"  -> Pressure Drag (Cdp): {Cdp:.5f}")
    print(f"  -> Friction Drag (Cdf): {Cdf:.5f}")
    print(f"PINN Total Lift (Cl):    {Cl:.5f} (Should be ~0.0 for symmetric)")

    # 4. MASS CONSERVATION CHECK
    y_line = np.linspace(-3.0, 3.0, 2000)
    dy_line = y_line[1] - y_line[0]
    y_line_t = torch.tensor(y_line, dtype=torch.float32).view(-1, 1).to(device)

    x_in = torch.full_like(y_line_t, -2.0)
    u_in, _, _ = model(x_in, y_line_t)
    mass_in = torch.sum(u_in).item() * dy_line

    x_out = torch.full_like(y_line_t, 5.0)
    u_out, _, _ = model(x_out, y_line_t)
    mass_out = torch.sum(u_out).item() * dy_line

    print("\n--- PINN Mass Conservation ---")
    print(f"Inlet Mass Flux:  {mass_in:.5f}")
    print(f"Outlet Mass Flux: {mass_out:.5f}")
    print(f"Net Flux Loss:    {abs(mass_in - mass_out):.5e}")


def compute_openfoam_metrics(vtk_path):
    print("\n--- Evaluating OpenFOAM Physical Metrics ---")
    if not os.path.exists(vtk_path):
        print(f"Could not find {vtk_path}")
        return

    mesh = pv.read(vtk_path)
    if 'p' not in mesh.point_data and 'p' in mesh.cell_data:
        mesh = mesh.cell_data_to_point_data()

    mesh = mesh.compute_normals(cell_normals=True, point_normals=False)
    mesh = mesh.compute_cell_sizes()

    normals = mesh.cell_data['Normals']
    areas = mesh.cell_data['Area']
    p_foam = mesh.cell_data['p']

    # Fix normal direction (must point into fluid)
    centers = mesh.cell_centers().points
    le_idx = np.argmin(centers[:, 0])
    if normals[le_idx, 0] > 0:
        normals = -normals

    # Convert 3D extruded area back to 2D arc length
    Z_THICK = 0.1
    ds = areas / Z_THICK

    F_x_press = np.sum(-p_foam * normals[:, 0] * ds)
    Cdp = 2.0 * F_x_press

    print(f"OpenFOAM Pressure Drag (Cdp): {Cdp:.5f}")
    print("(Note: Total Drag Cd requires wallShearStress extraction from OpenFOAM)")
    print("-" * 50 + "\n")


if __name__ == "__main__":
    TAG = "2412"
    RE = 200.0
    MODEL_PATH = f"data/viscous_pinn_{TAG}_Re{int(RE)}_rej.pth"
    VTK_PATH = "data/airfoil_2035.vtk"

    compute_pinn_metrics(model_path=MODEL_PATH, Re=RE)
    compute_openfoam_metrics(vtk_path=VTK_PATH)