"""Lift / drag / moment / Cp / Cf for each PINN run vs OpenFOAM (per unit span, c = U = rho = 1)."""
import os
import re
import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt

from analysis import (load_model, derivatives, to_tensor, as_np, foil_ring,
                      AIRFOILS, RUNS, NU)

# EDIT these to match your folders
PATHS = {
    "0012": dict(patch="data/0012/airfoil_3497.vtk", forces="data/0012/forces.dat"),
    "2412": dict(patch="data/2412/airfoil_3715.vtk", forces="data/2412/forces.dat"),
}
XC = 0.25  # moment reference (same as CofR in your controlDict)


# ---------------------------------------------------------------- geometry
def ring_geometry(xb, yb):
    """Segment midpoints, lengths, OUTWARD unit normals and tangents of a closed ring
    (orientation detected from the signed area, so CW/CCW both work)."""
    x2, y2 = np.roll(xb, -1), np.roll(yb, -1)
    dx, dy = x2 - xb, y2 - yb
    ds = np.hypot(dx, dy)
    s = 1.0 if np.sum(xb * y2 - x2 * yb) > 0 else -1.0   # +1 = counter-clockwise
    return 0.5 * (xb + x2), 0.5 * (yb + y2), ds, s * dy / ds, -s * dx / ds, dx / ds, dy / ds


# ---------------------------------------------------------------- PINN side
def pinn_loads(model, cfg):
    xb, yb, _ = foil_ring(cfg)
    xm, ym, ds, nx, ny, tx, ty = ring_geometry(xb, yb)
    g = derivatives(model, to_tensor(xm, True), to_tensor(ym, True), second=False)
    p, ux, uy, vx, vy = (as_np(g[k]) for k in ("p", "ux", "uy", "vx", "vy"))

    # traction on the body (rho = 1): -p n + nu (grad u + grad u^T) . n
    tvx = NU * (2 * ux * nx + (uy + vx) * ny)
    tvy = NU * ((uy + vx) * nx + 2 * vy * ny)
    tpx, tpy = -p * nx, -p * ny

    def force(a, b): return np.array([np.sum(a * ds), np.sum(b * ds)])
    def moment(a, b): return np.sum(((xm - XC) * b - ym * a) * ds)

    Fp, Fv = force(tpx, tpy), force(tvx, tvy)
    M = moment(tpx + tvx, tpy + tvy)
    cf = 2 * (tvx * tx + tvy * ty) * np.sign(tx + 1e-12)   # tangential, + = streamwise
    return dict(Cd=2 * (Fp[0] + Fv[0]), Cd_p=2 * Fp[0], Cd_v=2 * Fv[0],
                Cl=2 * (Fp[1] + Fv[1]), Cm=2 * M, xm=xm, ym=ym, Cp=2 * p, Cf=cf)


# ---------------------------------------------------------------- CFD side
def cfd_loads(paths):
    mesh = pv.read(paths["patch"])
    zmin, zmax = mesh.bounds[4], mesh.bounds[5]
    h = zmax - zmin                                     # extrusion depth
    last = [l for l in open(paths["forces"]) if l.strip() and not l.startswith("#")][-1]
    nums = [float(v) for v in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", last)]
    assert len(nums) == 19, (f"forces.dat last row has {len(nums)} numbers, expected 19 "
                             "(time + pressure/viscous/porous force + moment vectors). "
                             "Check the header and adjust the indices below.")
    Fp, Fv = np.array(nums[1:4]) / h, np.array(nums[4:7]) / h        # per unit span
    Mp, Mv = nums[10:13][2] / h, nums[13:16][2] / h                  # z-moments
    out = dict(depth=h, Cd=2 * (Fp[0] + Fv[0]), Cd_p=2 * Fp[0], Cd_v=2 * Fv[0],
               Cl=2 * (Fp[1] + Fv[1]), Cm=2 * (Mp + Mv))

    # surface distributions from the patch VTK (cell data), duplicates and base cap removed
    pts = np.round(mesh.cell_centers().points[:, :2], 8)
    pts, ui = np.unique(pts, axis=0, return_index=True)
    keep = ~((pts[:, 0] > 0.999) & (np.abs(pts[:, 1]) < 1e-3))
    out.update(x=pts[keep, 0], y=pts[keep, 1], Cp=2 * np.asarray(mesh.cell_data["p"]).ravel()[ui][keep])
    if "wallShearStress" in mesh.array_names:
        w = np.asarray(mesh.cell_data["wallShearStress"])[ui][keep]
        out["Cf"] = -2 * w[:, 0]          # OpenFOAM stores stress ON the fluid -> flip for the body
    return out


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    for name, cfg in AIRFOILS.items():
        paths = PATHS[name]
        if not os.path.exists(paths["forces"]):
            continue
        tag = f"{int(cfg['m'] * 100)}{int(cfg['p'] * 10)}{int(cfg['t'] * 100):02d}"
        cfd = cfd_loads(paths)
        print(f"\n=== NACA {name} (CFD depth = {cfd['depth']:.4f}) ===")
        print(f"{'':<14}{'Cd':>9}{'Cd_press':>10}{'Cd_visc':>9}{'Cl':>9}{'Cm':>9}")
        print(f"{'OpenFOAM':<14}{cfd['Cd']:9.4f}{cfd['Cd_p']:10.4f}{cfd['Cd_v']:9.4f}{cfd['Cl']:9.4f}{cfd['Cm']:9.4f}")

        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].plot(cfd["x"], cfd["Cp"], "k.", ms=2, label="OpenFOAM")
        if "Cf" in cfd:
            ax[1].plot(cfd["x"], cfd["Cf"], "k.", ms=2, label="OpenFOAM")
        for lbl, suf in RUNS.items():
            f = f"data/viscous_pinn_{tag}_Re200_{suf}_coverage.pth"
            if not os.path.exists(f):
                continue
            r = pinn_loads(load_model(f), cfg)
            print(f"{lbl:<14}{r['Cd']:9.4f}{r['Cd_p']:10.4f}{r['Cd_v']:9.4f}{r['Cl']:9.4f}{r['Cm']:9.4f}")
            top = r["ym"] >= 0
            ax[0].plot(r["xm"][top], r["Cp"][top], lw=1, label=lbl)
            ax[1].plot(r["xm"][top], r["Cf"][top], lw=1, label=lbl)
        ax[0].invert_yaxis(); ax[0].set_xlabel("x"); ax[0].set_ylabel("Cp"); ax[0].legend()
        ax[1].set_xlabel("x"); ax[1].set_ylabel("Cf (streamwise)")
        fig.suptitle(f"NACA {name}: surface Cp and Cf"); fig.tight_layout()
        os.makedirs("figures", exist_ok=True)
        fig.savefig(f"figures/forces_{name}.png", dpi=200)