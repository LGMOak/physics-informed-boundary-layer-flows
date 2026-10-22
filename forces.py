"""
Recover wind-axis force coefficients (Cd, Cd_press, Cd_visc, Cl, Cm) from existing
OpenFOAM runs. No re-running of the solver or retraining of the operator needed.

Per case run_alpha_<a>/ it uses:
  postProcessing/forceCoeffs1/<t0>/forceCoeffs.dat   -> total body-axis coefficients
  VTK/airfoil/airfoil_<t>.vtk (latest one that has wallShearStress) -> surface p, tau

Checks (printed): closure of p + viscous vs forceCoeffs total, and the span thickness
implied by the mesh vs the Aref used in controlDict.
Usage: python post_forces.py [--root results --out results] [--aref 1.0] [--navg 100]
"""
import argparse, glob, math, os, re
import numpy as np
import pyvista as pv

ALPHAS = [-9, -6, -4.5, -3, -1.5, 0, 1.5, 2.25, 3, 4.5, 5.25, 6, 6.75, 9]


def read_force_coeffs(case, navg):
    files = sorted(glob.glob(f"{case}/postProcessing/forceCoeffs1/*/forceCoeffs.dat"))
    if not files:
        raise FileNotFoundError(f"no forceCoeffs.dat under {case}/postProcessing/forceCoeffs1")
    rows = []
    for fn in files:  # restarts create several time folders
        rows += [l.split() for l in open(fn) if l.strip() and not l.startswith("#")]
    d = np.array(rows, float)
    # columns: Time Cm Cd Cl Cl(f) Cl(r)  ; Cd/Cl here are along dragDir/liftDir in controlDict
    t, cm, cx, cy = d[:, 0], d[:, 1], d[:, 2], d[:, 3]
    n = min(navg, len(t))
    return cm[-n:].mean(), cx[-n:].mean(), cy[-n:].mean(), cx[-n:].std(), t[-1]


def rotate_to_wind(cx, cy, alpha_deg):
    """controlDict uses fixed dragDir=(1 0 0), liftDir=(0 1 0) but the freestream is
    rotated by alpha, so cx, cy are BODY-frame (x/y) coefficients."""
    a = math.radians(alpha_deg)
    cd = cx * math.cos(a) + cy * math.sin(a)
    cl = -cx * math.sin(a) + cy * math.cos(a)
    return cd, cl


def latest_vtk_with_wss(case):
    files = glob.glob(f"{case}/VTK/airfoil/airfoil_*.vtk")
    files.sort(key=lambda f: int(re.findall(r"\d+", os.path.basename(f))[-1]))
    for fn in reversed(files):
        m = pv.read(fn)
        if "wallShearStress" in m.cell_data and "p" in m.cell_data:
            return fn, m
    raise RuntimeError(f"{case}: no airfoil VTK containing both p and wallShearStress")


def face_area_vectors(mesh):
    """Newell area vector per polygon, using OpenFOAM face ordering (points out of the
    fluid domain, i.e. into the body). Returns Sf (n,3) and centres (n,3)."""
    f, pts = mesh.faces, mesh.points
    Sf, C, i = [], [], 0
    while i < len(f):
        n = f[i]; idx = f[i + 1:i + 1 + n]; i += n + 1
        p = pts[idx]; q = np.roll(p, -1, axis=0)
        Sf.append(0.5 * np.sum(np.cross(p, q), axis=0)); C.append(p.mean(axis=0))
    return np.array(Sf), np.array(C)


def process(case, alpha, aref, navg, outdir):
    cm_rep, cx_rep, cy_rep, cx_std, t_end = read_force_coeffs(case, navg)
    vtk_name, m = latest_vtk_with_wss(case)
    Sf, C = face_area_vectors(m)
    p = np.asarray(m.cell_data["p"], float)               # kinematic, rho = 1
    tau = np.asarray(m.cell_data["wallShearStress"], float)
    area = np.linalg.norm(Sf, axis=1)

    z = m.points[:, 2]
    span = z.max() - z.min()                              # extruded thickness
    # absolute forces implied by forceCoeffs (q = 0.5 rho U^2 = 0.5)
    F_tot = 0.5 * aref * np.array([cx_rep, cy_rep])
    Fp = (p[:, None] * Sf)[:, :2].sum(axis=0)             # +p*Sf: Sf points into the body
    Fv_raw = (tau * area[:, None])[:, :2].sum(axis=0)
    # wallShearStress sign convention differs between versions: pick the sign that closes
    errs = {s: np.linalg.norm(Fp + s * Fv_raw - F_tot) for s in (+1, -1)}
    s = min(errs, key=errs.get)
    Fv = s * Fv_raw
    closure = errs[s] / max(np.linalg.norm(F_tot), 1e-12)

    q2d = 0.5 * span                                      # 0.5 rho U^2 c t, c = 1
    cd_p, cl_p = rotate_to_wind(*(Fp / q2d), alpha)
    cd_v, cl_v = rotate_to_wind(*(Fv / q2d), alpha)
    cd, cl = cd_p + cd_v, cl_p + cl_v
    # moment about quarter chord from forceCoeffs: invariant to rotation, rescale to true span
    cm = cm_rep * aref / span

    # surface distributions (cell centres) for Cp(x), Cf(x) plots
    q = 0.5
    sf = Sf / area[:, None]
    np.savetxt(f"{outdir}/surface_alpha_{alpha}.csv",
               np.c_[C[:, 0], C[:, 1], p / q, s * tau[:, 0] / q, s * tau[:, 1] / q],
               delimiter=",", header="x,y,Cp,Ctau_x,Ctau_y", comments="")
    return dict(alpha=alpha, Cd=cd, Cd_press=cd_p, Cd_visc=cd_v, Cl=cl, Cm=cm,
                span=span, scale_rep_over_true=aref / span, closure_err=closure,
                visc_sign=s, vtk=os.path.basename(vtk_name), t_end=t_end,
                Cx_std=cx_std)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results", help="folder containing run_alpha_* dirs")
    ap.add_argument("--out", default="results", help="output folder")
    ap.add_argument("--aref", type=float, default=1.0, help="Aref used in controlDict")
    ap.add_argument("--navg", type=int, default=100)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    out = []
    for al in ALPHAS:
        case = f"{a.root}/run_alpha_{al}"
        try:
            out.append(process(case, al, a.aref, a.navg, a.out))
        except Exception as e:
            print(f"alpha={al}: SKIPPED ({e})")
    hdr = ["alpha", "Cd", "Cd_press", "Cd_visc", "Cl", "Cm"]
    print("  ".join(f"{h:>9}" for h in hdr))
    for r in out:
        print("  ".join(f"{r[h]:9.5f}" for h in hdr))
    print("\nchecks: span from mesh, reported/true scale, closure error (should be <~1%)")
    for r in out:
        print(f"alpha={r['alpha']:>3}  span={r['span']:.4f}  Aref/span={r['scale_rep_over_true']:.3f}  "
              f"closure={100*r['closure_err']:.2f}%  visc_sign={r['visc_sign']:+d}  "
              f"vtk={r['vtk']}  t_end={r['t_end']:.0f}")
    import csv
    with open(f"{a.out}/force_coefficients_wind_axes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    print(f"\nwrote {a.out}/force_coefficients_wind_axes.csv")
