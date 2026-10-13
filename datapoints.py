"""
Checks whether the load errors are a pipeline/geometry mismatch or genuine operator error.
Run from NACA/ (needs results/surface_alpha_0.csv from post_forces.py and the trained checkpoint).
  1. geometry: distance from the OpenFOAM wall faces to the operator's airfoil outline
  2. no-slip leakage of the operator on the wall (soft constraint in training)
  3. Cl(alpha) slope, operator vs OpenFOAM (shows the interpolation/extrapolation shape)
"""
import numpy as np
import shapely
import analysis as A

model = A.load_model()
xb, yb, poly = A.foil_ring()

# 1. geometry
x, y = np.loadtxt(A.SURFACE_CSV(0.0), delimiter=",", skiprows=1)[:, :2].T
d = shapely.distance(poly.boundary, shapely.points(x, y))
print(f"1. OpenFOAM wall faces to operator outline: mean {d.mean():.2e}, max {d.max():.2e}  (want << 1e-2)")

# 2. no-slip leakage at ring midpoints
xm, ym = A.ring_geometry(xb, yb)[:2]
print("\n2. NO-SLIP LEAKAGE |u| on the wall (true value 0)")
print(f"   {'alpha':>6} {'mean':>9} {'max':>9}")
for a in A.EVAL_ALPHAS:
    g = A.derivatives(model, a, xm, ym, second=False)
    sp = np.hypot(A.as_np(g["u"]), A.as_np(g["v"]))
    print(f"   {a:6.1f} {sp.mean():9.4f} {sp.max():9.4f}")

# 3. Cl slope
al = np.array(A.EVAL_ALPHAS)
cl_op = np.array([A.operator_loads(model, a)["Cl"] for a in al])
cl_cfd = np.array([A.cfd_loads(a)["Cl"] for a in al])
print("\n3. dCl/dalpha per degree between neighbouring angles")
print(f"   {'interval':>10} {'operator':>9} {'OpenFOAM':>9}")
for i in range(len(al) - 1):
    dd = al[i + 1] - al[i]
    print(f"   {al[i]:+4.0f}->{al[i+1]:+3.0f} {(cl_op[i+1]-cl_op[i])/dd:9.4f} {(cl_cfd[i+1]-cl_cfd[i])/dd:9.4f}")