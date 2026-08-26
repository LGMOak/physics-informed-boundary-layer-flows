"""
Generate a 2D-extruded NACA 0012 mesh (matching the PINN's domain: x in [-3,5], y in [-3,3])
with boundary-layer clustering suitable for a laminar simpleFoam run.
Output: naca_mesh.msh (v2.2 ASCII, readable by gmshToFoam)
"""
import gmsh
import numpy as np

# ---------- Airfoil geometry (same formula as naca_pinn.py, m=0, p=0, t=0.12) ----------
def naca_coords(m=0.0, p=0.0, t=0.12, n=160, c=1.0):
    """
    m: max camber (e.g. NACA 2412 -> m=0.02)
    p: location of max camber, tenths of chord (e.g. 2412 -> p=0.4)
    t: max thickness (2412 -> t=0.12)
    """
    beta = np.linspace(0, np.pi, n)
    x = (1 - np.cos(beta)) / 2

    yt = 5 * t * (0.2969*np.sqrt(x) - 0.1260*x - 0.3516*x**2 + 0.2843*x**3 - 0.1015*x**4)

    if m == 0.0 or p == 0.0:
        # symmetric case - your original behaviour
        yc = np.zeros_like(x)
        dyc_dx = np.zeros_like(x)
    else:
        yc = np.where(
            x < p,
            (m/p**2) * (2*p*x - x**2),
            (m/(1-p)**2) * ((1 - 2*p) + 2*p*x - x**2)
        )
        dyc_dx = np.where(
            x < p,
            (2*m/p**2) * (p - x),
            (2*m/(1-p)**2) * (p - x)
        )

    theta = np.arctan(dyc_dx)

    xu = x - yt*np.sin(theta)
    yu = yc + yt*np.cos(theta)
    xl = x + yt*np.sin(theta)
    yl = yc - yt*np.cos(theta)

    xb = np.concatenate([xu, xl[::-1][1:-1]]) * c
    yb = np.concatenate([yu, yl[::-1][1:-1]]) * c
    return xb, yb

xb, yb = naca_coords(m=0.02, p=0.4, t=0.12)

# Domain
X_MIN, X_MAX, Y_MIN, Y_MAX = -3.0, 8.0, -5.0, 5.0
Z_THICK = 0.1          # single-cell extrusion depth for 2D OpenFOAM case
FIRST_LAYER = 1e-4     # first cell height off the wall (chord units)
BL_RATIO = 1.2         # growth ratio through the boundary layer
BL_THICKNESS = 0.03    # total BL mesh thickness to resolve (chord units) - covers Re~1e4 case
FAR_SIZE = 0.15        # element size far from the airfoil (was 0.3 - too coarse for the wake)
NEAR_SIZE = 0.01       # element size just outside the BL block, along/near the airfoil

gmsh.initialize()
gmsh.model.add("naca0012")

# Airfoil boundary points/lines
pt_tags = [gmsh.model.geo.addPoint(xb[i], yb[i], 0, NEAR_SIZE) for i in range(len(xb) - 1)]
n_pts = len(pt_tags)
airfoil_lines = [gmsh.model.geo.addLine(pt_tags[i], pt_tags[(i + 1) % n_pts]) for i in range(n_pts)]
airfoil_loop = gmsh.model.geo.addCurveLoop(airfoil_lines)

# Outer rectangle
p1 = gmsh.model.geo.addPoint(X_MIN, Y_MIN, 0, FAR_SIZE)
p2 = gmsh.model.geo.addPoint(X_MAX, Y_MIN, 0, FAR_SIZE)
p3 = gmsh.model.geo.addPoint(X_MAX, Y_MAX, 0, FAR_SIZE)
p4 = gmsh.model.geo.addPoint(X_MIN, Y_MAX, 0, FAR_SIZE)
l_bottom = gmsh.model.geo.addLine(p1, p2)   # outlet-adjacent bottom
l_outlet = gmsh.model.geo.addLine(p2, p3)   # outlet (x = X_MAX)
l_top    = gmsh.model.geo.addLine(p3, p4)   # top
l_inlet  = gmsh.model.geo.addLine(p4, p1)   # inlet (x = X_MIN) - note: this alone isn't the full freestream set
outer_loop = gmsh.model.geo.addCurveLoop([l_bottom, l_outlet, l_top, l_inlet])

surf = gmsh.model.geo.addPlaneSurface([outer_loop, airfoil_loop])
gmsh.model.geo.synchronize()

# ---------- Boundary layer field along the airfoil ----------
bl_field = gmsh.model.mesh.field.add("BoundaryLayer")
gmsh.model.mesh.field.setNumbers(bl_field, "CurvesList", airfoil_lines)
gmsh.model.mesh.field.setNumber(bl_field, "Size", FIRST_LAYER)
gmsh.model.mesh.field.setNumber(bl_field, "Ratio", BL_RATIO)
gmsh.model.mesh.field.setNumber(bl_field, "Thickness", BL_THICKNESS)
gmsh.model.mesh.field.setNumber(bl_field, "Quads", 1)
gmsh.model.mesh.field.setAsBoundaryLayer(bl_field)

# ---------- Background size field: fine near airfoil, coarse far away ----------
dist_field = gmsh.model.mesh.field.add("Distance")
gmsh.model.mesh.field.setNumbers(dist_field, "CurvesList", airfoil_lines)
gmsh.model.mesh.field.setNumber(dist_field, "Sampling", 300)

thresh_field = gmsh.model.mesh.field.add("Threshold")
gmsh.model.mesh.field.setNumber(thresh_field, "InField", dist_field)
gmsh.model.mesh.field.setNumber(thresh_field, "SizeMin", NEAR_SIZE)
gmsh.model.mesh.field.setNumber(thresh_field, "SizeMax", FAR_SIZE)
gmsh.model.mesh.field.setNumber(thresh_field, "DistMin", 0.05)
gmsh.model.mesh.field.setNumber(thresh_field, "DistMax", 6.0)   # was 2.0 - wake extends well past 2c, this pushed coarsening out past your PINN's X_MAX=5 domain
gmsh.model.mesh.field.setAsBackgroundMesh(thresh_field)

gmsh.option.setNumber("Mesh.Algorithm", 6)
gmsh.model.geo.synchronize()

gmsh.model.mesh.generate(2)

# ---------- Extrude one cell in z for OpenFOAM's pseudo-2D convention ----------
ext = gmsh.model.geo.extrude([(2, surf)], 0, 0, Z_THICK, [1], recombine=True)
gmsh.model.geo.synchronize()

# ext[0] = top surface, ext[1] = volume, ext[2:] = side surfaces (in loop order: bottom, outlet, top, inlet, airfoil...)
vol_tag = ext[1][1]
side_surfaces = ext[2:]

gmsh.model.addPhysicalGroup(3, [vol_tag], name="internal")
gmsh.model.addPhysicalGroup(2, [surf], name="back")
gmsh.model.addPhysicalGroup(2, [ext[0][1]], name="front")

# side_surfaces order follows the curve-loop line order used to build outer_loop + airfoil_loop
gmsh.model.addPhysicalGroup(2, [side_surfaces[0][1]], name="bottom")
gmsh.model.addPhysicalGroup(2, [side_surfaces[1][1]], name="outlet")
gmsh.model.addPhysicalGroup(2, [side_surfaces[2][1]], name="top")
gmsh.model.addPhysicalGroup(2, [side_surfaces[3][1]], name="inlet")
gmsh.model.addPhysicalGroup(2, [s[1] for s in side_surfaces[4:]], name="airfoil")

gmsh.model.mesh.generate(3)

gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
gmsh.write("naca_mesh.msh")

n_nodes = len(gmsh.model.mesh.getNodes()[0])
n_elem = sum(len(e) for e in gmsh.model.mesh.getElements()[1])
print(f"Mesh written: naca_mesh.msh | nodes={n_nodes} | elements={n_elem}")

gmsh.finalize()
