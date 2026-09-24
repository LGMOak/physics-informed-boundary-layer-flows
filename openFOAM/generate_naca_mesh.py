import argparse
import gmsh
import numpy as np

def naca_coords(m=0., p=0.0, t=0.12, n=160, c=1.0):
    beta = np.linspace(0, np.pi, n)
    x = (1 - np.cos(beta)) / 2
    yt = 5 * t * (0.2969*np.sqrt(x) - 0.1260*x - 0.3516*x**2 + 0.2843*x**3 - 0.1015*x**4)
    if m == 0.0 or p == 0.0:
        yc = np.zeros_like(x)
        dyc_dx = np.zeros_like(x)
    else:
        yc = np.where(x < p, (m/p**2)*(2*p*x - x**2), (m/(1-p)**2)*((1-2*p) + 2*p*x - x**2))
        dyc_dx = np.where(x < p, (2*m/p**2)*(p-x), (2*m/(1-p)**2)*(p-x))
    theta = np.arctan(dyc_dx)
    xu = x - yt*np.sin(theta); yu = yc + yt*np.cos(theta)
    xl = x + yt*np.sin(theta); yl = yc - yt*np.cos(theta)
    xb = np.concatenate([xu, xl[::-1][:-1]]) * c
    yb = np.concatenate([yu, yl[::-1][:-1]]) * c
    return xb, yb

def generate_mesh(refinement_level=0, r=np.sqrt(2), n_surface_pts=160, output_path=None):
    scale = r ** (-refinement_level)
    X_MIN, X_MAX, Y_MIN, Y_MAX = -5.0, 8.0, -5.0, 5.0
    Z_THICK = 0.1
    FIRST_LAYER = 1e-4 * scale
    BL_RATIO = 1.2
    BL_THICKNESS = 0.03
    FAR_SIZE = 0.15 * scale
    NEAR_SIZE = 0.01 * scale
    n_pts_level = max(80, int(round(n_surface_pts * scale**-0.5)))

    if output_path is None:
        output_path = f"naca_mesh_L{refinement_level}.msh"

    xb, yb = naca_coords(n=n_pts_level)

    gmsh.initialize()
    gmsh.model.add(f"naca0012_L{refinement_level}")

    pt_tags = [gmsh.model.geo.addPoint(xb[i], yb[i], 0, NEAR_SIZE) for i in range(len(xb))]
    n_pts = len(pt_tags)
    airfoil_lines = [gmsh.model.geo.addLine(pt_tags[i], pt_tags[(i+1) % n_pts]) for i in range(n_pts)]
    airfoil_loop = gmsh.model.geo.addCurveLoop(airfoil_lines)

    p1 = gmsh.model.geo.addPoint(X_MIN, Y_MIN, 0, FAR_SIZE)
    p2 = gmsh.model.geo.addPoint(X_MAX, Y_MIN, 0, FAR_SIZE)
    p3 = gmsh.model.geo.addPoint(X_MAX, Y_MAX, 0, FAR_SIZE)
    p4 = gmsh.model.geo.addPoint(X_MIN, Y_MAX, 0, FAR_SIZE)
    l_bottom = gmsh.model.geo.addLine(p1, p2)
    l_outlet = gmsh.model.geo.addLine(p2, p3)
    l_top    = gmsh.model.geo.addLine(p3, p4)
    l_inlet  = gmsh.model.geo.addLine(p4, p1)
    outer_loop = gmsh.model.geo.addCurveLoop([l_bottom, l_outlet, l_top, l_inlet])

    surf = gmsh.model.geo.addPlaneSurface([outer_loop, airfoil_loop])
    gmsh.model.geo.synchronize()

    bl_field = gmsh.model.mesh.field.add("BoundaryLayer")
    gmsh.model.mesh.field.setNumbers(bl_field, "CurvesList", airfoil_lines)
    gmsh.model.mesh.field.setNumber(bl_field, "Size", FIRST_LAYER)
    gmsh.model.mesh.field.setNumber(bl_field, "Ratio", BL_RATIO)
    gmsh.model.mesh.field.setNumber(bl_field, "Thickness", BL_THICKNESS)
    gmsh.model.mesh.field.setNumber(bl_field, "Quads", 1)
    gmsh.model.mesh.field.setAsBoundaryLayer(bl_field)

    dist_field = gmsh.model.mesh.field.add("Distance")
    gmsh.model.mesh.field.setNumbers(dist_field, "CurvesList", airfoil_lines)
    gmsh.model.mesh.field.setNumber(dist_field, "Sampling", 300)

    thresh_field = gmsh.model.mesh.field.add("Threshold")
    gmsh.model.mesh.field.setNumber(thresh_field, "InField", dist_field)
    gmsh.model.mesh.field.setNumber(thresh_field, "SizeMin", NEAR_SIZE)
    gmsh.model.mesh.field.setNumber(thresh_field, "SizeMax", FAR_SIZE)
    gmsh.model.mesh.field.setNumber(thresh_field, "DistMin", 0.05)
    gmsh.model.mesh.field.setNumber(thresh_field, "DistMax", 2.0)
    gmsh.model.mesh.field.setAsBackgroundMesh(thresh_field)

    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.model.geo.synchronize()
    gmsh.model.mesh.generate(2)

    ext = gmsh.model.geo.extrude([(2, surf)], 0, 0, Z_THICK, [1], recombine=True)
    gmsh.model.geo.synchronize()
    vol_tag = ext[1][1]
    side_surfaces = ext[2:]

    gmsh.model.addPhysicalGroup(3, [vol_tag], name="internal")
    gmsh.model.addPhysicalGroup(2, [surf], name="back")
    gmsh.model.addPhysicalGroup(2, [ext[0][1]], name="front")
    gmsh.model.addPhysicalGroup(2, [side_surfaces[0][1]], name="bottom")
    gmsh.model.addPhysicalGroup(2, [side_surfaces[1][1]], name="outlet")
    gmsh.model.addPhysicalGroup(2, [side_surfaces[2][1]], name="top")
    gmsh.model.addPhysicalGroup(2, [side_surfaces[3][1]], name="inlet")
    gmsh.model.addPhysicalGroup(2, [s[1] for s in side_surfaces[4:]], name="airfoil")

    gmsh.model.mesh.generate(3)
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
    gmsh.write(output_path)

    n_nodes = len(gmsh.model.mesh.getNodes()[0])
    n_elem = sum(len(e) for e in gmsh.model.mesh.getElements()[1])
    print(f"[L{refinement_level}] Mesh written: {output_path} | nodes={n_nodes} | elements={n_elem}")
    gmsh.finalize()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--output", type=str, default=None)
    args = ap.parse_args()
    generate_mesh(refinement_level=args.level, output_path=args.output)