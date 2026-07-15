# NACA 0012 laminar validation case (simpleFoam)

Domain matches your PINN exactly: x in [-3, 5], y in [-3, 3], chord = 1, LE at x=0, TE at x=1.
Default Re = 10,000 (change `nu` in `constant/transportProperties` to match whatever Re you're
comparing against — the formula is `nu = U_inf * c / Re`, with U_inf = c = 1).

## 0. Install OpenFOAM (one-time)

```bash
sudo sh -c "wget -O - https://dl.openfoam.org/gpg.key > /etc/apt/trusted.gpg.d/openfoam.asc"
sudo add-apt-repository http://dl.openfoam.org/ubuntu
sudo apt update
sudo apt install openfoam13          # installs ParaView too if you don't have it
echo "source /opt/openfoam13/etc/bashrc" >> ~/.bashrc
source ~/.bashrc
```
(Adjust the package name/version if your Ubuntu release needs a different OpenFOAM version —
check https://openfoam.org/download for the current instructions if this fails.)

Install gmsh's python API if you don't already have it:
```bash
pip install gmsh --break-system-packages
```

## 1. Generate the mesh

```bash
python3 generate_naca_mesh.py
```
This writes `naca_mesh.msh` — a boundary-layer-graded mesh around the NACA 0012 (first cell
height 1e-4c, growth ratio 1.2, resolved out to 0.03c), extruded one cell in z for OpenFOAM's
pseudo-2D convention, with physical groups: `inlet`, `outlet`, `top`, `bottom`, `airfoil`,
`front`/`back` (empty). I tested this script end-to-end — it runs clean (0 mesh errors,
~23.5k nodes / ~50.7k cells at the settings above).

If you change Re a lot, you should also change the BL settings in the script:
`FIRST_LAYER`, `BL_RATIO`, `BL_THICKNESS` — thinner boundary layer at higher Re needs a
thinner first cell and/or a thinner total BL block. Rule of thumb: aim for the BL block
thickness to be a bit bigger than your delta estimate at x/c=1 (i.e. the thickest point),
and enough layers (~20+) to resolve the profile, not just the wall value.

## 2. Convert to OpenFOAM format

```bash
gmshToFoam naca_mesh.msh
```
Run from inside this case folder (where `system/`, `constant/`, `0/` already live).
This creates `constant/polyMesh/`.

**Important gotcha**: `gmshToFoam` doesn't know your physical surfaces are boundary
patch *types* — it just imports them as generic `patch`. You need to fix the patch types
by hand: open `constant/polyMesh/boundary` and change `front` and `back` from `patch` to
`empty`, and change `airfoil` from `patch` to `wall`. (`inlet`/`outlet`/`top`/`bottom` can
stay as `patch` — the actual BC behavior is controlled in `0/U` and `0/p`, not here — but
it's good practice to mark them appropriately too.)

## 3. Check the mesh

```bash
checkMesh
```
Look for "Mesh OK" at the end. Non-orthogonality and skewness warnings for a small number
of cells near the boundary-layer/farfield transition are common and usually fine; a large
number of "highly non-orthogonal" cells means the size-field transition (in the gmsh script)
is too aggressive and needs smoothing (increase `DistMax` or reduce the size ratio).

## 4. Run

```bash
simpleFoam > log.simpleFoam 2>&1 &
tail -f log.simpleFoam
```
Watch the residuals — this is a steady solver, so it should converge (residuals dropping
several orders of magnitude, ideally below the `residualControl` values in
`system/fvSolution`) over a few hundred to ~2000 iterations for this size of case.
If it diverges, it's almost always the mesh (too aggressive BL first-cell/growth-ratio
combination) rather than the solver settings.

## 5. Postprocess

- **Force/pressure coefficients**: written live to `postProcessing/forceCoeffs1/0/coefficient.dat`
  during the run (Cd, Cl vs iteration — should plateau once converged).
- **Wall shear stress** (→ Cf): `postProcessing/wallShearStress1/0/wallShearStress.dat`.
- **Full field, for comparing against your PINN's u/v/p plots**: just run
  ```bash
  paraFoam
  ```
  from this folder — it opens the whole solved field directly (no VTK export needed).
  For a numeric comparison rather than eyeballing, use `postProcess -func writeCellCentres`
  then sample U/p onto the same (x, y) grid you use for your PINN plots, e.g. with
  `pyvista` reading the case via its OpenFOAM reader, and diff directly.

## Sanity checks before you trust any of it

- `checkMesh` reports "Mesh OK", non-orthogonality mostly low.
- Residuals actually converge (don't just stop at `endTime` mid-descent — extend
  `endTime` if they haven't flattened).
- Cd/Cl in `coefficient.dat` have plateaued, not still drifting.
- Mesh-independence: halve `FIRST_LAYER` (or globally refine) and rerun — Cp/Cf shouldn't
  change much if you already had a resolved mesh.
- Since this is NACA 0012 at alpha=0 (symmetric, m=p=0), Cl should come out ~0 and the
  Cp/Cf curves should be symmetric top/bottom — same self-check as I suggested for
  your PINN, and if OpenFOAM doesn't satisfy it either, look at the mesh before
  trusting either result.
