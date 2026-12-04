# Physics-Informed Neural Networks and Deep Operator Networks for Singularly Perturbed Boundary Layer Flows

**Master of Science in Applied Mathematics (MATH7030)**  
School of Mathematics and Physics, The University of Queensland (2026)

---

## Overview

High-Reynolds-number boundary layer flows are governed by singularly perturbed partial differential equations in which viscous diffusion becomes restricted to thin shear layers of thickness $\mathcal{O}(\mathrm{Re}^{-1/2})$ adjacent to solid boundaries. Standard collocation-based scientific machine learning methods frequently suffer from spectral bias, stiff gradient pathology, and loss of wall-shear accuracy across sharp boundary layer transitions, adverse pressure gradients, and curved geometries.

This repository contains the numerical experiments, operator-learning architectures, finite-volume CFD benchmarks, and wind-tunnel trace-operator studies developed to investigate geometric constraints, boundary layer coordinate scaling, and operator generalization across canonical and aerodynamic shear flows.

---

## Repository Structure

```text
├── blasius/        # Zero-pressure-gradient flat-plate boundary layer (similarity & 2D PDE)
├── falkner-skan/   # Streamwise pressure-gradient boundary layers up to Hartree separation
├── joukowsky/      # Conformal mapping & geometric constraints on cambered/symmetric airfoils
├── naca/           # Viscous incompressible NACA 0012 & NACA 2412 RANS/OpenFOAM benchmarks
└── experiment/     # AEROLAB wind tunnel surface-pressure trace-operator reconstruction
```

*(Historical exploratory runs and ablation experiments for each problem are preserved under their respective prefixed branches: `blasius/*`, `falkner-skan/*`, `joukowsky/*`, `naca/*`, and `experiment/*`.)*

---

## Problem Formulations & Physical Scope

### 1. Blasius Boundary Layer (`blasius/`)
* **Physics:** Steady, incompressible, laminar flow over a semi-infinite flat plate at zero pressure gradient.
* **Mathematical Focus:** Investigates the non-linear third-order boundary value problem ($f''' + \frac{1}{2} f f'' = 0$) alongside the two-dimensional Prandtl boundary layer equations. Evaluates boundary-layer rescaled coordinates ($\eta = y \sqrt{U_\infty / \nu x}$), hard enforcement of no-slip and far-field asymptotic conditions, and wall-shear stress ($f''(0)$) convergence.

### 2. Falkner–Skan Wedge Flows (`falkner-skan/`)
* **Physics:** Self-similar laminar boundary layers subjected to streamwise power-law external velocity distributions $U_e(x) \propto x^m$, parameterized by the Hartree pressure-gradient parameter $\beta = \frac{2m}{m+1}$.
* **Mathematical Focus:** Examines model conditioning across favorable ($\beta > 0$) and adverse ($\beta < 0$) pressure gradients approaching the Hartree separation limit ($\beta \approx -0.1988$, where $f''(0) \to 0$). Analyzes spectral bias and stiffness as wall-normal velocity profiles develop inflection points prior to flow reversal.

### 3. Joukowsky Airfoil Geometry (`joukowsky/`)
* **Physics:** Inviscid and boundary-layer-coupled flow past symmetric and cambered Joukowsky profiles generated via conformal transformation of the unit circle.
* **Mathematical Focus:** Formulates exact analytical geometric constraints, surface normal/tangent projections, and Kutta trailing-edge conditions directly within physics-informed loss functionals and coordinate mappings.

### 4. Viscous NACA 0012 & NACA 2412 Airfoils (`naca/`)
* **Physics:** Steady, incompressible viscous flow over symmetric (NACA 0012) and cambered (NACA 2412) airfoils across varying Reynolds numbers and angles of attack ($\alpha$).
* **Mathematical Focus:** Combines finite-volume CFD reference solutions (OpenFOAM with Grid Convergence Index mesh-independence verification) with Physics-Informed Deep Operator Networks (PI-DeepONets) to map flow parameters and boundary conditions to velocity and surface pressure fields ($C_p$, $C_f$).

### 5. Experimental Wind Tunnel Trace-Operator Study (`experiment/`)
* **Physics:** Subsonic wind-tunnel testing of instrumented airfoil sections in an AEROLAB wind tunnel across incidence sweeps.
* **Mathematical Focus:** Evaluates boundary-to-interior trace operator learning—reconstructing full external flow fields and aerodynamic loads from sparse, noisy surface pressure-tap measurements ($C_p$ distributions) under experimental measurement uncertainty.

---

## Key Methodological Themes

* **Exact Geometric & Boundary Enforcement:** Replacing soft penalty boundary terms with analytical distance functions and hard-constrained ansätze to eliminate boundary-condition competition during optimization.
* **Singular Perturbation Scaling:** Rescaling wall-normal coordinates by $\mathrm{Re}^{1/2}$ to resolve steep near-wall velocity gradients without excessive collocation density.
* **Operator Generalization (PI-DeepONet):** Learning solution operators across parameterized families of pressure gradients ($\beta$), angles of attack ($\alpha$), and Reynolds numbers ($\mathrm{Re}$), bridging sparse boundary observations with governing conservation laws.