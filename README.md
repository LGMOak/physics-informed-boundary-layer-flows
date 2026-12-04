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