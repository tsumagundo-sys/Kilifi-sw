# SWI: Seawater Intrusion & Variable-Density Flow Solver

An open-source, finite element method (FEM) solver for coupled variable-density groundwater flow and solute transport. 

This codebase was built to solve a specific, high-stakes problem: **predicting the lifespan of coastal wells before they turn saline.** 

While traditional groundwater models (like MODFLOW/SEAWAT) are powerful, they are complex to set up for rapid, localized scenario testing. This repository provides a lightweight, dimension-independent FEM solver built from scratch in Python, specifically tailored for rapid assessment of coastal aquifers (such as the coral limestone and sandy aquifers of Kilifi, Kenya).

## 🎯 The Real-World Application

Coastal farmers and communities often invest heavily in boreholes without knowing the long-term salinity risk. This tool is designed to answer one practical question: **"At my current pumping rate and distance from the coast, how many years until this well becomes too salty to use?"**

By generating 2D cross-sections and running rapid scenario matrices, this solver can produce **Well Salinity Risk Assessments**—giving users actionable data to adjust pumping rates or relocate wells before capital is wasted.

---

## 🔬 Core Physics & Numerics

This solver handles the highly non-linear coupling between fluid flow and salt transport. 

*   **Flow:** Darcy's law with variable-density buoyancy terms (equivalent freshwater head formulation).
*   **Transport:** Advection-Dispersion Equation (ADE) with mechanical dispersion and molecular diffusion.
*   **Coupling:** Picard iteration (sequential coupling) to handle the density-concentration feedback loop.
*   **Numerics:** Galerkin FEM, Streamline Upwind Petrov-Galerkin (SUPG) stabilization for advection-dominated flows, and mass-lumping to prevent numerical oscillations.
*   **Meshing:** 1D/2D/3D mesh generation (via Gmsh) with local refinement near wells and the coastal interface.

---

## 📂 Repository Structure

```text
swi/
├── swi/                      # Core solver package
│   ├── config.py             # Simulation parameters and physical constants
│   ├── flow.py               # Groundwater flow equations
│   ├── transport.py          # Solute transport equations
│   ├── coupled.py            # Variable-density coupling (Picard iteration)
│   ├── upconing.py           # Well upconing analytical/empirical tools
│   ├── well.py               # Well boundary conditions & radial flow (Theis/Thiem)
│   ├── henry.py              # Henry problem benchmark setup
│   └── meshing.py            # Geometry and mesh generation tools
├── tests/                    # Automated verification suite (Pytest)
│   ├── test_poisson.py       # FEM convergence checks
│   ├── test_henry.py         # Coupled salt wedge benchmark
│   ├── test_transport1d.py   # Ogata-Banks analytical comparison
│   └── test_extrusion.py     # 2D to 3D consistency checks
├── benchmarks/               # Scripts to run and plot standard benchmarks
├── notebook/                 # Dated lab notebook logs (development history)
└── pyproject.toml            # Project dependencies and build config
