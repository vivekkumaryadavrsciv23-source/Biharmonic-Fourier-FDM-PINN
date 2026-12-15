# Efficient PINN Architectures for Kirchhoff Plate Bending

> **Associated Paper:**  
> *"Mitigating the Fourth-Order Biharmonic Bottleneck in Physics-Informed Neural Networks: A Synergistic Fourier--Finite-Difference Framework with Exact Boundary Envelopes for Kirchhoff Plate Mechanics"*  
> Vivek Kumar Yadav, Kshitij Kumar Yadav, Rajesh Kumar  
> Department of Civil Engineering, Indian Institute of Technology (BHU), Varanasi

---

## 📌 Overview

This repository contains the complete implementation of a **40-case systematic benchmark** comparing four Physics-Informed Neural Network (PINN) architectures for solving the **Kirchhoff–Love thin plate bending problem** (biharmonic PDE).

**Key Results:**
- **FDM-PINN vs Vanilla PINN:** **13–56× faster** and up to **38× less GPU memory** (FFFF); **5–39× faster** and **12–66× less GPU memory** (SSSS)
- **Fourier-FDM vs Fourier-AD:** **6.2–89.2× faster** and **8.9–40.7× less GPU memory** (FFFF); **7.1–15.6× faster** and **4.7–14.0× less GPU memory** (SSSS)
- **Time-to-threshold & accuracy:** Fourier-FDM reaches deflection and moment thresholds **2.0–2.5× faster** than plain FDM with low multi-seed variance
- **Verified common references:** 300×300 Navier (SSSS) and 32×32 full-symmetry Beam-Ritz / 301×301 FD (FFFF)

---

## 🏗️ Architectures Compared

| # | Architecture | Residual Evaluation | Input Features |
|---|---|---|---|
| 1 | **Vanilla PINN** | Automatic differentiation (autograd) | Raw (x, y) |
| 2 | **FDM-PINN** | Finite-difference stencils | Raw (x, y) |
| 3 | **Fourier (DH) PINN** | Automatic differentiation | Deterministic Harmonic features |
| 4 | **Fourier-FDM PINN** | Finite-difference stencils | Deterministic Harmonic features |

All architectures use **hard boundary constraint enforcement** via squared-envelope ansatz functions.

---

## 📐 Problem Setup

- **PDE:** Biharmonic plate equation $D\nabla^4 w = q(x,y)$
- **Domain:** Unit square $[0,1]^2$
- **Boundary Conditions:** SSSS (Simply Supported) and FFFF (Fully Clamped)
- **Loading Types:** 5 cases — Sinusoidal, Uniform, Hydrostatic, Triangular Prism, Partial Patch

---

## 📁 Repository Structure

```
├── PINNs for Plates (Simply supported all edges)/
│   ├── 1 Venilla PINN/
│   │   ├── 1 sinusoidal loading/
│   │   ├── 2 uniform loading/
│   │   ├── 3 hydrostatic loading/
│   │   ├── 4 triangular prism loading/
│   │   └── 5 patch loading/
│   ├── 2 FDM PINN/
│   ├── 3 Fourier Vanilla PINN/
│   └── 4 Fourier FDM PINN/
│
├── PINNs for Plates (Fixed supported all edges)/
│   ├── Architecture 1 Vanilla PINN/
│   │   ├── 1 sinusoidal loading/
│   │   ├── 2 uniform loading/
│   │   ├── 3 hydrostatic loading/
│   │   ├── 4 triangular loading/
│   │   └── 5 partially loading/
│   ├── Architecture 2 FDM PINN/
│   ├── Architecture 3 Fourier Vanilla PINN/
│   └── Architecture 4 Fourier FDM PINN/
│
├── scripts/
│   ├── generate_all_figures.py    # Reproduce all paper figures
│   └── generate_comparative_figures.py
│
├── revision_benchmarks/
│   ├── reference_solvers.py       # Verified 300-term Navier & 32-term full-symmetry Beam-Ritz
│   ├── models_and_stencils.py     # Unified PINNs, 4th/2nd-order stencils, AD post-processing
│   ├── run_suite.py               # Ablations: grid refinement, penalty weight, non-square, multi-seed
│   ├── make_revision_figures.py   # Common-ref shared-scale & moment-Pareto figures
│   └── make_all_common_ref_figures.py
│
└── README.md
```

Each leaf folder contains:
- **`.ipynb`** — Jupyter notebook with full training code + results
- **`results/error_metrics.json`** — Deflection and moment error metrics
- **`results/cost_metrics.json`** — Training time, GPU memory, parameter count
- **`results/loss_balance.json`** — Training loss history summary

---

## ⚙️ Requirements

```bash
pip install torch numpy matplotlib scipy pandas jupyter
```

**Tested with:**
- Python 3.9+
- PyTorch 2.0+
- CUDA-capable GPU (recommended)

---

## 🚀 How to Run

### 1. Interactive Execution (Jupyter)

1. Clone the repository:
```bash
git clone https://github.com/vivekkumaryadavrsciv23-source/Efficient-PINN-Kirchhoff-Plate-Bending.git
cd Efficient-PINN-Kirchhoff-Plate-Bending
```

2. Open any benchmark notebook, for example:
```bash
jupyter notebook "PINNs for Plates (Simply supported all edges)/1 Venilla PINN/1 sinusoidal loading/Vanilla-PINN SINUSOIDAL loading.ipynb"
```

3. Run all cells (`Kernel → Restart & Run All`).

---

### 2. Command-Line Execution (Headless / Terminal / Server)

If you prefer running from the command line or on a remote GPU cluster without a browser, you can convert and run any notebook directly as a Python script:

```bash
# Convert notebook to a standard Python (.py) script:
jupyter nbconvert --to script "path/to/notebook.ipynb"
python "path/to/notebook.py"

# Or execute headlessly in terminal:
jupyter nbconvert --to notebook --execute "path/to/notebook.ipynb"
```

---

### 3. Reproducing Common-Reference Evaluation & Revision Ablations

To re-evaluate all 40 benchmark predictions against the verified common references (`Navier-300` and `Beam-Ritz-32`) and regenerate all revised figures:
```bash
cd revision_benchmarks
python make_revision_figures.py
python make_all_common_ref_figures.py
```

To run the controlled Phase 3 ablation suites (grid refinement, SSSS penalty sensitivity, non-square `1.5m x 1.0m` plate, 3-seed pilot, or full matched 4-architecture VM suite):
```bash
python revision_benchmarks/run_suite.py --suite grid_refinement
python revision_benchmarks/run_suite.py --suite penalty_sensitivity
python revision_benchmarks/run_suite.py --suite nonsquare
python revision_benchmarks/run_suite.py --suite pilot_multiseed_stencil
# Full 4-architecture matched suite (recommended on T4/cluster GPU):
python revision_benchmarks/run_suite.py --suite full_matched_vm
```

---

## 📊 Results Summary

### Deflection Accuracy (Relative L² Error)

| Architecture | SSSS Best | SSSS Worst | FFFF Best | FFFF Worst |
|---|---|---|---|---|
| Vanilla PINN | Sinusoidal | Patch | Sinusoidal | Patch |
| FDM-PINN | ≈ Vanilla | ≈ Vanilla | ≈ Vanilla | ≈ Vanilla |
| Fourier PINN | Improved | Improved | Improved | Improved |
| **Fourier-FDM PINN** | **Best** | **Best** | **Best** | **Best** |

> Full quantitative results are in each notebook's `results/error_metrics.json`

### Computational Efficiency

| Metric | FDM-PINN vs Vanilla |
|---|---|
| Wall-clock speedup | **13×–56×** |
| GPU memory reduction | **up to 37×** |
| Parameters | Same (~8,578) |

---

## 📝 Citation

If you use this code, please cite:

```bibtex
@article{yadav_pinn_plate,
  title   = {Comparative Assessment of Physics-Informed Neural Network Architectures 
             with Hard Boundary Constraints for Kirchhoff Plate Bending},
  author  = {Yadav, Vivek Kumar and Yadav, Kshitij Kumar and Kumar, Rajesh}
}
```

---

## 📬 Contact

**Vivek Kumar Yadav** — vivekkumaryadav.rs.civ23@iitbhu.ac.in  
Department of Civil Engineering, IIT (BHU), Varanasi — 221005, India
