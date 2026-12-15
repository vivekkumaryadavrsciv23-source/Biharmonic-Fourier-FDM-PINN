"""
Turnkey Phase 3 benchmark runner for EABE-D-26-01636 revision.
Supports:
  --suite nonsquare           (R2 Major 6: 1.5x1.0 rectangular plate, FDM & Fourier-FDM, SSSS & FFFF)
  --suite penalty_sensitivity (R2 Major 4: SSSS zero-moment penalty weight lambda_M in {0.01,0.1,1,10,100})
  --suite grid_refinement     (R2 Major 2: nx=ny in {31, 51, 71, 101} on FFFF sinusoidal)
  --suite multiseed_fdm       (R1 #5 & R2 Major 5: 3-seed matched Fourier-FDM + 2nd-vs-4th stencil check)
  --suite full_matched_vm     (R1 #5, #6 & R2 Major 5: full 4-arch matched comparison across seeds for T4 VM)
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from models_and_stencils import train_and_evaluate, eval_fields_ad, Q0_DEFAULT, plate_rigidity
from reference_solvers import get_reference

OUT_ROOT = HERE / "results"


def save_run(tag, summary, model):
    run_dir = OUT_ROOT / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), run_dir / "best_weights.pt")

    # Save history CSV
    hist = summary.pop("history", [])
    if hist:
        with open(run_dir / "history.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(hist[0].keys()))
            w.writeheader()
            w.writerows(hist)

    # Save summary JSON
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Save evaluated 51x51 AD fields vs reference
    D = plate_rigidity()
    W_scale = Q0_DEFAULT / D
    M_scale = Q0_DEFAULT
    device = next(model.parameters()).device.type
    w_p, mx_p, my_p, mxy_p = eval_fields_ad(
        model, summary["a"], summary["b"], nx=51, ny=51,
        W_scale=W_scale, M_scale=M_scale, device=device
    )
    w_r, mx_r, my_r, mxy_r = get_reference(summary["bc"], summary["load"], a=summary["a"], b=summary["b"], nx=51, ny=51)
    xs = np.linspace(0.0, summary["a"], 51)
    ys = np.linspace(0.0, summary["b"], 51)
    Xg, Yg = np.meshgrid(xs, ys)
    with open(run_dir / "field_data.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["x_m", "y_m", "w_ref_m", "w_pred_m", "Mx_ref_Nmm", "Mx_pred_Nmm", "My_ref_Nmm", "My_pred_Nmm", "Mxy_ref_Nmm", "Mxy_pred_Nmm"])
        for x, y, wr0, wp0, mxr0, mxp0, myr0, myp0, mxyr0, mxyp0 in zip(
            Xg.ravel(), Yg.ravel(), w_r.ravel(), w_p.ravel(),
            mx_r.ravel(), mx_p.ravel(), my_r.ravel(), my_p.ravel(), mxy_r.ravel(), mxy_p.ravel()
        ):
            wr.writerow([x, y, wr0, wp0, mxr0, mxp0, myr0, myp0, mxyr0, mxyp0])
    return summary


def run_job(tag, **kwargs):
    sum_path = OUT_ROOT / tag / "summary.json"
    if sum_path.is_file():
        print(f"[SKIP - exists] {tag}", flush=True)
        return json.loads(sum_path.read_text(encoding="utf-8"))
    print(f"[RUN] {tag} -> {kwargs}", flush=True)
    summary, model = train_and_evaluate(**kwargs)
    saved = save_run(tag, summary, model)
    print(
        f"[DONE] {tag} | time={saved['total_train_time_s']:.1f}s | mem={saved['peak_gpu_mb']:.1f}MB "
        f"| ctr_err={saved['center_pct_err']:.4f}% | relL2={saved['w_rel_l2']:.3e} | Mx_rms={saved['mx_rms']:.4f}",
        flush=True,
    )
    return saved


def suite_nonsquare():
    jobs = []
    for bc in ["SSSS", "FFFF"]:
        for load in ["sinusoidal", "uniform"]:
            for arch in ["fdm", "fourier_fdm"]:
                jobs.append((f"nonsquare_1p5x1/{bc}_{load}_{arch}", dict(
                    arch=arch, bc=bc, load_name=load, a=1.5, b=1.0, nx=51, ny=51, epochs=15000, seed=42
                )))
    return jobs


def suite_penalty_sensitivity():
    jobs = []
    for load in ["sinusoidal", "uniform"]:
        for lam in [0.01, 0.1, 1.0, 10.0, 100.0]:
            jobs.append((f"penalty_ssss/{load}_fourier_fdm_lam{lam}", dict(
                arch="fourier_fdm", bc="SSSS", load_name=load, epochs=15000, seed=42, ssss_moment_weight=lam
            )))
    return jobs


def suite_grid_refinement():
    jobs = []
    for n in [31, 51, 71, 101]:
        for arch in ["fdm", "fourier_fdm"]:
            jobs.append((f"grid_refinement/FFFF_sinusoidal_{arch}_N{n}", dict(
                arch=arch, bc="FFFF", load_name="sinusoidal", nx=n, ny=n, epochs=15000, seed=42
            )))
    return jobs


def suite_multiseed_fdm():
    jobs = []
    for bc in ["SSSS", "FFFF"]:
        for load in ["sinusoidal", "uniform", "hydrostatic", "triangular", "patch"]:
            ep = 45000 if load == "patch" else 15000
            for arch in ["fdm", "fourier_fdm"]:
                for seed in [42, 123, 999]:
                    jobs.append((f"matched_fdm_3seed/{bc}_{load}_{arch}_s{seed}", dict(
                        arch=arch, bc=bc, load_name=load, epochs=ep, seed=seed,
                        harmonic_indices=(1, 2, 3, 4), use_products=True, grad_clip=1.0, fd_order=4
                    )))
    # Add 2nd-order vs 4th-order stencil ablation on FFFF sinusoidal & uniform
    for load in ["sinusoidal", "uniform"]:
        jobs.append((f"stencil_ablation/FFFF_{load}_fourier_fdm_ord2", dict(
            arch="fourier_fdm", bc="FFFF", load_name=load, epochs=15000, seed=42, fd_order=2
        )))
    return jobs


def suite_full_matched_vm():
    jobs = []
    for bc in ["SSSS", "FFFF"]:
        for load in ["sinusoidal", "uniform", "hydrostatic", "triangular", "patch"]:
            ep = 45000 if load == "patch" else 15000
            for arch in ["vanilla", "fdm", "fourier", "fourier_fdm"]:
                for seed in [42, 123, 999]:
                    jobs.append((f"full_matched/{bc}_{load}_{arch}_s{seed}", dict(
                        arch=arch, bc=bc, load_name=load, epochs=ep, seed=seed,
                        harmonic_indices=(1, 2, 3, 4), use_products=True, grad_clip=1.0, fd_order=4
                    )))
    return jobs


def suite_pilot_multiseed_stencil():
    """Fast 8-job pilot: FFFF sinusoidal 3-seed (FDM & Fourier-FDM) + 2nd-vs-4th order stencil check."""
    jobs = []
    for arch in ["fdm", "fourier_fdm"]:
        for seed in [42, 123, 999]:
            jobs.append((f"pilot_multiseed/FFFF_sinusoidal_{arch}_s{seed}", dict(
                arch=arch, bc="FFFF", load_name="sinusoidal", epochs=15000, seed=seed,
                harmonic_indices=(1, 2, 3, 4), use_products=True, grad_clip=1.0, fd_order=4
            )))
    for load in ["sinusoidal", "uniform"]:
        jobs.append((f"stencil_ablation/FFFF_{load}_fourier_fdm_ord2", dict(
            arch="fourier_fdm", bc="FFFF", load_name=load, epochs=15000, seed=42, fd_order=2
        )))
        jobs.append((f"stencil_ablation/FFFF_{load}_fourier_fdm_ord4", dict(
            arch="fourier_fdm", bc="FFFF", load_name=load, epochs=15000, seed=42, fd_order=4
        )))
    return jobs


def suite_pilot_matched_ad():
    """Run matched Vanilla (dim=2) & Fourier-AD (dim=34, clip=1.0) on FFFF sinusoidal (seed 42)."""
    return [
        ("pilot_matched_ad/FFFF_sinusoidal_vanilla_s42", dict(
            arch="vanilla", bc="FFFF", load_name="sinusoidal", epochs=15000, seed=42,
            grad_clip=1.0
        )),
        ("pilot_matched_ad/FFFF_sinusoidal_fourier_s42", dict(
            arch="fourier", bc="FFFF", load_name="sinusoidal", epochs=15000, seed=42,
            harmonic_indices=(1, 2, 3, 4), use_products=True, grad_clip=1.0
        )),
    ]


SUITES = {
    "nonsquare": suite_nonsquare,
    "penalty_sensitivity": suite_penalty_sensitivity,
    "grid_refinement": suite_grid_refinement,
    "pilot_multiseed_stencil": suite_pilot_multiseed_stencil,
    "pilot_matched_ad": suite_pilot_matched_ad,
    "multiseed_fdm": suite_multiseed_fdm,
    "full_matched_vm": suite_full_matched_vm,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", required=True, choices=list(SUITES.keys()))
    args = parser.parse_args()
    jobs = SUITES[args.suite]()
    print(f"Suite '{args.suite}': {len(jobs)} jobs", flush=True)
    for tag, kw in jobs:
        run_job(tag, **kw)
