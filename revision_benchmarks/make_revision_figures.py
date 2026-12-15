"""
Generate updated & new publication figures for EABE-D-26-01636 revision:
  1. Shared-scale deflection error comparison & shared-scale Mx error comparison (FFFF sinusoidal, R1 #8)
  2. Common-reference re-scored comparative figures with N·m/m labels + Moment-error vs cost Pareto (R1 #6, #10)
  3. Phase 3 ablation figures: Grid refinement (R2 Maj 2), SSSS penalty sensitivity (R2 Maj 4), Non-square 1.5x1.0 (R2 Maj 6)
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from reference_solvers import get_reference

REPO = HERE.parent
REV_FIG_BASE = Path(
    r"d:\# VIVEK\PAPER SUBMISSION\Paper 1 Submission (Mitigating the Fourth-Order Biharmonic Bottleneck in PINNs )\Engg Analysis with Boundary Elements\revised_manuscript\figures"
)
(REV_FIG_BASE / "main_body").mkdir(parents=True, exist_ok=True)
(REV_FIG_BASE / "comparative").mkdir(parents=True, exist_ok=True)
(REV_FIG_BASE / "revision").mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 14,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 10,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# Exact canonical result folders (fixing the stale duplicate folders found during audit)
CANONICAL_RESULTS = {
    ("SSSS", "sinusoidal", "Vanilla"): r"PINNs for Plates (Simply supported all edges)\1 Venilla PINN\1 sinusoidal loading\results\Vanilla_PINN_HardBC",
    ("SSSS", "sinusoidal", "FDM"): r"PINNs for Plates (Simply supported all edges)\2 FDM PINN\1 sinusoidal loading\results\FDM_PINN_HardBC",
    ("SSSS", "sinusoidal", "Fourier"): r"PINNs for Plates (Simply supported all edges)\3 Fourier Vanilla PINN\1 sinusoidal loading\results\DH_PINN_Modal_HardBC",
    ("SSSS", "sinusoidal", "FourierFDM"): r"PINNs for Plates (Simply supported all edges)\4 Fourier FDM PINN\1 sinusoidal loading\results\DH_FDM_PINN_HardBC",
    ("SSSS", "uniform", "Vanilla"): r"PINNs for Plates (Simply supported all edges)\1 Venilla PINN\2 uniform loading\results\Vanilla_PINN_HardBC_Uniform",
    ("SSSS", "uniform", "FDM"): r"PINNs for Plates (Simply supported all edges)\2 FDM PINN\2 uniform loading\results\FDM_PINN_HardBC_uniform",
    ("SSSS", "uniform", "Fourier"): r"PINNs for Plates (Simply supported all edges)\3 Fourier Vanilla PINN\2 uniform loading\results\DH_PINN_Modal_HardBC_Uniform",
    ("SSSS", "uniform", "FourierFDM"): r"PINNs for Plates (Simply supported all edges)\4 Fourier FDM PINN\2 uniform loading\results\DH_FDM_PINN_Modal_HardBC_Uniform",
    ("SSSS", "hydrostatic", "Vanilla"): r"PINNs for Plates (Simply supported all edges)\1 Venilla PINN\3 hydrostatic loading\results\Vanilla_PINN_HardBC_Hydrostatic",
    ("SSSS", "hydrostatic", "FDM"): r"PINNs for Plates (Simply supported all edges)\2 FDM PINN\3 hydrostatic loading\results\FDM_PINN_HardBC_hydrostatic",
    ("SSSS", "hydrostatic", "Fourier"): r"PINNs for Plates (Simply supported all edges)\3 Fourier Vanilla PINN\3 hydrosatatic loading\results\DH_PINN_Modal_HardBC_Hydrostatic",
    ("SSSS", "hydrostatic", "FourierFDM"): r"PINNs for Plates (Simply supported all edges)\4 Fourier FDM PINN\3 hydrostatic loading\results\DH_FDM_PINN_Modal_HardBC_Hydrostatic",
    ("SSSS", "triangular", "Vanilla"): r"PINNs for Plates (Simply supported all edges)\1 Venilla PINN\4 triangular prism loading\results\Vanilla_PINN_HardBC_triangular",
    ("SSSS", "triangular", "FDM"): r"PINNs for Plates (Simply supported all edges)\2 FDM PINN\4 triangular loading\results\FDM_PINN_HardBC_triangular",
    ("SSSS", "triangular", "Fourier"): r"PINNs for Plates (Simply supported all edges)\3 Fourier Vanilla PINN\4 triangular loading\results\DH_PINN_Modal_HardBC_Triangular",
    ("SSSS", "triangular", "FourierFDM"): r"PINNs for Plates (Simply supported all edges)\4 Fourier FDM PINN\4 triangular loading\results\DH_FDM_PINN_Modal_HardBC_Triangular",
    ("SSSS", "patch", "Vanilla"): r"PINNs for Plates (Simply supported all edges)\1 Venilla PINN\5 patch loading\results\Vanilla_PINN_HardBC_partial_patch",
    ("SSSS", "patch", "FDM"): r"PINNs for Plates (Simply supported all edges)\2 FDM PINN\5 partially patch loading\results\FDM_PINN_HardBC_partial_patch",
    ("SSSS", "patch", "Fourier"): r"PINNs for Plates (Simply supported all edges)\3 Fourier Vanilla PINN\5 partially patch loading\results\DH_PINN_Modal_HardBC_PartialUniform",
    ("SSSS", "patch", "FourierFDM"): r"PINNs for Plates (Simply supported all edges)\4 Fourier FDM PINN\5 partially loading\results\DH_FDM_PINN_Modal_HardBC_Patch",

    ("FFFF", "sinusoidal", "Vanilla"): r"PINNs for Plates (Fixed supported all edges)\Architecture 1 Vanilla PINN\1 sinusoidal loading\results\Vanilla_PINN_FFFF_Clamped_HardBC",
    ("FFFF", "sinusoidal", "FDM"): r"PINNs for Plates (Fixed supported all edges)\Architecture 2 FDM PINN\1 sinusoidal loading\results\FDM_PINN_HardBC_Sinusoidal_FFFF",
    ("FFFF", "sinusoidal", "Fourier"): r"PINNs for Plates (Fixed supported all edges)\Architecture 3 Fourier Vanilla PINN\1 sinusoidal loading\results\DH_PINN_Modal_HardBC_FFFF_Sinusoidal",
    ("FFFF", "sinusoidal", "FourierFDM"): r"PINNs for Plates (Fixed supported all edges)\Architecture 4 Fourier FDM PINN\1 sinusoidal loading\results\DH_FDM_PINN_HardBC_FFFF",
    ("FFFF", "uniform", "Vanilla"): r"PINNs for Plates (Fixed supported all edges)\Architecture 1 Vanilla PINN\2 uniform loading\results\Vanilla_PINN_HardBC_Uniform_FFFF",
    ("FFFF", "uniform", "FDM"): r"PINNs for Plates (Fixed supported all edges)\Architecture 2 FDM PINN\2 uniform loading\results\FDM_PINN_HardBC_uniform_FFFF",
    ("FFFF", "uniform", "Fourier"): r"PINNs for Plates (Fixed supported all edges)\Architecture 3 Fourier Vanilla PINN\2 uniform loading\results\DH_PINN_Modal_HardBC_FFFF_Uniform",
    ("FFFF", "uniform", "FourierFDM"): r"PINNs for Plates (Fixed supported all edges)\Architecture 4 Fourier FDM PINN\2 uniform loading\results\DH_FDM_PINN_HardBC_FFFF",
    ("FFFF", "hydrostatic", "Vanilla"): r"PINNs for Plates (Fixed supported all edges)\Architecture 1 Vanilla PINN\3 hydrostatic loading\results\Vanilla_PINN_HardBC_Hydrostatic_FFFF",
    ("FFFF", "hydrostatic", "FDM"): r"PINNs for Plates (Fixed supported all edges)\Architecture 2 FDM PINN\3 hydrostatic loading\results\FDM_PINN_HardBC_hydrostatic_FFFF",
    ("FFFF", "hydrostatic", "Fourier"): r"PINNs for Plates (Fixed supported all edges)\Architecture 3 Fourier Vanilla PINN\3 hydrostatic loading\results\DH_PINN_Modal_HardBC_Hydrostatic_FFFF",
    ("FFFF", "hydrostatic", "FourierFDM"): r"PINNs for Plates (Fixed supported all edges)\Architecture 4 Fourier FDM PINN\3 hydrostatic loading\results\DH_FDM_PINN_Modal_HardBC_Hydrostatic_FFFF",
    ("FFFF", "triangular", "Vanilla"): r"PINNs for Plates (Fixed supported all edges)\Architecture 1 Vanilla PINN\4 triangular loading\results\Vanilla_PINN_FFFF_Clamped_HardBC_triangular",
    ("FFFF", "triangular", "FDM"): r"PINNs for Plates (Fixed supported all edges)\Architecture 2 FDM PINN\4  triangular loading\results\FDM_PINN_HardBC_FFFF_triangular",
    ("FFFF", "triangular", "Fourier"): r"PINNs for Plates (Fixed supported all edges)\Architecture 3 Fourier Vanilla PINN\4 triangular loading\results\DH_PINN_Modal_HardBC_Triangular_FFFF",
    ("FFFF", "triangular", "FourierFDM"): r"PINNs for Plates (Fixed supported all edges)\Architecture 4 Fourier FDM PINN\4 triangular loading\results\DH_FDM_PINN_Modal_HardBC_Triangular_FFFF",
    ("FFFF", "patch", "Vanilla"): r"PINNs for Plates (Fixed supported all edges)\Architecture 1 Vanilla PINN\5 partially loading\results\Vanilla_PINN_HardBC_partial_patch_FFFF",
    ("FFFF", "patch", "FDM"): r"PINNs for Plates (Fixed supported all edges)\Architecture 2 FDM PINN\5 partially loading\results\FDM_PINN_partial_patch_FFFF",
    ("FFFF", "patch", "Fourier"): r"PINNs for Plates (Fixed supported all edges)\Architecture 3 Fourier Vanilla PINN\5 partial loading\results\DH_PINN_partial_patch_FFFF",
    ("FFFF", "patch", "FourierFDM"): r"PINNs for Plates (Fixed supported all edges)\Architecture 4 Fourier FDM PINN\5 partial loading\results\DH_FDM_PINN_Modal_HardBC_Patch_FFFF",
}


def load_csv_51(rdir):
    with open(rdir / "field_data.csv", "r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    n = int(round(np.sqrt(len(rows))))
    def arr(k):
        return np.array([float(r[k]) for r in rows], dtype=np.float64).reshape(n, n)
    x, y = arr("x_nd"), arr("y_nd")
    w, mx, my, mxy = arr("w_dim_pred"), arr("Mx_dim_pred"), arr("My_dim_pred"), arr("Mxy_dim_pred")
    if np.allclose(x[:, 0], x[:, 1]):
        x, y, w, mx, my, mxy = [a.T for a in (x, y, w, mx, my, mxy)]
    if n != 51:
        x1, y1 = x[0, :], y[:, 0]
        xg = np.linspace(0.0, 1.0, 51)
        Xg, Yg = np.meshgrid(xg, xg)
        pts = np.stack([Yg.ravel(), Xg.ravel()], axis=-1)
        w = RegularGridInterpolator((y1, x1), w, method="cubic")(pts).reshape(51, 51)
        mx = RegularGridInterpolator((y1, x1), mx, method="cubic")(pts).reshape(51, 51)
        my = RegularGridInterpolator((y1, x1), my, method="cubic")(pts).reshape(51, 51)
        mxy = RegularGridInterpolator((y1, x1), mxy, method="cubic")(pts).reshape(51, 51)
    return w, mx, my, mxy


def compute_all_rescore():
    table = {}
    for bc in ["SSSS", "FFFF"]:
        for load in ["sinusoidal", "uniform", "hydrostatic", "triangular", "patch"]:
            w_r, mx_r, my_r, mxy_r = get_reference(bc, load, a=1.0, b=1.0, nx=51, ny=51)
            for arch in ["Vanilla", "FDM", "Fourier", "FourierFDM"]:
                rdir = REPO / CANONICAL_RESULTS[(bc, load, arch)]
                w, mx, my, mxy = load_csv_51(rdir)
                cost = json.loads((rdir / "cost_metrics.json").read_text(encoding="utf-8-sig"))
                table[(bc, load, arch)] = {
                    "ctr_err": float(abs(w[25, 25] - w_r[25, 25]) / abs(w_r[25, 25]) * 100.0),
                    "rel_l2": float(np.linalg.norm(w - w_r) / np.linalg.norm(w_r)),
                    "w_max": float(np.max(np.abs(w - w_r))),
                    "mx_rms": float(np.sqrt(np.mean((mx - mx_r) ** 2))),
                    "my_rms": float(np.sqrt(np.mean((my - my_r) ** 2))),
                    "mxy_rms": float(np.sqrt(np.mean((mxy - mxy_r) ** 2))),
                    "time_s": float(cost["total_training_time_s"]),
                    "gpu_mb": float(cost["peak_gpu_memory_mb"]),
                    "w_err_field": np.abs(w - w_r),
                    "mx_err_field": np.abs(mx - mx_r),
                }
    return table


def make_shared_error_maps(table):
    xg = np.linspace(0, 1, 51)
    Xg, Yg = np.meshgrid(xg, xg)
    archs = ["Vanilla", "FDM", "Fourier", "FourierFDM"]
    labels = ["(a) Vanilla PINN", "(b) FDM-PINN", "(c) Fourier PINN", "(d) Fourier-FDM PINN"]

    # 1. Shared-scale Deflection Error (Fig 9)
    w_errs = [table[("FFFF", "sinusoidal", a)]["w_err_field"] for a in archs]
    vmax_w = max(e.max() for e in w_errs)
    fig, axes = plt.subplots(2, 2, figsize=(11, 9.5), constrained_layout=True)
    fig.suptitle(r"Deflection Absolute Error $|w_{\mathrm{pred}} - w_{\mathrm{ref}}|$ [m] — Sinusoidal (FFFF, Shared Scale)", fontsize=15, fontweight="bold")
    levels_w = np.linspace(0, vmax_w, 21)
    for ax, err, lbl in zip(axes.ravel(), w_errs, labels):
        cf = ax.contourf(Xg, Yg, err, levels=levels_w, cmap="hot_r", vmin=0, vmax=vmax_w)
        ax.set_title(f"{lbl}\n(max = {err.max():.2e} m)", fontweight="bold")
        ax.set_xlabel("$x/a$")
        ax.set_ylabel("$y/b$")
        ax.set_aspect("equal")
    cbar = fig.colorbar(cf, ax=axes.ravel().tolist(), shrink=0.85, pad=0.02, format="%.1e")
    cbar.set_label(r"$|w_{\mathrm{pred}} - w_{\mathrm{ref}}|$ [m]", fontweight="bold")
    fig.savefig(REV_FIG_BASE / "main_body" / "FFFF_sinusoidal_error_comparison.png", dpi=300)
    plt.close(fig)

    # 2. Shared-scale Moment Error (New Fig 9b, R1 #8)
    m_errs = [table[("FFFF", "sinusoidal", a)]["mx_err_field"] for a in archs]
    vmax_m = max(e.max() for e in m_errs)
    fig, axes = plt.subplots(2, 2, figsize=(11, 9.5), constrained_layout=True)
    fig.suptitle(r"Bending Moment Absolute Error $|M_{x,\mathrm{pred}} - M_{x,\mathrm{ref}}|$ [N$\cdot$m/m] — Sinusoidal (FFFF, Shared Scale)", fontsize=14, fontweight="bold")
    levels_m = np.linspace(0, vmax_m, 21)
    for ax, err, lbl in zip(axes.ravel(), m_errs, labels):
        cf = ax.contourf(Xg, Yg, err, levels=levels_m, cmap="hot_r", vmin=0, vmax=vmax_m)
        rms = np.sqrt(np.mean(err ** 2))
        ax.set_title(f"{lbl}\n(RMS = {rms:.4f}, max = {err.max():.4f} N·m/m)", fontweight="bold")
        ax.set_xlabel("$x/a$")
        ax.set_ylabel("$y/b$")
        ax.set_aspect("equal")
    cbar = fig.colorbar(cf, ax=axes.ravel().tolist(), shrink=0.85, pad=0.02, format="%.3f")
    cbar.set_label(r"$|M_{x,\mathrm{pred}} - M_{x,\mathrm{ref}}|$ [N$\cdot$m/m]", fontweight="bold")
    fig.savefig(REV_FIG_BASE / "main_body" / "FFFF_sinusoidal_moment_error_comparison.png", dpi=300)
    plt.close(fig)


def make_comparative_plots(table):
    archs = ["Vanilla", "FDM", "Fourier", "FourierFDM"]
    arch_names = ["Vanilla PINN", "FDM-PINN", "Fourier PINN", "Fourier-FDM PINN"]
    colors = ["#1565C0", "#2E7D32", "#E65100", "#AD1457"]
    loads = ["sinusoidal", "uniform", "hydrostatic", "triangular", "patch"]
    load_labels = ["Sinusoidal", "Uniform", "Hydrostatic", "Triangular", "Patch"]
    markers = ["o", "s", "^", "D", "P"]

    # 1. Deflection Pareto (re-scored common reference)
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    for bc, filled in [("SSSS", True), ("FFFF", False)]:
        for arch, name, col in zip(archs, arch_names, colors):
            for load, mk in zip(loads, markers):
                d = table[(bc, load, arch)]
                ax.scatter(
                    d["time_s"] / 60.0, d["rel_l2"],
                    facecolor=col if filled else "none", edgecolor=col,
                    marker=mk, s=55, linewidths=1.5, alpha=0.88
                )
    ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(True, alpha=0.3)
    ax.set_xlabel("Total Training Time (minutes)")
    ax.set_ylabel("Relative $L^2$ Deflection Error")
    ax.set_title("Deflection Accuracy vs. Cost (Common Reference — Filled = SSSS, Open = FFFF)")
    h_arch = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=8, label=n) for n, c in zip(arch_names, colors)]
    h_load = [plt.Line2D([0], [0], marker=m, color="gray", linestyle="None", markersize=7, label=l) for l, m in zip(load_labels, markers)]
    l1 = ax.legend(handles=h_arch, loc="upper left", bbox_to_anchor=(1.02, 1.0), title="Architecture", fontsize=9)
    ax.add_artist(l1)
    l2 = ax.legend(handles=h_load, loc="upper left", bbox_to_anchor=(1.02, 0.58), title="Loading", fontsize=9)
    fig.savefig(REV_FIG_BASE / "comparative" / "Pareto_accuracy_vs_cost.png", dpi=300, bbox_inches="tight", bbox_extra_artists=[l1, l2])
    plt.close(fig)

    # 2. Moment-Error vs Cost Pareto (NEW, R1 #6)
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    for bc, filled in [("SSSS", True), ("FFFF", False)]:
        for arch, name, col in zip(archs, arch_names, colors):
            for load, mk in zip(loads, markers):
                d = table[(bc, load, arch)]
                ax.scatter(
                    d["time_s"] / 60.0, d["mx_rms"],
                    facecolor=col if filled else "none", edgecolor=col,
                    marker=mk, s=55, linewidths=1.5, alpha=0.88
                )
    ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(True, alpha=0.3)
    ax.set_xlabel("Total Training Time (minutes)")
    ax.set_ylabel(r"$M_x$ RMS Error (N$\cdot$m/m)")
    ax.set_title(r"Bending Moment Accuracy vs. Cost (Common Reference — Filled = SSSS, Open = FFFF)")
    l1 = ax.legend(handles=h_arch, loc="upper left", bbox_to_anchor=(1.02, 1.0), title="Architecture", fontsize=9)
    ax.add_artist(l1)
    l2 = ax.legend(handles=h_load, loc="upper left", bbox_to_anchor=(1.02, 0.58), title="Loading", fontsize=9)
    fig.savefig(REV_FIG_BASE / "comparative" / "Pareto_moment_accuracy_vs_cost.png", dpi=300, bbox_inches="tight", bbox_extra_artists=[l1, l2])
    plt.close(fig)

    # 3. FFFF Mx RMS Comparison Bar & Heatmap (re-scored common reference, N·m/m)
    ffff_mx = np.array([[table[("FFFF", l, a)]["mx_rms"] for a in archs] for l in loads])
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(loads)); w = 0.2
    for i, (name, col) in enumerate(zip(arch_names, colors)):
        ax.bar(x + i * w - 1.5 * w, ffff_mx[:, i], w, label=name, color=col, edgecolor="white")
    ax.set_xticks(x); ax.set_xticklabels(load_labels)
    ax.set_yscale("log"); ax.grid(axis="y", alpha=0.3)
    ax.set_xlabel("Loading Case"); ax.set_ylabel(r"$M_x$ RMS Error (N$\cdot$m/m)")
    ax.set_title(r"Bending Moment $M_x$ RMS Error — Fully Clamped (Common Ritz-32 Reference)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(REV_FIG_BASE / "comparative" / "FFFF_Mx_RMS_comparison.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    im = ax.imshow(np.log10(ffff_mx), cmap="RdYlGn_r", aspect="auto")
    ax.set_xticks(range(4)); ax.set_xticklabels(["Vanilla", "FDM", "Fourier", "Fourier-FDM"])
    ax.set_yticks(range(5)); ax.set_yticklabels(load_labels)
    for i in range(5):
        for j in range(4):
            ax.text(j, i, f"{ffff_mx[i, j]:.4f}", ha="center", va="center", fontsize=9,
                    color="white" if np.log10(ffff_mx[i, j]) > -0.7 else "black")
    ax.set_title(r"$M_x$ RMS Error (N$\cdot$m/m) — FFFF (Common Ritz-32 Reference)")
    fig.colorbar(im, ax=ax, label=r"$\log_{10}(M_x\ \mathrm{RMS})$")
    fig.tight_layout()
    fig.savefig(REV_FIG_BASE / "comparative" / "FFFF_Mx_heatmap.png", dpi=300)
    plt.close(fig)


def make_ablation_plots():
    res_root = HERE / "results"

    # 1. Grid refinement (R2 Maj 2)
    Ns = [31, 51, 71, 101]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for arch, lbl, col, mk in [("fdm", "FDM-PINN", "#2E7D32", "o"), ("fourier_fdm", "Fourier-FDM PINN", "#AD1457", "s")]:
        sums = [json.loads((res_root / f"grid_refinement/FFFF_sinusoidal_{arch}_N{n}/summary.json").read_text()) for n in Ns]
        axes[0].semilogy(Ns, [s["center_pct_err"] for s in sums], marker=mk, color=col, lw=2, label=lbl)
        axes[1].plot(Ns, [s["mx_rms"] for s in sums], marker=mk, color=col, lw=2, label=lbl)
        axes[2].plot(Ns, [s["peak_gpu_mb"] for s in sums], marker=mk, color=col, lw=2, label=lbl)
    axes[0].set_title("Center Deflection Error"); axes[0].set_ylabel("Center Error (%)")
    axes[1].set_title("Bending Moment Error"); axes[1].set_ylabel(r"$M_x$ RMS Error (N$\cdot$m/m)")
    axes[2].set_title("Peak GPU Memory"); axes[2].set_ylabel("GPU Memory (MB)"); axes[2].set_ylim(0, 100)
    for ax in axes:
        ax.set_xlabel("Grid Size $N$ ($N \\times N$)"); ax.set_xticks(Ns); ax.grid(True, alpha=0.3); ax.legend()
    fig.suptitle("Grid Refinement Study — Fully Clamped Sinusoidal Plate (Ritz-32 Reference)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(REV_FIG_BASE / "revision" / "grid_refinement_study.png", dpi=300)
    plt.close(fig)

    # 2. SSSS Penalty Weight Sensitivity (R2 Maj 4)
    lams = [0.01, 0.1, 1.0, 10.0, 100.0]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    for load, lbl, col, mk in [("sinusoidal", "Sinusoidal (SSSS)", "#1565C0", "o"), ("uniform", "Uniform (SSSS)", "#E65100", "s")]:
        sums = [json.loads((res_root / f"penalty_ssss/{load}_fourier_fdm_lam{lam}/summary.json").read_text()) for lam in lams]
        axes[0].loglog(lams, [s["center_pct_err"] for s in sums], marker=mk, color=col, lw=2, label=lbl)
        axes[1].loglog(lams, [s["mx_rms"] for s in sums], marker=mk, color=col, lw=2, label=lbl)
    axes[0].set_title("Center Deflection Error vs. $\\lambda_M$"); axes[0].set_ylabel("Center Error (%)")
    axes[1].set_title("Bending Moment Error vs. $\\lambda_M$"); axes[1].set_ylabel(r"$M_x$ RMS Error (N$\cdot$m/m)")
    for ax in axes:
        ax.axvline(1.0, color="gray", ls="--", lw=1.2, label=r"Baseline $\lambda_M=1$")
        ax.set_xlabel(r"Moment Penalty Weight $\lambda_M$"); ax.grid(True, which="both", alpha=0.3); ax.legend()
    fig.suptitle(r"SSSS Zero-Moment Penalty Sensitivity ($\mathcal{L} = \mathcal{L}_{\mathrm{pde}} + \lambda_M \mathcal{L}_{\mathrm{moment}}$)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(REV_FIG_BASE / "revision" / "ssss_penalty_sensitivity.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    tbl = compute_all_rescore()
    # Save clean summary JSON of all 40 re-scored cases
    clean_tbl = {f"{bc}_{l}_{a}": {k: v for k, v in d.items() if "field" not in k} for (bc, l, a), d in tbl.items()}
    (HERE / "results" / "common_reference_rescore_40cases.json").write_text(json.dumps(clean_tbl, indent=2), encoding="utf-8")
    make_shared_error_maps(tbl)
    make_comparative_plots(tbl)
    make_ablation_plots()
    print("Generated all updated & revision figures successfully!")
