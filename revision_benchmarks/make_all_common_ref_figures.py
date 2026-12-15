"""
Regenerate ALL main_body, appendix, and comparative figures in revised_manuscript/figures/
against the verified common references (Navier-300 for SSSS, Beam-Ritz-32 for FFFF),
using shared color scales on every 4-panel error comparison and N·m/m units everywhere.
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
from make_revision_figures import CANONICAL_RESULTS, REV_FIG_BASE, REPO, load_csv_51

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 14,
    "axes.labelsize": 15,
    "axes.titlesize": 15,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 12,
    "figure.dpi": 220,
    "savefig.dpi": 220,
    "savefig.bbox": "tight",
})

ARCH_KEYS = ["Vanilla", "FDM", "Fourier", "FourierFDM"]
ARCH_LABELS = ["Vanilla PINN", "FDM-PINN", "Fourier PINN", "Fourier-FDM PINN"]
ARCH_COLORS = ["#1565C0", "#2E7D32", "#E65100", "#AD1457"]
LOADS = ["sinusoidal", "uniform", "hydrostatic", "triangular", "patch"]
LOAD_TITLES = {
    "sinusoidal": "Sinusoidal Loading",
    "uniform": "Uniform Loading",
    "hydrostatic": "Hydrostatic Loading",
    "triangular": "Triangular Prism Loading",
    "patch": "Partial Patch Loading",
}


def make_contour(ax, X, Y, Z, title, cmap="RdYlBu_r", fmt="%.2e", vmin=None, vmax=None):
    if vmin is not None and vmax is not None:
        levels = np.linspace(vmin, vmax, 21)
        cf = ax.contourf(X, Y, Z, levels=levels, cmap=cmap, vmin=vmin, vmax=vmax)
    else:
        cf = ax.contourf(X, Y, Z, levels=20, cmap=cmap)
    cb = plt.colorbar(cf, ax=ax, format=fmt, shrink=0.84, pad=0.04)
    cb.ax.tick_params(labelsize=11)
    ax.set_xlabel(r"$x/a$")
    ax.set_ylabel(r"$y/b$")
    ax.set_title(title, fontweight="bold", pad=8)
    ax.set_aspect("equal")
    return cf


def generate_summary_common(bc, load, arch_key, w_ref, out_dir):
    rdir = REPO / CANONICAL_RESULTS[(bc, load, arch_key)]
    w_pred, mx_pred, my_pred, mxy_pred = load_csv_51(rdir)
    xg = np.linspace(0.0, 1.0, 51)
    X, Y = np.meshgrid(xg, xg)
    w_err = np.abs(w_pred - w_ref)

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    label = dict(zip(ARCH_KEYS, ARCH_LABELS))[arch_key]
    fig.suptitle(f"{label} — {LOAD_TITLES[load]} ({bc}, Common Verified Reference)", fontsize=18, fontweight="bold", y=0.99)

    w_max = np.max(np.abs(w_ref * 1e3))
    w_fmt = "%.4f" if w_max < 0.1 else "%.3f"
    make_contour(axes[0, 0], X, Y, w_ref * 1e3, r"(a) Common Ref. $w_{\mathrm{ref}}$ [mm]", "RdYlBu_r", w_fmt)
    make_contour(axes[0, 1], X, Y, w_pred * 1e3, r"(b) Predicted $w_{\mathrm{pred}}$ [mm]", "RdYlBu_r", w_fmt)
    make_contour(axes[0, 2], X, Y, w_err, r"(c) Abs. Error $|w_{\mathrm{pred}} - w_{\mathrm{ref}}|$ [m]", "hot_r", "%.1e")
    make_contour(axes[1, 0], X, Y, mx_pred, r"(d) Bending Moment $M_x$ [N$\cdot$m/m]", "coolwarm", "%.1f")
    make_contour(axes[1, 1], X, Y, my_pred, r"(e) Bending Moment $M_y$ [N$\cdot$m/m]", "coolwarm", "%.1f")
    make_contour(axes[1, 2], X, Y, mxy_pred, r"(f) Twisting Moment $M_{xy}$ [N$\cdot$m/m]", "coolwarm", "%.1f")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / f"{bc}_{arch_key}_{load}_summary.png")
    plt.close(fig)


def generate_shared_error_4panel(bc, load, w_ref, out_dir):
    xg = np.linspace(0.0, 1.0, 51)
    X, Y = np.meshgrid(xg, xg)
    errs = []
    for ak in ARCH_KEYS:
        w_pred, _, _, _ = load_csv_51(REPO / CANONICAL_RESULTS[(bc, load, ak)])
        errs.append(np.abs(w_pred - w_ref))
    vmax = max(e.max() for e in errs)
    levels = np.linspace(0.0, vmax, 21)

    fig, axes = plt.subplots(2, 2, figsize=(11, 9.5), constrained_layout=True)
    fig.suptitle(
        rf"Deflection Absolute Error $|w_{{\mathrm{{pred}}}} - w_{{\mathrm{{ref}}}}|$ [m] — {LOAD_TITLES[load]} ({bc}, Shared Scale)",
        fontsize=15, fontweight="bold",
    )
    titles = [f"({c}) {lbl}" for c, lbl in zip("abcd", ARCH_LABELS)]
    for ax, err, ttl in zip(axes.ravel(), errs, titles):
        cf = ax.contourf(X, Y, err, levels=levels, cmap="hot_r", vmin=0.0, vmax=vmax)
        ax.set_title(f"{ttl}\n(max = {err.max():.2e} m)", fontweight="bold")
        ax.set_xlabel("$x/a$")
        ax.set_ylabel("$y/b$")
        ax.set_aspect("equal")
    cbar = fig.colorbar(cf, ax=axes.ravel().tolist(), shrink=0.85, pad=0.02, format="%.1e")
    cbar.set_label(r"$|w_{\mathrm{pred}} - w_{\mathrm{ref}}|$ [m]", fontweight="bold")
    fig.savefig(out_dir / f"{bc}_{load}_error_comparison.png", dpi=250)
    plt.close(fig)


def generate_comparative_side_by_side(tbl):
    out = REV_FIG_BASE / "comparative"
    load_labels = ["Sinusoidal", "Uniform", "Hydrostatic", "Triangular", "Patch"]
    x = np.arange(5)
    w = 0.2

    # 1. center_error_comparison.png (1x2 SSSS | FFFF)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, bc in zip(axes, ["SSSS", "FFFF"]):
        vals = np.array([[tbl[f"{bc}_{l}_{a}"]["ctr_err"] for a in ARCH_KEYS] for l in LOADS])
        for i, (lbl, col) in enumerate(zip(ARCH_LABELS, ARCH_COLORS)):
            ax.bar(x + i * w - 1.5 * w, vals[:, i], w, label=lbl, color=col, edgecolor="white")
        ax.set_yscale("log")
        ax.set_xticks(x); ax.set_xticklabels(load_labels, rotation=15)
        ax.set_ylabel("Center Deflection Error (%)")
        ax.set_title(f"Center Error — {bc} (Common Reference)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "center_error_comparison.png", dpi=300)
    plt.close(fig)

    # 2. L2_error_heatmaps.png (1x2 SSSS | FFFF)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, bc in zip(axes, ["SSSS", "FFFF"]):
        vals = np.array([[tbl[f"{bc}_{l}_{a}"]["rel_l2"] for a in ARCH_KEYS] for l in LOADS])
        im = ax.imshow(np.log10(vals), cmap="RdYlGn_r", aspect="auto", vmin=-5.2, vmax=-1.3)
        ax.set_xticks(range(4)); ax.set_xticklabels(["Vanilla", "FDM", "Fourier", "Fourier-FDM"], rotation=15)
        ax.set_yticks(range(5)); ax.set_yticklabels(load_labels)
        for i in range(5):
            for j in range(4):
                ax.text(j, i, f"{vals[i, j]:.2e}", ha="center", va="center", fontsize=8,
                        color="white" if np.log10(vals[i, j]) > -2.3 else "black")
        ax.set_title(f"Relative $L^2$ Error — {bc} (Common Reference)")
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.9, label=r"$\log_{10}(\epsilon_{L^2})$")
    fig.savefig(out / "L2_error_heatmaps.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3. speedup_memory_reduction.png (FDM vs Vanilla AND Fourier-FDM vs Fourier-AD)
    ssss_t = np.array([[tbl[f"SSSS_{l}_{a}"]["time_s"] for a in ARCH_KEYS] for l in LOADS])
    ffff_t = np.array([[tbl[f"FFFF_{l}_{a}"]["time_s"] for a in ARCH_KEYS] for l in LOADS])
    ssss_m = np.array([[tbl[f"SSSS_{l}_{a}"]["gpu_mb"] for a in ARCH_KEYS] for l in LOADS])
    ffff_m = np.array([[tbl[f"FFFF_{l}_{a}"]["gpu_mb"] for a in ARCH_KEYS] for l in LOADS])

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    # Left: Wall-clock speedup (FDM vs Vanilla & Fourier-FDM vs Fourier-AD)
    ax = axes[0]
    ax.bar(x - 0.30, ssss_t[:, 0] / ssss_t[:, 1], 0.2, label="FDM vs Vanilla (SSSS)", color="#42A5F5")
    ax.bar(x - 0.10, ffff_t[:, 0] / ffff_t[:, 1], 0.2, label="FDM vs Vanilla (FFFF)", color="#1565C0")
    ax.bar(x + 0.10, ssss_t[:, 2] / ssss_t[:, 3], 0.2, label="Fourier-FDM vs Fourier-AD (SSSS)", color="#F06292")
    ax.bar(x + 0.30, ffff_t[:, 2] / ffff_t[:, 3], 0.2, label="Fourier-FDM vs Fourier-AD (FFFF)", color="#AD1457")
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(load_labels, rotation=15)
    ax.set_ylabel("Wall-Clock Speedup Factor (×)"); ax.set_title("Training Speedup (FD vs. Autograd)")
    ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=8)

    ax = axes[1]
    ax.bar(x - 0.30, ssss_m[:, 0] / ssss_m[:, 1], 0.2, label="FDM vs Vanilla (SSSS)", color="#42A5F5")
    ax.bar(x - 0.10, ffff_m[:, 0] / ffff_m[:, 1], 0.2, label="FDM vs Vanilla (FFFF)", color="#1565C0")
    ax.bar(x + 0.10, ssss_m[:, 2] / ssss_m[:, 3], 0.2, label="Fourier-FDM vs Fourier-AD (SSSS)", color="#F06292")
    ax.bar(x + 0.30, ffff_m[:, 2] / ffff_m[:, 3], 0.2, label="Fourier-FDM vs Fourier-AD (FFFF)", color="#AD1457")
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(load_labels, rotation=15)
    ax.set_ylabel("Peak GPU Memory Reduction (×)"); ax.set_title("GPU Memory Reduction (FD vs. Autograd)")
    ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "speedup_memory_reduction.png", dpi=300)
    plt.close(fig)


def generate_convergence_common(bc, load, out_dir):
    """Regenerate 4-panel training loss convergence figure using canonical result dirs."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        f"Training Loss Convergence — {LOAD_TITLES[load]} ({bc})",
        fontsize=18, fontweight="bold", y=0.98,
    )
    panel_labels = [f"({c}) {lbl}" for c, lbl in zip("abcd", ARCH_LABELS)]
    for ax, ak, col, plbl in zip(axes.ravel(), ARCH_KEYS, ARCH_COLORS, panel_labels):
        rdir = REPO / CANONICAL_RESULTS[(bc, load, ak)]
        csv_path = rdir / "training_convergence.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing convergence CSV: {csv_path}")
        epochs, tot, pde = [], [], []
        with open(csv_path, encoding="utf-8", errors="ignore", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                epochs.append(float(row["epoch"]))
                tot.append(float(row["total_loss"]))
                pde.append(float(row["pde_loss"]))
        epochs = np.asarray(epochs)
        tot = np.clip(np.asarray(tot), 1e-16, None)
        pde = np.clip(np.asarray(pde), 1e-16, None)
        ax.semilogy(epochs, tot, color=col, linewidth=1.8, label="Total Loss", alpha=0.95)
        if not np.allclose(tot, pde, rtol=1e-4, atol=1e-12):
            ax.semilogy(epochs, pde, color=col, linewidth=1.4, linestyle="--", label="PDE Loss", alpha=0.75)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss (log scale)")
        ax.set_title(plbl, fontweight="bold", pad=8)
        ax.legend(loc="upper right", framealpha=0.9)
        ax.grid(True, alpha=0.35, linewidth=0.8)
        ax.set_xlim([0, epochs[-1]])

    fig.tight_layout(rect=[0, 0, 1, 0.95], h_pad=1.8, w_pad=1.8)
    fig.savefig(out_dir / f"{bc}_{load}_convergence.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    tbl = json.loads((HERE / "results" / "common_reference_rescore_40cases.json").read_text())
    for bc in ["SSSS", "FFFF"]:
        for load in LOADS:
            w_ref, _, _, _ = get_reference(bc, load, a=1.0, b=1.0, nx=51, ny=51)
            out_dir = REV_FIG_BASE / ("main_body" if load == "sinusoidal" else "appendix")
            for ak in ARCH_KEYS:
                generate_summary_common(bc, load, ak, w_ref, out_dir)
            generate_shared_error_4panel(bc, load, w_ref, out_dir)
            generate_convergence_common(bc, load, out_dir)
            print(f"Finished {bc} {load}", flush=True)
    generate_comparative_side_by_side(tbl)
    print("All main_body, appendix, convergence, and comparative figures regenerated cleanly!")
