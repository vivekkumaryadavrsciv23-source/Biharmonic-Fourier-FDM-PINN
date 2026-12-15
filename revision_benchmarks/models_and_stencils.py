"""
Unified PINN architectures, Fornberg 4th-order & 2nd-order FD stencils,
and consistent AD moment evaluation for Phase 3 revision experiments.
"""
import time
import random
import numpy as np
import torch
import torch.nn as nn

from reference_solvers import (
    E_DEFAULT, NU_DEFAULT, THICK_DEFAULT, Q0_DEFAULT,
    plate_rigidity, load_pattern, get_reference
)

DTYPE = torch.float64

# 4th-order Fornberg central stencils (requires ghost=3)
C1_4TH = [1.0 / 12.0, -2.0 / 3.0, 0.0, 2.0 / 3.0, -1.0 / 12.0]               # 5-pt
C2_4TH = [-1.0 / 12.0, 4.0 / 3.0, -5.0 / 2.0, 4.0 / 3.0, -1.0 / 12.0]        # 5-pt
C4_4TH = [-1.0 / 6.0, 2.0, -13.0 / 2.0, 28.0 / 3.0, -13.0 / 2.0, 2.0, -1.0 / 6.0]  # 7-pt

# 2nd-order central stencils (requires ghost>=2)
C1_2ND = [-0.5, 0.0, 0.5]                                                    # 3-pt
C2_2ND = [1.0, -2.0, 1.0]                                                    # 3-pt
C4_2ND = [1.0, -4.0, 6.0, -4.0, 1.0]                                         # 5-pt


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class HarmonicEmbedding(nn.Module):
    """Deterministic Harmonic (DH) embedding on normalized (xi, eta) in [0, 1]^2."""
    def __init__(self, harmonic_indices=(1, 2, 3, 4), include_raw=True, use_products=True):
        super().__init__()
        self.harmonic_indices = list(harmonic_indices)
        self.include_raw = include_raw
        self.use_products = use_products
        K = len(self.harmonic_indices)
        self.out_dim = (2 if include_raw else 0) + 4 * K + (K * K if use_products else 0)
        self.register_buffer("k_pi", torch.tensor(self.harmonic_indices, dtype=DTYPE) * np.pi)

    def forward(self, xi, eta):
        # xi, eta shape: (N, 1)
        kx = xi * self.k_pi.view(1, -1)
        ky = eta * self.k_pi.view(1, -1)
        sx, cx = torch.sin(kx), torch.cos(kx)
        sy, cy = torch.sin(ky), torch.cos(ky)
        feats = [xi, eta, sx, cx, sy, cy] if self.include_raw else [sx, cx, sy, cy]
        if self.use_products:
            modal = sx.unsqueeze(2) * sy.unsqueeze(1)
            feats.append(modal.reshape(xi.shape[0], -1))
        return torch.cat(feats, dim=1)


class UnifiedPlatePINN(nn.Module):
    """
    Shared 3x64 SiLU MLP backbone with hard BC envelope on [0, a] x [0, b].
    Uses normalized coordinates xi = x/a, eta = y/b internally for geometry scaling.
    """
    def __init__(self, bc="FFFF", a=1.0, b=1.0, use_fourier=False,
                 harmonic_indices=(1, 2, 3, 4), include_raw=True, use_products=True,
                 hidden=64, n_layers=3):
        super().__init__()
        self.bc = bc
        self.a = float(a)
        self.b = float(b)
        self.use_fourier = use_fourier

        if use_fourier:
            self.embed = HarmonicEmbedding(harmonic_indices, include_raw, use_products)
            in_dim = self.embed.out_dim
        else:
            self.embed = None
            in_dim = 2

        layers = []
        for _ in range(n_layers):
            layers.append(nn.Linear(in_dim, hidden, dtype=DTYPE))
            layers.append(nn.SiLU())
            in_dim = hidden
        self.hidden = nn.Sequential(*layers)
        self.out = nn.Linear(in_dim, 1, dtype=DTYPE)
        self.scale = nn.Parameter(torch.tensor(1.0, dtype=DTYPE))

    def forward(self, x, y):
        xi = x / self.a
        eta = y / self.b
        h = self.embed(xi, eta) if self.use_fourier else torch.cat([xi, eta], dim=1)
        raw = self.out(self.hidden(h))
        env = xi * (1.0 - xi) * eta * (1.0 - eta)
        if self.bc == "FFFF":
            env = env * env
        elif self.bc != "SSSS":
            raise ValueError(f"Unknown bc: {self.bc}")
        return self.scale * env * raw


def _apply_stencil_axis(arr, coeffs, axis, ghost, out_len):
    half = (len(coeffs) - 1) // 2
    assert ghost >= half
    out = None
    for idx_c, c in enumerate(coeffs):
        if c == 0.0:
            continue
        k = idx_c - half
        start = ghost + k
        sl = [slice(None)] * arr.ndim
        sl[axis] = slice(start, start + out_len)
        term = c * arr[tuple(sl)]
        out = term if out is None else (out + term)
    return out


def fdm_derivatives(w_ext, dx, dy, nx, ny, ghost=3, order=4):
    """Compute physical interior derivatives from w_ext of shape (ny+2g, nx+2g)."""
    if order == 4:
        c2, c4 = C2_4TH, C4_4TH
    elif order == 2:
        c2, c4 = C2_2ND, C4_2ND
    else:
        raise ValueError(f"Unsupported FD order: {order}")

    w_rows = w_ext[ghost:ghost + ny, :]
    w_xxxx = _apply_stencil_axis(w_rows, c4, axis=1, ghost=ghost, out_len=nx) / (dx ** 4)
    w_xx = _apply_stencil_axis(w_rows, c2, axis=1, ghost=ghost, out_len=nx) / (dx ** 2)

    w_cols = w_ext[:, ghost:ghost + nx]
    w_yyyy = _apply_stencil_axis(w_cols, c4, axis=0, ghost=ghost, out_len=ny) / (dy ** 4)
    w_yy = _apply_stencil_axis(w_cols, c2, axis=0, ghost=ghost, out_len=ny) / (dy ** 2)

    w_yy_full = _apply_stencil_axis(w_ext, c2, axis=0, ghost=ghost, out_len=ny) / (dy ** 2)
    w_xxyy = _apply_stencil_axis(w_yy_full, c2, axis=1, ghost=ghost, out_len=nx) / (dx ** 2)

    return w_xxxx, w_xxyy, w_yyyy, w_xx, w_yy


def eval_fields_ad(model, a, b, nx=51, ny=51, W_scale=1.0, M_scale=1.0, nu=NU_DEFAULT, device="cuda"):
    """Consistent AD evaluation of dimensional deflection and moments on nx x ny grid."""
    model.eval()
    xs = np.linspace(0.0, a, nx)
    ys = np.linspace(0.0, b, ny)
    Xg, Yg = np.meshgrid(xs, ys)
    x_t = torch.tensor(Xg.ravel()[:, None], dtype=DTYPE, device=device, requires_grad=True)
    y_t = torch.tensor(Yg.ravel()[:, None], dtype=DTYPE, device=device, requires_grad=True)

    w = model(x_t, y_t)
    w_x, w_y = torch.autograd.grad(w.sum(), [x_t, y_t], create_graph=True)
    w_xx = torch.autograd.grad(w_x.sum(), x_t, create_graph=False, retain_graph=True)[0]
    w_xy = torch.autograd.grad(w_x.sum(), y_t, create_graph=False, retain_graph=True)[0]
    w_yy = torch.autograd.grad(w_y.sum(), y_t, create_graph=False, retain_graph=False)[0]

    D = plate_rigidity()
    # Model predicts nondimensional w_nd where D_nd = 1 and W_scale = q0 * L^4 / D
    #Wait: let's train in nondimensional deflection w_nd = w_dim / (q0 * 1^4 / D) so nabla^4 w_nd = q(x,y)/q0!
    # Then d2 w_dim / dx2 = W_scale * d2 w_nd / dx2, and M = -D * W_scale * (w_nd_xx + nu w_nd_yy) = -q0 * (w_nd_xx + nu w_nd_yy).
    w_np = (w.detach().cpu().numpy().reshape(ny, nx)) * W_scale
    wxx_np = w_xx.detach().cpu().numpy().reshape(ny, nx)
    wyy_np = w_yy.detach().cpu().numpy().reshape(ny, nx)
    wxy_np = w_xy.detach().cpu().numpy().reshape(ny, nx)

    Mx = -M_scale * (wxx_np + nu * wyy_np)
    My = -M_scale * (wyy_np + nu * wxx_np)
    Mxy = -M_scale * (1.0 - nu) * wxy_np
    return w_np, Mx, My, Mxy


def train_and_evaluate(
    arch="fourier_fdm",
    bc="FFFF",
    load_name="sinusoidal",
    a=1.0,
    b=1.0,
    nx=51,
    ny=51,
    epochs=15000,
    seed=42,
    harmonic_indices=(1, 2, 3, 4),
    use_products=True,
    grad_clip=1.0,
    fd_order=4,
    ssss_moment_weight=1.0,
    eval_every=500,
    device=None,
):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    set_seed(seed)
    use_fourier = arch in ("fourier", "fourier_fdm")
    use_fdm = arch in ("fdm", "fourier_fdm")

    D = plate_rigidity()
    # Keep L_ref = 1.0 m so W_scale = q0 / D and M_scale = q0 regardless of aspect ratio a, b
    W_scale = Q0_DEFAULT / D
    M_scale = Q0_DEFAULT

    w_ref, mx_ref, my_ref, mxy_ref = get_reference(bc, load_name, a=a, b=b, nx=51, ny=51)

    model = UnifiedPlatePINN(
        bc=bc, a=a, b=b, use_fourier=use_fourier,
        harmonic_indices=harmonic_indices, include_raw=True, use_products=use_products
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: 0.95 ** (step / 2000.0))

    dx = a / (nx - 1)
    dy = b / (ny - 1)
    ghost = 3

    # Prebuild grids
    if use_fdm:
        x_ext_1d = np.arange(-ghost, nx + ghost) * dx
        y_ext_1d = np.arange(-ghost, ny + ghost) * dy
        X_ext, Y_ext = np.meshgrid(x_ext_1d, y_ext_1d)
        x_ext_t = torch.tensor(X_ext.ravel()[:, None], dtype=DTYPE, device=device)
        y_ext_t = torch.tensor(Y_ext.ravel()[:, None], dtype=DTYPE, device=device)
        ext_ny, ext_nx = ny + 2 * ghost, nx + 2 * ghost

        x_phys = np.linspace(0.0, a, nx)
        y_phys = np.linspace(0.0, b, ny)
        X_phys, Y_phys = np.meshgrid(x_phys, y_phys)
        Q_phys = torch.tensor(load_pattern(load_name, X_phys, Y_phys, a=a, b=b), dtype=DTYPE, device=device)
        Q_int = Q_phys[1:-1, 1:-1]
    else:
        # Interior points (nx-2)*(ny-2) and edge points for SSSS
        x_phys = np.linspace(0.0, a, nx)
        y_phys = np.linspace(0.0, b, ny)
        X_phys, Y_phys = np.meshgrid(x_phys, y_phys)
        X_int = X_phys[1:-1, 1:-1].ravel()
        Y_int = Y_phys[1:-1, 1:-1].ravel()
        x_int_t = torch.tensor(X_int[:, None], dtype=DTYPE, device=device, requires_grad=True)
        y_int_t = torch.tensor(Y_int[:, None], dtype=DTYPE, device=device, requires_grad=True)
        Q_int = torch.tensor(load_pattern(load_name, X_int, Y_int, a=a, b=b)[:, None], dtype=DTYPE, device=device)

        if bc == "SSSS":
            ex_x = np.concatenate([np.zeros(ny), np.full(ny, a)])
            ex_y = np.concatenate([y_phys, y_phys])
            ey_x = np.concatenate([x_phys, x_phys])
            ey_y = np.concatenate([np.zeros(nx), np.full(nx, b)])
            ex_x_t = torch.tensor(ex_x[:, None], dtype=DTYPE, device=device, requires_grad=True)
            ex_y_t = torch.tensor(ex_y[:, None], dtype=DTYPE, device=device, requires_grad=True)
            ey_x_t = torch.tensor(ey_x[:, None], dtype=DTYPE, device=device, requires_grad=True)
            ey_y_t = torch.tensor(ey_y[:, None], dtype=DTYPE, device=device, requires_grad=True)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    t_start = time.perf_counter()
    eval_time_offset = 0.0
    history = []

    for ep in range(1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        if use_fdm:
            w_ext = model(x_ext_t, y_ext_t).reshape(ext_ny, ext_nx)
            w_xxxx, w_xxyy, w_yyyy, w_xx, w_yy = fdm_derivatives(w_ext, dx, dy, nx, ny, ghost=ghost, order=fd_order)
            biharm = w_xxxx + 2.0 * w_xxyy + w_yyyy
            loss_pde = torch.mean((biharm[1:-1, 1:-1] - Q_int) ** 2)
            if bc == "SSSS" and ssss_moment_weight > 0.0:
                Mx_nd = -(w_xx + NU_DEFAULT * w_yy)
                My_nd = -(w_yy + NU_DEFAULT * w_xx)
                loss_mom = torch.mean(Mx_nd[:, [0, -1]] ** 2) + torch.mean(My_nd[[0, -1], :] ** 2)
                loss = loss_pde + ssss_moment_weight * loss_mom
            else:
                loss_mom = torch.tensor(0.0, dtype=DTYPE, device=device)
                loss = loss_pde
        else:
            w_i = model(x_int_t, y_int_t)
            wx, wy = torch.autograd.grad(w_i.sum(), [x_int_t, y_int_t], create_graph=True)
            wxx = torch.autograd.grad(wx.sum(), x_int_t, create_graph=True)[0]
            wyy = torch.autograd.grad(wy.sum(), y_int_t, create_graph=True)[0]
            wxxx = torch.autograd.grad(wxx.sum(), x_int_t, create_graph=True)[0]
            wxxxx = torch.autograd.grad(wxxx.sum(), x_int_t, create_graph=True)[0]
            wxxy = torch.autograd.grad(wxx.sum(), y_int_t, create_graph=True)[0]
            wxxyy = torch.autograd.grad(wxxy.sum(), y_int_t, create_graph=True)[0]
            wyyy = torch.autograd.grad(wyy.sum(), y_int_t, create_graph=True)[0]
            wyyyy = torch.autograd.grad(wyyy.sum(), y_int_t, create_graph=True)[0]
            biharm = wxxxx + 2.0 * wxxyy + wyyyy
            loss_pde = torch.mean((biharm - Q_int) ** 2)
            if bc == "SSSS" and ssss_moment_weight > 0.0:
                wex = model(ex_x_t, ex_y_t)
                wx_e = torch.autograd.grad(wex.sum(), ex_x_t, create_graph=True)[0]
                wxx_e = torch.autograd.grad(wx_e.sum(), ex_x_t, create_graph=True)[0]
                wey = model(ey_x_t, ey_y_t)
                wy_e = torch.autograd.grad(wey.sum(), ey_y_t, create_graph=True)[0]
                wyy_e = torch.autograd.grad(wy_e.sum(), ey_y_t, create_graph=True)[0]
                loss_mom = torch.mean(wxx_e ** 2) + torch.mean(wyy_e ** 2)
                loss = loss_pde + ssss_moment_weight * loss_mom
            else:
                loss_mom = torch.tensor(0.0, dtype=DTYPE, device=device)
                loss = loss_pde

        loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()

        if ep % eval_every == 0 or ep == epochs:
            if device == "cuda":
                torch.cuda.synchronize()
            te0 = time.perf_counter()
            w_p, mx_p, my_p, mxy_p = eval_fields_ad(model, a, b, nx=51, ny=51, W_scale=W_scale, M_scale=M_scale, device=device)
            model.train()
            ctr_err = abs(w_p[25, 25] - w_ref[25, 25]) / abs(w_ref[25, 25]) * 100.0
            rel_l2 = float(np.linalg.norm(w_p - w_ref) / np.linalg.norm(w_ref))
            mx_rms = float(np.sqrt(np.mean((mx_p - mx_ref) ** 2)))
            my_rms = float(np.sqrt(np.mean((my_p - my_ref) ** 2)))
            mxy_rms = float(np.sqrt(np.mean((mxy_p - mxy_ref) ** 2)))
            elapsed_train = te0 - t_start - eval_time_offset
            eval_time_offset += (time.perf_counter() - te0)
            history.append({
                "epoch": ep,
                "train_time_s": elapsed_train,
                "loss": float(loss.item()),
                "center_pct_err": float(ctr_err),
                "w_rel_l2": rel_l2,
                "mx_rms": mx_rms,
                "my_rms": my_rms,
                "mxy_rms": mxy_rms,
            })

    if device == "cuda":
        torch.cuda.synchronize()
    total_train_s = (time.perf_counter() - t_start) - eval_time_offset
    peak_mem_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2) if device == "cuda" else 0.0

    # Final AD evaluation + interior vs boundary breakdown
    w_p, mx_p, my_p, mxy_p = eval_fields_ad(model, a, b, nx=51, ny=51, W_scale=W_scale, M_scale=M_scale, device=device)
    xg = np.linspace(0.0, a, 51) / a
    yg = np.linspace(0.0, b, 51) / b
    Xg, Yg = np.meshgrid(xg, yg)
    int_mask = (Xg >= 0.1 - 1e-12) & (Xg <= 0.9 + 1e-12) & (Yg >= 0.1 - 1e-12) & (Yg <= 0.9 + 1e-12)
    bnd_mask = ~int_mask

    summary = {
        "arch": arch, "bc": bc, "load": load_name, "a": a, "b": b,
        "nx": nx, "ny": ny, "epochs": epochs, "seed": seed,
        "harmonic_indices": list(harmonic_indices), "use_products": use_products,
        "embed_dim": model.embed.out_dim if use_fourier else 2,
        "n_params": n_params, "grad_clip": grad_clip,
        "fd_order": fd_order if use_fdm else None,
        "ssss_moment_weight": ssss_moment_weight if bc == "SSSS" else None,
        "total_train_time_s": total_train_s,
        "ms_per_epoch": total_train_s / epochs * 1000.0,
        "peak_gpu_mb": peak_mem_mb,
        "center_pct_err": float(abs(w_p[25, 25] - w_ref[25, 25]) / abs(w_ref[25, 25]) * 100.0),
        "w_rel_l2": float(np.linalg.norm(w_p - w_ref) / np.linalg.norm(w_ref)),
        "mx_rms": float(np.sqrt(np.mean((mx_p - mx_ref) ** 2))),
        "mx_rms_interior": float(np.sqrt(np.mean((mx_p[int_mask] - mx_ref[int_mask]) ** 2))),
        "mx_rms_boundary": float(np.sqrt(np.mean((mx_p[bnd_mask] - mx_ref[bnd_mask]) ** 2))),
        "my_rms": float(np.sqrt(np.mean((my_p - my_ref) ** 2))),
        "mxy_rms": float(np.sqrt(np.mean((mxy_p - mxy_ref) ** 2))),
        "history": history,
    }
    return summary, model
