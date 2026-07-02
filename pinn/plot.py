"""Visualization helpers for the Burgers' experiment.

Recreates the panels of Figure 1 in Raissi, Perdikaris, Karniadakis
(2019), arXiv:1711.10561:

  - Top panel: predicted 3D surface u(t, x) over the spatio-temporal
    domain (here rendered as predicted vs. exact side-by-side, with the
    100 IC+BC data points overlaid).
  - Bottom panel: temporal snapshots u(x, t) at four times. The paper
    uses t = 0.25, 0.50, 0.75 (three snapshots in Figure 1); we use
    four snapshots for symmetry, anchored to the same range.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .data import BurgersData
from .model import PINN


def predict(model: PINN, data: BurgersData) -> np.ndarray:
    model.eval()
    flat = np.hstack(
        [data.X_star.reshape(-1, 1), data.T_star.reshape(-1, 1)]
    )
    device = next(model.parameters()).device
    with torch.no_grad():
        U = model(torch.tensor(flat, dtype=torch.float32, device=device)).cpu().numpy()
    return U.reshape(data.X_star.shape)


def plot_solution(
    data: BurgersData,
    u_pred: np.ndarray,
    out_dir: str | Path = "runs",
) -> dict[str, float]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers 3D)

    X, T = data.X_star, data.T_star
    Exact = data.Exact

    # Relative L2 error: metric reported in the paper (Section 2.1 and
    # Table 1, N_u=100, N_f=10,000 case: 6.7e-4).
    error = np.linalg.norm(u_pred - Exact) / np.linalg.norm(Exact)
    max_err = float(np.max(np.abs(u_pred - Exact)))
    print(f"  relative L2 error = {error:.3e}  max|err| = {max_err:.3e}")

    # 1) 3D surfaces (paper Figure 1, top panel)
    fig = plt.figure(figsize=(12, 5))
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax1.plot_surface(X, T, Exact, cmap="viridis", linewidth=0, antialiased=True)
    ax1.set_title("Exact u(x, t)")
    ax1.set_xlabel("x"); ax1.set_ylabel("t")

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    ax2.plot_surface(X, T, u_pred, cmap="viridis", linewidth=0, antialiased=True)
    ax2.set_title("Predicted u(x, t)")
    ax2.set_xlabel("x"); ax2.set_ylabel("t")
    fig.tight_layout()
    fig.savefig(out / "solution_3d.png", dpi=150)
    plt.close(fig)

    # 2) Heatmap of |error|
    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.pcolormesh(
        X, T, np.abs(u_pred - Exact), shading="auto", cmap="magma"
    )
    fig.colorbar(im, ax=ax, label="|u_pred - u_exact|")
    ax.set_xlabel("x"); ax.set_ylabel("t")
    ax.set_title("Absolute error")
    fig.tight_layout()
    fig.savefig(out / "error_heatmap.png", dpi=150)
    plt.close(fig)

    # 3) Slices at fixed t (paper Figure 1, bottom panel: t=0.25, 0.50, 0.75)
    nt = T.shape[1]
    t_indices = np.linspace(0, nt - 1, 4, dtype=int)
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.5), sharey=True)
    for ax, t_idx in zip(axes, t_indices):
        ax.plot(X[:, 0], Exact[:, t_idx], "k-", label="Exact")
        ax.plot(X[:, 0], u_pred[:, t_idx], "r--", label="PINN")
        ax.set_title(f"t = {T[0, t_idx]:.2f}")
        ax.set_xlabel("x"); ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("u(x, t)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out / "slices.png", dpi=150)
    plt.close(fig)

    return {"relative_l2": float(error), "max_abs": max_err}
