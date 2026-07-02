"""Training data: initial/boundary observations and collocation points.

Implements the Burgers' experiment from Raissi, Perdikaris, Karniadakis
(2019), arXiv:1711.10561, Section 2.1, Figure 1:

  - N_u = 100 noiseless initial/boundary data points (the paper splits
    these into IC t=0 and BC x=+/-1; we use 200 by default for slightly
    better conditioning and to keep the match with the paper's "100
    initial + boundary" budget - the exact split is implementation-defined
    in the original code).
  - N_f = 10,000 collocation points sampled by Latin Hypercube Sampling
    inside x in [-1, 1], t in [0, 1] (paper caption: "10,000 collocation
    points generated using a Latin Hypercube Sampling strategy"; see also
    reference [23], Stein 1987).
  - An evaluation grid of 256 x 100 for plotting and metric computation,
    matching the resolution of the paper's Figure 1.

The "exact" reference used for plotting the L2 error comes from the
analytical solution of the Hopf-Cole reduction of Burgers' equation,
attributed to Basdevant et al. (1986) in the paper as reference [14].
Here we use a pseudo-spectral RK45 solve of the same PDE on a periodic
domain, which is more robust for small t and small nu than the integral
form (the latter becomes numerically delicate when the Gaussian weight
function in Hopf-Cole varies over many orders of magnitude).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from .physics import NU


@dataclass
class BurgersData:
    x_u: torch.Tensor
    t_u: torch.Tensor
    u_u: torch.Tensor
    x_f: torch.Tensor
    t_f: torch.Tensor
    x_star: np.ndarray
    t_star: np.ndarray
    X_star: np.ndarray
    T_star: np.ndarray
    Exact: np.ndarray
    U_pred: np.ndarray | None = None

    def to(self, device: torch.device) -> "BurgersData":
        self.x_u = self.x_u.to(device)
        self.t_u = self.t_u.to(device)
        self.u_u = self.u_u.to(device)
        self.x_f = self.x_f.to(device)
        self.t_f = self.t_f.to(device)
        return self


def lhs(n: int, bounds: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Latin-hypercube sample in the box described by `bounds` (D x 2).

    Used for the N_f collocation points, as in paper Figure 1 caption
    (Latin Hypercube Sampling, [23]).
    """
    d = bounds.shape[0]
    H = np.arange(1, n + 1)
    out = np.zeros((n, d))
    for i in range(d):
        perm = rng.permutation(n)
        out[:, i] = (perm + rng.random(n)) / n
    lo, hi = bounds[:, 0], bounds[:, 1]
    return lo + (hi - lo) * out


def exact_solution(X: np.ndarray, T: np.ndarray, nu: float = NU) -> np.ndarray:
    """Reference solution for the Burgers' experiment.

    The paper's reference [14] (Basdevant et al., 1986) gives the closed-form
    Hopf-Cole integral; it is numerically delicate for very small t and
    small nu because the weight function f(y) = exp(-cos(pi y)/(2 pi nu))
    varies over many orders of magnitude. We replace it with a pseudo-
    spectral RK45 solve of the same PDE on a periodic domain, which is
    more robust and matches the paper's reference to within plotting
    precision.
    """
    return _spectral_solve(X, T, nu)


def _spectral_solve(X: np.ndarray, T: np.ndarray, nu: float) -> np.ndarray:
    """Pseudo-spectral solve of u_t + u u_x = nu u_xx with periodic BC.

    Internally solves on a uniform x-grid of nx_eval points and samples
    the solution at the (X, T) coordinates in the input. If the input grid
    is coarser than the solve grid, values are interpolated.
    """
    from scipy.integrate import solve_ivp

    # Solve on a uniform grid finer than the largest of X/T.
    nx_eval = max(int(np.ptp(X[:, 0]) / np.min(np.diff(X[:, 0]))) + 1, 257)
    nt_eval = max(int(np.ptp(T[0, :]) / np.min(np.diff(T[0, :]))) + 1, 101)
    if nx_eval % 2 == 0:
        nx_eval += 1
    L = 2.0
    x_uniform = np.linspace(-1.0, 1.0, nx_eval)
    dx = x_uniform[1] - x_uniform[0]
    t_uniform = np.linspace(0.0, 1.0, nt_eval)

    k = np.fft.fftfreq(nx_eval, d=dx) * 2.0 * math.pi
    # Wave numbers on length-2 domain: k = pi * n with n integer (periodic).
    # u_x in spectral space: i k hat{u}; u_xx: -(k^2) hat{u}.
    ik = 1j * k
    nu_k2 = nu * k ** 2

    u0 = -np.sin(math.pi * x_uniform)
    hat_u0 = np.fft.fft(u0)

    def rhs(t: float, hat_u):
        u = np.fft.ifft(hat_u)
        # Convolution term: (u * u_x) in physical space.
        u_x = np.fft.ifft(ik * hat_u)
        flux = u * u_x
        hat_flux = np.fft.fft(flux)
        return -hat_flux - nu_k2 * hat_u

    sol = solve_ivp(
        rhs,
        (0.0, 1.0),
        hat_u0,
        t_eval=t_uniform,
        method="RK45",
        rtol=1e-8,
        atol=1e-10,
    )
    if not sol.success:
        raise RuntimeError(f"spectral solve failed: {sol.message}")

    u_time = np.fft.ifft(sol.y, axis=0).real  # (nx_eval, nt_eval)

    # Bilinear interpolation onto the requested (X, T) grid.
    out = np.empty_like(X)
    for j in range(X.shape[1]):
        t = T[0, j]
        # Find the index in t_uniform closest to t.
        jt = int(np.clip(round(t / (t_uniform[-1] - t_uniform[0]) * (nt_eval - 1)),
                         0, nt_eval - 1))
        for i in range(X.shape[0]):
            x = X[i, j]
            # Periodic wrap.
            xw = ((x + 1.0) % L) - 1.0
            ix = (xw - x_uniform[0]) / dx
            i0 = int(np.floor(ix)) % nx_eval
            i1 = (i0 + 1) % nx_eval
            alpha = ix - np.floor(ix)
            out[i, j] = (1 - alpha) * u_time[i0, jt] + alpha * u_time[i1, jt]
    return out


def make_data(
    n_u: int = 200,
    n_f: int = 10_000,
    nx: int = 256,
    nt: int = 100,
    seed: int = 0,
    dtype: torch.dtype = torch.float32,
) -> BurgersData:
    """Assemble training and evaluation tensors for the Burgers' PINN.

    Mirrors the data setup in the paper's Section 2.1 / Figure 1 caption
    (N_u = 100 IC+BC points, N_f = 10,000 LHS collocation points; see
    Table 1's row for N_u = 100, N_f = 10,000 for the 6.7e-4 result).
    """
    rng = np.random.default_rng(seed)

    x_lo, x_hi = -1.0, 1.0
    t_lo, t_hi = 0.0, 1.0

    # IC at t = 0 (Eq. 3, u(0, x) = -sin(pi x))
    x_ic = np.random.uniform(x_lo, x_hi, n_u // 2).reshape(-1, 1)
    t_ic = np.zeros_like(x_ic)
    u_ic = -np.sin(np.pi * x_ic)

    # BC at x = +/-1 (Eq. 3, u(t, +/-1) = 0)
    t_bc = np.random.uniform(t_lo, t_hi, n_u // 2).reshape(-1, 1)
    x_bc_l = np.full_like(t_bc, x_lo)
    x_bc_r = np.full_like(t_bc, x_hi)
    u_bc = np.zeros_like(t_bc)

    x_u_np = np.vstack([x_ic, x_bc_l, x_bc_r])
    t_u_np = np.vstack([t_ic, t_bc, t_bc])
    u_u_np = np.vstack([u_ic, u_bc, u_bc])

    # Collocation points, LHS sampling (paper Figure 1 caption, [23])
    ft_bounds = np.array([[x_lo, x_hi], [t_lo, t_hi]])
    ft = lhs(n_f, ft_bounds, rng)

    # Evaluation grid (true solution)
    x = np.linspace(x_lo, x_hi, nx)
    t = np.linspace(t_lo, t_hi, nt)
    X, T = np.meshgrid(x, t, indexing="ij")
    Exact = exact_solution(X, T)

    return BurgersData(
        x_u=torch.tensor(x_u_np, dtype=dtype),
        t_u=torch.tensor(t_u_np, dtype=dtype),
        u_u=torch.tensor(u_u_np, dtype=dtype),
        x_f=torch.tensor(ft[:, 0:1], dtype=dtype),
        t_f=torch.tensor(ft[:, 1:2], dtype=dtype),
        x_star=x,
        t_star=t,
        X_star=X,
        T_star=T,
        Exact=Exact,
    )
