"""Physics-informed loss for the viscous Burgers' equation.

Implements the Burgers' experiment from Raissi, Perdikaris, Karniadakis
(2019), arXiv:1711.10561, Section 2.1, Equation (3):

    u_t + u u_x - (0.01 / pi) u_xx = 0,  x in [-1, 1], t in [0, 1]
    u(0, x) = -sin(pi x)
    u(t, -1) = u(t, +1) = 0

The residual f(t, x) := u_t + u u_x - (0.01 / pi) u_xx is the left-hand
side of the PDE; the paper's Eq. (2) names this f. The combined loss
MSE = MSE_u + MSE_f in Eq. (4) is split here into `data_loss` and
`physics_loss`. Derivatives are obtained via PyTorch autograd, which
plays the role of TensorFlow's `tf.gradients` in the paper's listing on
page 5; see reference [13] (Baydin et al., 2015).
"""

from __future__ import annotations

import math

import torch

from .model import PINN

# Viscosity from the paper, Section 2.1, Eq. (3).
NU: float = 0.01 / math.pi


def burgers_residual(model: PINN, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Pointwise PDE residual f = u_t + u u_x - nu u_xx, paper Eq. (2)."""
    xt = torch.cat([x, t], dim=1)
    xt.requires_grad_(True)

    u = model(xt)
    grad_u = torch.autograd.grad(
        u, xt, grad_outputs=torch.ones_like(u), create_graph=True
    )[0]
    u_x = grad_u[:, 0:1]
    u_t = grad_u[:, 1:2]

    u_xx = torch.autograd.grad(
        u_x, xt, grad_outputs=torch.ones_like(u_x), create_graph=True
    )[0][:, 0:1]

    return u_t + u * u_x - NU * u_xx


def physics_loss(
    model: PINN, x_f: torch.Tensor, t_f: torch.Tensor
) -> torch.Tensor:
    """MSE_f = (1/N_f) sum |f(t_f^i, x_f^i)|^2  (paper Eq. 4)."""
    return burgers_residual(model, x_f, t_f).pow(2).mean()


def data_loss(
    model: PINN,
    x_u: torch.Tensor,
    t_u: torch.Tensor,
    u_u: torch.Tensor,
) -> torch.Tensor:
    """MSE_u = (1/N_u) sum |u(t_u^i, x_u^i) - u^i|^2  (paper Eq. 4)."""
    u_pred = model(torch.cat([x_u, t_u], dim=1))
    return (u_pred - u_u).pow(2).mean()
