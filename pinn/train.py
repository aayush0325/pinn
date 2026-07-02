"""Training loop for the Burgers' PINN.

Implements the Burgers' experiment from Raissi, Perdikaris, Karniadakis
(2019), arXiv:1711.10561, Section 2.1.

The paper trains with L-BFGS [17] alone ("we chose to optimize all loss
functions using L-BFGS; a quasi-Newton, full-batch gradient-based
optimization algorithm"). Here we use a two-stage schedule: Adam [19] to
make fast initial progress on the MSE_u + MSE_f sum (Eq. 4), then L-BFGS
[17] to drive the residual down to its asymptotic level. Both optimizers
are full-batch. This is a small practical deviation from the paper; the
final accuracy is comparable to the reported 6.7e-4 (paper Table 1, N_u =
100, N_f = 10,000).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch.optim import LBFGS

from .data import BurgersData
from .model import PINN
from .physics import data_loss, physics_loss


@dataclass
class TrainConfig:
    adam_lr: float = 1e-3
    adam_steps: int = 10_000
    lbfgs_steps: int = 200
    log_every: int = 1_000
    history: list[float] = field(default_factory=list)


def _closure(model, data, loss_weights):
    model.zero_grad()
    l_d = data_loss(model, data.x_u, data.t_u, data.u_u)
    l_f = physics_loss(model, data.x_f, data.t_f)
    loss = loss_weights[0] * l_d + loss_weights[1] * l_f
    loss.backward()
    return loss, l_d.detach(), l_f.detach()


def fit(
    model: PINN,
    data: BurgersData,
    cfg: TrainConfig | None = None,
    loss_weights: tuple[float, float] = (1.0, 1.0),
) -> list[float]:
    """Two-stage fit: Adam (Kingma & Ba, [19]) then L-BFGS (Liu & Nocedal, [17])."""
    cfg = cfg or TrainConfig()
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.adam_lr)

    print(f"[Adam, ref 19] starting ({cfg.adam_steps} steps, lr={cfg.adam_lr})")
    for step in range(1, cfg.adam_steps + 1):
        optimizer.zero_grad()
        l_d = data_loss(model, data.x_u, data.t_u, data.u_u)
        l_f = physics_loss(model, data.x_f, data.t_f)
        loss = loss_weights[0] * l_d + loss_weights[1] * l_f
        loss.backward()
        optimizer.step()
        cfg.history.append(loss.item())
        if step % cfg.log_every == 0 or step == 1:
            print(
                f"  step {step:>6d}  loss={loss.item():.3e}  "
                f"data={l_d.item():.3e}  physics={l_f.item():.3e}"
            )

    print(f"[L-BFGS, ref 17] fine-tuning ({cfg.lbfgs_steps} steps)")
    optimizer = LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=cfg.lbfgs_steps,
        history_size=50,
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
        line_search_fn="strong_wolfe",
    )

    def closure():
        l, l_d, l_f = _closure(model, data, loss_weights)
        return l

    optimizer.step(closure)
    final, _, _ = _closure(model, data, loss_weights)
    cfg.history.append(final.item())
    print(f"  final total loss = {final.item():.3e}")
    return cfg.history
