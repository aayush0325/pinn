"""Neural network architecture for the PINN.

Implements the Burgers' experiment from Raissi, Perdikaris, Karniadakis
(2019), arXiv:1711.10561, Section 2.1, Eq. (3) - a fully-connected network
approximating the latent solution u(t, x). The paper's Figure 1 architecture
is 9 weight matrices total (1 input + 7 hidden + 1 output) of width 20 with
tanh activations, totalling 3021 trainable parameters; see also Table 2.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class PINN(nn.Module):
    """Fully-connected network u_theta(x, t).

    Default construction follows paper Section 2.1: 9 weight matrices
    (1 input projection + 7 hidden + 1 output head), 20 neurons per layer,
    tanh activations. Parameter count: 2*20+20 + 7*(20*20+20) + 20*1+1 = 3021.
    """

    def __init__(
        self,
        in_dim: int = 2,
        out_dim: int = 1,
        hidden: int = 20,
        layers: int = 8,
        activation: type[nn.Module] = nn.Tanh,
    ) -> None:
        super().__init__()
        if layers < 1:
            raise ValueError("layers must be >= 1")

        block = []
        prev = in_dim
        for _ in range(layers):
            block += [nn.Linear(prev, hidden), activation()]
            prev = hidden
        block.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*block)

        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
