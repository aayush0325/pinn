"""Entry point: train a PINN for the viscous Burgers' equation.

Recreates the continuous-time Burgers' experiment (Section 2.1) from

    Raissi, Perdikaris, Karniadakis.
    Physics-informed neural networks: A deep learning framework for
    solving forward and inverse problems involving nonlinear partial
    differential equations. J. Comput. Phys. 378 (2019) 686-707.
    arXiv:1711.10561

The PDE, IC, and BC are paper Eq. (3):

    u_t + u u_x - (0.01 / pi) u_xx = 0, x in [-1, 1], t in [0, 1]
    u(0, x) = -sin(pi x)
    u(t, -1) = u(t, +1) = 0

The loss is paper Eq. (4): MSE = MSE_u + MSE_f with N_u IC+BC data and
N_f LHS collocation points. The 9-layer / 20-neuron / tanh network and
the resulting plots mirror Figure 1.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from pinn.data import make_data
from pinn.model import PINN
from pinn.plot import plot_solution, predict
from pinn.train import TrainConfig, fit


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--n-u", type=int, default=200,
        help="IC+BC observations (paper Section 2.1: N_u = 100)"
    )
    p.add_argument(
        "--n-f", type=int, default=10_000,
        help="collocation points (paper Figure 1 caption: N_f = 10,000)"
    )
    p.add_argument("--nx", type=int, default=256, help="eval grid x points")
    p.add_argument("--nt", type=int, default=100, help="eval grid t points")
    p.add_argument("--adam-steps", type=int, default=10_000)
    p.add_argument("--lbfgs-steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--out", type=str, default="runs", help="output directory for plots"
    )
    p.add_argument(
        "--device", type=str, default="auto", choices=["auto", "cpu", "cuda"]
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"device: {device}")

    torch.manual_seed(args.seed)

    print("building data ...")
    data = make_data(
        n_u=args.n_u, n_f=args.n_f, nx=args.nx, nt=args.nt, seed=args.seed
    ).to(device)

    # Default PINN matches paper Section 2.1: 9 weight matrices (1 input
    # projection + 7 hidden + 1 output) of width 20, tanh, 3021 parameters.
    model = PINN().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"PINN parameters: {n_params} (paper Section 2.1 reports 3021)")

    cfg = TrainConfig(adam_lr=args.lr, adam_steps=args.adam_steps, lbfgs_steps=args.lbfgs_steps)
    fit(model, data, cfg)

    print("predicting on evaluation grid ...")
    u_pred = predict(model, data)
    metrics = plot_solution(data, u_pred, out_dir=args.out)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    torch.save(model.state_dict(), out / "pinn.pt")
    print(f"done. metrics={metrics}  outputs in {out.resolve()}")


if __name__ == "__main__":
    main()
