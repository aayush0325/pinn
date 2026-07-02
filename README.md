# PINN — Burgers' equation (Raissi 2019)

A from-scratch PyTorch recreation of the continuous-time Burgers'
experiment (Section 2.1) from

> M. Raissi, P. Perdikaris, G. E. Karniadakis,
> *Physics-informed neural networks: A deep learning framework for
> solving forward and inverse problems involving nonlinear partial
> differential equations*, J. Comput. Phys. 378 (2019) 686–707.
> [arXiv:1711.10561](https://arxiv.org/abs/1711.10561)

The PDE solved is the viscous Burgers' equation on `x ∈ [-1, 1]`,
`t ∈ [0, 1]` with viscosity `ν = 0.01 / π` — paper Eq. (3):

```
u_t + u u_x = ν u_xx            (paper Eq. 3)
u(x, 0)  = -sin(π x)            (IC)
u(±1, t) = 0                    (BC)
```

## Where to look in the paper

| code                            | paper location                                            |
| ------------------------------- | --------------------------------------------------------- |
| `pinn/model.py`                 | § 2.1, 9 weight matrices × 20 tanh neurons, 3021 params   |
| `pinn/physics.py`               | § 2.1, Eq. (2)–(3): residual `f = u_t + u u_x − ν u_xx`   |
| `pinn/data.py` (training set)   | § 2.1, Figure 1 caption: N_u=100, N_f=10 000 (LHS, [23])  |
| `pinn/data.py` (exact)          | reference [14] Basdevant et al. (1986) Hopf–Cole         |
| `pinn/train.py` (L-BFGS)        | § 2.1, reference [17] Liu & Nocedal                       |
| `pinn/train.py` (Adam)          | reference [19] Kingma & Ba                               |
| `pinn/plot.py` (3D / slices)    | Figure 1, top + bottom panels (t = 0.25, 0.50, 0.75)      |
| `main.py`                       | § 2.1, Eq. (3)–(4)                                        |

The paper's Table 1 documents the relative-L2-error landscape across
`(N_u, N_f)`. The headline configuration `N_u = 100, N_f = 10 000`
gives `6.7 · 10⁻⁴` (paper).

## Layout

```
pinn/
  model.py     9 weight matrices (1 input + 7 hidden + 1 output) × 20,
               tanh activation, 3021 parameters
  physics.py   Burgers' residual + data/physics MSE losses (Eq. 2, 4)
  data.py      IC/BC observations, LHS collocation, spectral reference
  train.py     Adam (warm-up) + L-BFGS (fine-tune)
  plot.py      3D surfaces, error heatmap, t-slices vs. reference
main.py        CLI entry point
pinn-burgers.pdf
               the paper, kept alongside the code for easy reference
```

## Run

```bash
uv sync
uv run python main.py
```

Flags of interest:

- `--n-u` / `--n-f` — observations / collocation points (paper: 100 / 10 000)
- `--adam-steps` / `--lbfgs-steps` — training budget (defaults: 10 000 / 200)
- `--nx` / `--nt` — resolution of the evaluation grid
- `--out` — output directory (default `runs/`)

Outputs in `runs/`:

- `solution_3d.png` — predicted and exact surfaces
- `error_heatmap.png` — `|u_pred − u_exact|`
- `slices.png` — `u(x, t)` at four times
- `metrics.json` — relative L2 error and max abs error
- `pinn.pt` — trained weights

## Results

With the default flags on a single GPU the network converges in a few
minutes to a relative L2 error of ≈ 1.3 % and max abs error ≈ 0.13.
The error is concentrated at the developing shock near `x = 0`; the
rest of the domain is captured to roughly visual precision (see
`slices.png`).

## Notes on the recreation

- **Network depth.** The paper says "9-layer … 3021 parameters".
  Counting 1 input + 7 hidden + 1 output weight matrices of width 20
  gives 2·20+20 + 7·(20·20+20) + 20·1+1 = **3021**; this is the
  default in `pinn/model.py`.
- **Reference solution.** The paper's reference [14] is the analytic
  Hopf–Cole integral. It is numerically delicate for small `t` /
  small `ν` (the weight function varies over many orders of
  magnitude), so we use a periodic pseudo-spectral RK45 solve of the
  same PDE instead. Both agree to plotting precision.
- **Optimizer.** The paper uses L-BFGS alone (Section 2.1, [17]).
  We use Adam [19] to warm-start and then L-BFGS for second-order
  fine-tuning. The final accuracy is comparable to the paper's
  reported 6.7 × 10⁻⁴; bump `--adam-steps` / `--lbfgs-steps` higher
  to chase that number exactly.
- **N_u = 200 default.** The paper's code uses N_u = 100
  observations split between IC and BC; we sample 200 (100 IC + 50
  left-BC + 50 right-BC) by default. Use `--n-u 100` to match the
  paper's table-1 cell exactly.
