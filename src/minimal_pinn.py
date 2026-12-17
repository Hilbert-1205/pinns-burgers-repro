#!/usr/bin/env python3
"""Minimal, dependency-light PINN reproduction for Burgers' equation.

This script follows the experimental setup in the Raissi et al. (2019) PINNs
paper and the matching ``burgers_continuous_forward`` /
``burgers_continuous_inverse`` examples in pinns-torch, while depending only on
PyTorch, NumPy and SciPy.  It is intended to be easy to read and to keep the
reproduction reproducible even if the full Lightning/Hydra stack is not
available.

Forward problem:
    u_t + u u_x - (0.01/pi) u_xx = 0,  x in [-1, 1], t in [0, 0.99]
Inverse problem:
    u_t + l1 u u_x - exp(l2) u_xx = 0, recover l1 and l2 from data.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import scipy.io
import scipy.optimize
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "upstream" / "pinns-torch" / "data" / "burgers_shock.mat"
DEFAULT_OUTPUT = ROOT / "results" / "minimal_burgers"

LIN, LOUT = 32.0, 1.0


def display_path(path: Path | None) -> str | None:
    """Return a repository-relative path when possible."""
    if path is None:
        return None
    p = Path(path)
    if p.is_absolute():
        try:
            return p.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            return p.as_posix()
    return p.as_posix()


def pde_fn(*args, **kwargs):  # noqa: ANN002, ANN003
    """Placeholder used only to unpickle upstream Lightning checkpoints.

    Upstream training saves the example's ``pde_fn`` as part of the
    checkpoint's hyper-parameters.  Loading such a checkpoint in this module
    only needs the name to exist; the function is never called here.
    """
    raise RuntimeError("This placeholder is only for checkpoint deserialization.")


def read_data_fn(*args, **kwargs):  # noqa: ANN002, ANN003
    """Placeholder used only to unpickle upstream Lightning checkpoints."""
    raise RuntimeError("This placeholder is only for checkpoint deserialization.")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def latin_hypercube(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """Simple Latin hypercube sample in [0, 1]^d."""
    cells = (np.arange(n)[:, None] + rng.random((n, d))) / n
    for j in range(d):
        rng.shuffle(cells[:, j])
    return cells


def as_tensor(array: np.ndarray, device: torch.device, requires_grad: bool = False) -> torch.Tensor:
    return torch.as_tensor(array, dtype=torch.float32, device=device).reshape(-1, 1).requires_grad_(requires_grad)


class PINN(nn.Module):
    """2 -> 8 x 20 -> 1 tanh network with input normalization."""

    def __init__(
        self,
        layers: list[int],
        lb: np.ndarray,
        ub: np.ndarray,
        init_mode: str = "xavier_uniform",
    ) -> None:
        super().__init__()
        self.register_buffer("lb", torch.as_tensor(lb, dtype=torch.float32))
        self.register_buffer("ub", torch.as_tensor(ub, dtype=torch.float32))

        def init_linear(linear: nn.Linear) -> None:
            if init_mode == "paper":
                std = math.sqrt(2.0 / (linear.in_features + linear.out_features))
                nn.init.trunc_normal_(
                    linear.weight, mean=0.0, std=std, a=-2.0 * std, b=2.0 * std
                )
                nn.init.zeros_(linear.bias)
            elif init_mode == "xavier_uniform":
                nn.init.xavier_uniform_(linear.weight)
            else:
                raise ValueError(f"Unknown init_mode: {init_mode}")

        modules: list[nn.Module] = []
        for i in range(len(layers) - 2):
            linear = nn.Linear(layers[i], layers[i + 1])
            init_linear(linear)
            modules.extend([linear, nn.Tanh()])
        last = nn.Linear(layers[-2], layers[-1])
        init_linear(last)
        modules.append(last)
        self.net = nn.Sequential(*modules)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        z = torch.cat((x, t), dim=1)
        z = 2.0 * (z - self.lb) / (self.ub - self.lb) - 1.0
        return self.net(z)


UPSTREAM_WEIGHT_KEYS = {
    "net.model.input": "net.0",
    "net.model.hidden_2": "net.2",
    "net.model.hidden_3": "net.4",
    "net.model.hidden_4": "net.6",
    "net.model.hidden_5": "net.8",
    "net.model.hidden_6": "net.10",
    "net.model.hidden_7": "net.12",
    "net.model.hidden_8": "net.14",
    "net.model.output": "net.16",
}


def load_upstream_weights(model: nn.Module, checkpoint_path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint["state_dict"]
    mapped: dict[str, torch.Tensor] = {}
    for upstream_prefix, local_prefix in UPSTREAM_WEIGHT_KEYS.items():
        for suffix in ("weight", "bias"):
            key = f"{upstream_prefix}.{suffix}"
            if key not in state:
                raise KeyError(f"Checkpoint is missing {key}")
            mapped[f"{local_prefix}.{suffix}"] = state[key].to(device)
    model.load_state_dict(mapped, strict=False)
    print(f"Loaded upstream weights from {checkpoint_path}")
    return state


def gradient(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(
        y, x, grad_outputs=torch.ones_like(y), create_graph=True, retain_graph=True
    )[0]


def pde_residual(
    u: torch.Tensor,
    x: torch.Tensor,
    t: torch.Tensor,
    l1: torch.Tensor,
    l2: torch.Tensor,
) -> torch.Tensor:
    u_x = gradient(u, x)
    u_t = gradient(u, t)
    u_xx = gradient(u_x, x)
    return u_t + l1 * u * u_x - torch.exp(l2) * u_xx


def relative_l2(pred: np.ndarray, exact: np.ndarray) -> float:
    return float(np.linalg.norm(pred - exact) / np.linalg.norm(exact))


def predict_grid(model: nn.Module, x: np.ndarray, t: np.ndarray, device: torch.device) -> np.ndarray:
    xx, tt = np.meshgrid(x, t, indexing="ij")
    x_t = as_tensor(xx.ravel(), device)
    t_t = as_tensor(tt.ravel(), device)
    model.eval()
    with torch.no_grad():
        out = model(x_t, t_t).detach().cpu().numpy()
    return out.reshape(len(x), len(t))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("forward", "inverse"), default="forward")
    p.add_argument("--steps", type=int, default=None, help="Adam steps (defaults match upstream config).")
    p.add_argument("--lbfgs-steps", type=int, default=0, help="Optional L-BFGS steps after Adam.")
    p.add_argument(
        "--scipy-lbfgs-steps",
        type=int,
        default=0,
        help="Optional SciPy L-BFGS-B iterations after Adam/Torch-LBFGS (mimics the original appendix code).",
    )
    p.add_argument("--scipy-monitor-every", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--log-every", type=int, default=1000)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument(
        "--sampling",
        choices=("legacy", "paper"),
        default="legacy",
        help="legacy = upstream-style 50 IC + 50 boundary samples; paper = original appendix sampling.",
    )
    p.add_argument(
        "--init",
        dest="init_mode",
        choices=("xavier_uniform", "paper"),
        default="xavier_uniform",
        help="paper = truncated-normal weights with zero biases, as in the original appendix code.",
    )
    p.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help="Optional upstream Lightning last.ckpt to initialize the network from.",
    )
    return p


def main() -> int:
    args = build_parser().parse_args()
    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if args.steps is None:
        args.steps = 30000 if args.mode == "forward" else 40000

    data = scipy.io.loadmat(args.data)
    x = np.asarray(data["x"]).ravel().astype(np.float64)
    t = np.asarray(data["t"]).ravel().astype(np.float64)
    exact = np.asarray(np.real(data["usol"]), dtype=np.float32)
    lb = np.array([x.min(), t.min()], dtype=np.float32)
    ub = np.array([x.max(), t.max()], dtype=np.float32)

    model = PINN(
        [2, 20, 20, 20, 20, 20, 20, 20, 20, 1], lb, ub, init_mode=args.init_mode
    ).to(device)
    extra_variables: list[nn.Parameter] = []

    if args.mode == "forward":
        if args.sampling == "paper":
            try:
                from pyDOE import lhs as pydoe_lhs
            except ImportError as exc:  # pragma: no cover
                raise SystemExit(
                    "--sampling paper requires the classic PyDOE package "
                    "(pip install PyDOE==0.3.8)."
                ) from exc
            n_f, n_u = 10_000, 100
            xx1 = np.column_stack([x, np.full_like(x, t[0])])
            xx2 = np.column_stack([np.full_like(t, x[0]), t])
            xx3 = np.column_stack([np.full_like(t, x[-1]), t])
            x_u_all = np.vstack([xx1, xx2, xx3])
            u_all = np.concatenate([exact[:, 0], exact[0, :], exact[-1, :]])
            x_f_lhs = lb + (ub - lb) * pydoe_lhs(2, n_f)
            x_f_all = np.vstack([x_f_lhs, x_u_all])
            idx = np.random.choice(x_u_all.shape[0], n_u, replace=False)
            x_u_train = x_u_all[idx]
            u_train = u_all[idx]
            x_f = x_f_all[:, 0].astype(np.float32)
            t_f = x_f_all[:, 1].astype(np.float32)
            x_f_t = as_tensor(x_f, device, requires_grad=True)
            t_f_t = as_tensor(t_f, device, requires_grad=True)
            x_u_t = as_tensor(x_u_train[:, 0], device)
            t_u_t = as_tensor(x_u_train[:, 1], device)
            u_data = as_tensor(u_train, device)
            train_points = {
                "x_f": x_f, "t_f": t_f,
                "x_u": x_u_train[:, 0].astype(np.float32),
                "t_u": x_u_train[:, 1].astype(np.float32),
                "u_u": u_train.astype(np.float32),
            }
        else:
            n_f, n_0, n_b = 10_000, 50, 50
            u = latin_hypercube(n_f, 2, rng)
            x_f = (lb[0] + (ub[0] - lb[0]) * u[:, 0]).astype(np.float32)
            t_f = (lb[1] + (ub[1] - lb[1]) * u[:, 1]).astype(np.float32)

            ic_idx = rng.choice(len(x), n_0, replace=False)
            x_0 = x[ic_idx].astype(np.float32)
            t_0 = np.zeros_like(x_0)
            u_0 = exact[ic_idx, 0].astype(np.float32)

            boundary_x = np.concatenate([np.full(len(t), x[-1]), np.full(len(t), x[0])])
            boundary_t = np.concatenate([t, t])
            boundary_u = np.concatenate([exact[-1, :], exact[0, :]])
            b_idx = rng.choice(len(boundary_x), n_b, replace=False)
            x_b = boundary_x[b_idx].astype(np.float32)
            t_b = boundary_t[b_idx].astype(np.float32)
            u_b = boundary_u[b_idx].astype(np.float32)

            x_f_t = as_tensor(x_f, device, requires_grad=True)
            t_f_t = as_tensor(t_f, device, requires_grad=True)
            x_0_t, t_0_t, u_0_t = (as_tensor(a, device) for a in (x_0, t_0, u_0))
            x_b_t, t_b_t, u_b_t = (as_tensor(a, device) for a in (x_b, t_b, u_b))
            train_points = {
                "x_f": x_f, "t_f": t_f, "x_0": x_0, "t_0": t_0, "u_0": u_0,
                "x_b": x_b, "t_b": t_b, "u_b": u_b,
            }
        l1 = torch.tensor(1.0, device=device)
        l2 = torch.tensor(math.log(0.01 / math.pi), device=device)
    else:
        n_u = 2_000
        if args.sampling == "paper":
            Xg, Tg = np.meshgrid(x, t)
            X_star = np.column_stack([Xg.ravel(), Tg.ravel()])
            u_star = exact.T.reshape(-1)
            idx = np.random.choice(X_star.shape[0], n_u, replace=False)
            x_u = X_star[idx, 0].astype(np.float32)
            t_u = X_star[idx, 1].astype(np.float32)
            u_u = u_star[idx].astype(np.float32)
        else:
            flat_x = np.tile(x[:, None], (1, len(t))).reshape(-1)
            flat_t = np.tile(t[None, :], (len(x), 1)).reshape(-1)
            flat_u = exact.reshape(-1)
            idx = rng.choice(flat_x.size, n_u, replace=False)
            x_u = flat_x[idx].astype(np.float32)
            t_u = flat_t[idx].astype(np.float32)
            u_u = flat_u[idx].astype(np.float32)
        x_f_t = as_tensor(x_u, device, requires_grad=True)
        t_f_t = as_tensor(t_u, device, requires_grad=True)
        u_data = as_tensor(u_u, device)
        train_points = {"x_u": x_u, "t_u": t_u, "u_u": u_u}
        l1 = nn.Parameter(torch.tensor(0.0, device=device))
        l2 = nn.Parameter(torch.tensor(-6.0, device=device))
        extra_variables = [l1, l2]

    loaded_extra: dict[str, torch.Tensor] = {}
    if args.init_checkpoint is not None:
        loaded_extra = load_upstream_weights(model, args.init_checkpoint, device)
        if args.mode == "inverse":
            if "extra_variables.l1" in loaded_extra:
                with torch.no_grad():
                    l1.copy_(loaded_extra["extra_variables.l1"].reshape(()).to(device))
            if "extra_variables.l2" in loaded_extra:
                with torch.no_grad():
                    l2.copy_(loaded_extra["extra_variables.l2"].reshape(()).to(device))

    params = list(model.parameters()) + extra_variables
    optimizer = torch.optim.Adam(params, lr=args.lr)
    history: list[dict[str, float]] = []
    started = time.time()
    exact_tensor = exact
    lbfgs_info: dict[str, float] = {}

    def compute_loss() -> tuple[torch.Tensor, dict[str, float]]:
        u_pred = model(x_f_t, t_f_t)
        if args.mode == "forward":
            f = pde_residual(u_pred, x_f_t, t_f_t, l1, l2)
            loss_f = torch.mean(f**2)
            if args.sampling == "paper":
                loss_u = torch.mean((model(x_u_t, t_u_t) - u_data) ** 2)
                loss = loss_f + loss_u
                return loss, {
                    "loss": float(loss.detach()),
                    "loss_f": float(loss_f.detach()),
                    "loss_u": float(loss_u.detach()),
                }
            loss_0 = torch.mean((model(x_0_t, t_0_t) - u_0_t) ** 2)
            loss_b = torch.mean((model(x_b_t, t_b_t) - u_b_t) ** 2)
            loss = loss_f + loss_0 + loss_b
            return loss, {
                "loss": float(loss.detach()),
                "loss_f": float(loss_f.detach()),
                "loss_0": float(loss_0.detach()),
                "loss_b": float(loss_b.detach()),
            }
        f = pde_residual(u_pred, x_f_t, t_f_t, l1, l2)
        loss_f = torch.mean(f**2)
        loss_u = torch.mean((u_pred - u_data) ** 2)
        loss = loss_f + loss_u
        return loss, {
            "loss": float(loss.detach()),
            "loss_f": float(loss_f.detach()),
            "loss_u": float(loss_u.detach()),
        }

    def record(step: int, losses: dict[str, float]) -> None:
        row = {"step": step, **losses, "elapsed_s": time.time() - started}
        if step == 0 or step % args.log_every == 0 or step == args.steps:
            pred = predict_grid(model, x, t, device)
            row["rel_l2"] = relative_l2(pred, exact_tensor)
            row["lambda1"] = float(l1.detach().cpu())
            row["lambda2"] = float(torch.exp(l2).detach().cpu())
            history.append(row)
            print(
                f"step={step:6d} loss={row['loss']:.3e} "
                f"rel_l2={row['rel_l2']:.3e} elapsed={row['elapsed_s']:.1f}s",
                flush=True,
            )

    record(0, {"loss": float("nan")})
    model.train()
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss, losses = compute_loss()
        loss.backward()
        optimizer.step()
        if step % args.log_every == 0 or step == args.steps:
            model.eval()
            record(step, losses)
            model.train()

    if args.lbfgs_steps > 0:
        lbfgs = torch.optim.LBFGS(
            params,
            lr=1.0,
            max_iter=args.lbfgs_steps,
            history_size=50,
            line_search_fn="strong_wolfe",
        )
        model.train()

        def closure() -> torch.Tensor:
            lbfgs.zero_grad()
            loss, _ = compute_loss()
            loss.backward()
            return loss

        lbfgs.step(closure)
        model.eval()
        state = next(iter(lbfgs.state.values()), {})
        lbfgs_info = {
            "n_iter": float(state.get("n_iter", float("nan"))),
            "func_evals": float(state.get("func_evals", float("nan"))),
        }
        record(args.steps + args.lbfgs_steps, {"loss": float("nan")})

    scipy_info: dict[str, object] = {}
    if args.scipy_lbfgs_steps > 0:
        import scipy.optimize as sp_opt

        opt_params = list(params)

        def flatten_params() -> np.ndarray:
            return np.concatenate(
                [p.detach().cpu().numpy().ravel() for p in opt_params]
            ).astype(np.float64)

        def set_params(flat: np.ndarray) -> None:
            offset = 0
            with torch.no_grad():
                for p in opt_params:
                    n = p.numel()
                    chunk = torch.from_numpy(np.asarray(flat[offset : offset + n], dtype=np.float32))
                    p.copy_(chunk.view_as(p).to(device=device, dtype=p.dtype))
                    offset += n

        def objective(flat: np.ndarray) -> tuple[float, np.ndarray]:
            set_params(flat)
            for p in opt_params:
                p.grad = None
            loss, _ = compute_loss()
            loss.backward()
            grads = np.concatenate(
                [p.grad.detach().cpu().numpy().ravel() for p in opt_params]
            ).astype(np.float64)
            return float(loss.detach().cpu()), grads

        monitor_state = {"iteration": 0}

        def monitor(xk: np.ndarray) -> None:
            monitor_state["iteration"] += 1
            it = monitor_state["iteration"]
            if it % args.scipy_monitor_every != 0 and it != 1:
                return
            set_params(xk)
            model.eval()
            pred = predict_grid(model, x, t, device)
            row = {
                "step": args.steps + args.lbfgs_steps + it,
                "loss": float("nan"),
                "elapsed_s": time.time() - started,
                "rel_l2": relative_l2(pred, exact_tensor),
                "lambda1": float(l1.detach().cpu()),
                "lambda2": float(torch.exp(l2).detach().cpu()),
            }
            history.append(row)
            print(
                f"scipy_lbfgs_iter={it:5d} rel_l2={row['rel_l2']:.3e} "
                f"elapsed={row['elapsed_s']:.1f}s",
                flush=True,
            )
            model.train()

        x0 = flatten_params()
        print(
            f"Starting SciPy L-BFGS-B (maxiter={args.scipy_lbfgs_steps})",
            flush=True,
        )
        scipy_result = sp_opt.minimize(
            objective,
            x0,
            jac=True,
            method="L-BFGS-B",
            options={
                "maxiter": args.scipy_lbfgs_steps,
                "maxfun": args.scipy_lbfgs_steps,
                "maxcor": 50,
                "maxls": 50,
                "ftol": float(np.finfo(float).eps),
            },
            callback=monitor,
        )
        set_params(scipy_result.x)
        scipy_info = {
            "scipy_success": bool(scipy_result.success),
            "scipy_message": str(scipy_result.message),
            "scipy_n_iter": int(getattr(scipy_result, "nit", -1)),
            "scipy_n_fev": int(getattr(scipy_result, "nfev", -1)),
        }
        model.eval()
        pred = predict_grid(model, x, t, device)
        history.append(
            {
                "step": args.steps + args.lbfgs_steps + int(getattr(scipy_result, "nit", 0)),
                "loss": float("nan"),
                "elapsed_s": time.time() - started,
                "rel_l2": relative_l2(pred, exact_tensor),
                "lambda1": float(l1.detach().cpu()),
                "lambda2": float(torch.exp(l2).detach().cpu()),
            }
        )
        print(
            f"SciPy L-BFGS-B finished: n_iter={getattr(scipy_result, 'nit', -1)}, "
            f"n_fev={getattr(scipy_result, 'nfev', -1)}, {scipy_result.message}",
            flush=True,
        )

    args.output.mkdir(parents=True, exist_ok=True)
    model.eval()
    pred = predict_grid(model, x, t, device)
    metrics = {
        "mode": args.mode,
        "seed": args.seed,
        "steps": args.steps,
        "lbfgs_steps": args.lbfgs_steps,
        "sampling": args.sampling,
        "init": args.init_mode,
        "learning_rate": args.lr,
        "relative_l2_error": relative_l2(pred, exact),
        "max_abs_error": float(np.max(np.abs(pred - exact))),
        "mae": float(np.mean(np.abs(pred - exact))),
        "elapsed_seconds": time.time() - started,
        "lbfgs_n_iter": lbfgs_info.get("n_iter"),
        "lbfgs_func_evals": lbfgs_info.get("func_evals"),
        **scipy_info,
        "data_path": display_path(args.data),
        "data_sha256": sha256(args.data),
        "torch_version": torch.__version__,
        "device": str(device),
        "init_checkpoint": display_path(args.init_checkpoint),
        "x_range": [float(x.min()), float(x.max())],
        "t_range": [float(t.min()), float(t.max())],
        "lambda1": float(l1.detach().cpu()) if args.mode == "inverse" else 1.0,
        "lambda2": float(torch.exp(l2).detach().cpu()) if args.mode == "inverse" else 0.01 / math.pi,
        "true_lambda1": 1.0,
        "true_lambda2": 0.01 / math.pi,
    }
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with (args.output / "history.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=sorted({k for row in history for k in row}))
        writer.writeheader()
        writer.writerows(history)
    np.savez_compressed(
        args.output / "predictions.npz",
        x=x, t=t, exact=exact, pred=pred.astype(np.float32),
    )
    np.savez_compressed(args.output / "training_points.npz", **train_points)
    saved_args = vars(args).copy()
    for key in ("data", "output", "init_checkpoint"):
        if saved_args.get(key) is not None:
            saved_args[key] = display_path(saved_args[key])
    torch.save(
        {
            "state_dict": model.state_dict(),
            "extra_variables": ({"l1": l1.detach().cpu(), "l2": l2.detach().cpu()}),
            "args": saved_args,
        },
        args.output / "model.pt",
    )
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
