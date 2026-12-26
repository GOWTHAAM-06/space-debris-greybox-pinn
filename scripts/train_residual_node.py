"""
Phase 2 training. Run: python scripts/train_residual_node.py

KNOWN LIMITATION, found by actually running this (not assumed): on a
single 72h / single-object trajectory, validation loss is noisy and does
NOT reliably beat the physics-only baseline -- the zero-init sanity check
passing is the real win here, not any specific loss number. Before
trusting an improvement number for your report:
  1. Train/test on genuinely DIFFERENT debris objects, not just a time
     split of the same one.
  2. If you lengthen WINDOW_STEPS, do it gradually (curriculum learning)
     and add gradient clipping -- jumping straight to multi-hour windows
     caused training to diverge by 4-5 orders of magnitude in testing.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
from torchdiffeq import odeint
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data.celestrak_sgp4 import load_satellite_from_tle, propagate_sgp4, chronological_split
from src.data.windowing import make_windows, gather_window_batch
from src.models.residual_node import ResidualAccelMLP, HybridDynamics, DU, VU

torch.manual_seed(0)
np.random.seed(0)

LINE1 = "1 25544U 98067A   20194.88612269 -.00002218  00000-0 -31515-4 0  9992"
LINE2 = "2 25544  51.6461 221.2784 0001413  89.1723 280.4612 15.49507896236008"

DURATION_HOURS = 72.0
STEP_SECONDS = 60.0
WINDOW_STEPS = 30
STRIDE = 15
BATCH_SIZE = 16
N_EPOCHS = 60
LR = 1e-3
SOLVER_SUBSTEP = 10.0


def windows_to_tensors(states, starts, window_steps, batch_idx):
    batch_starts = starts[batch_idx]
    window_states = gather_window_batch(states, batch_starts, window_steps)
    x0 = torch.tensor(window_states[:, 0, :], dtype=torch.float64)
    target = torch.tensor(window_states, dtype=torch.float64)
    return x0, target


def normalized_mse(pred, target):
    pred_n = torch.cat([pred[..., :3] / DU, pred[..., 3:] / VU], dim=-1)
    targ_n = torch.cat([target[..., :3] / DU, target[..., 3:] / VU], dim=-1)
    return torch.mean((pred_n - targ_n) ** 2)


def evaluate(dynamics, states, starts, t_rel, window_steps, max_windows=200):
    idx = np.arange(min(len(starts), max_windows))
    with torch.no_grad():
        x0, target = windows_to_tensors(states, starts, window_steps, idx)
        pred = odeint(dynamics, x0, t_rel, method="rk4", options={"step_size": SOLVER_SUBSTEP})
        return normalized_mse(pred, target.permute(1, 0, 2)).item()


def main():
    sat = load_satellite_from_tle(LINE1, LINE2)
    out = propagate_sgp4(sat, sat.jdsatepoch, sat.jdsatepochF, DURATION_HOURS, STEP_SECONDS)
    t_sec, r, v = out["t_sec"], out["r"], out["v"]

    train_idx, val_idx, test_idx = chronological_split(t_sec, train_frac=0.6, val_frac=0.2)
    train_starts, states = make_windows(r, v, train_idx, WINDOW_STEPS, stride=STRIDE)
    val_starts, _ = make_windows(r, v, val_idx, WINDOW_STEPS, stride=STRIDE)
    print(f"Train windows: {len(train_starts)} | Val windows: {len(val_starts)}")

    t_rel = torch.tensor(np.arange(WINDOW_STEPS + 1) * STEP_SECONDS, dtype=torch.float64)
    residual_mlp = ResidualAccelMLP(hidden=64).double()
    dynamics = HybridDynamics(residual_mlp, use_residual=True)

    dynamics.use_residual = False
    physics_only_val_loss = evaluate(dynamics, states, val_starts, t_rel, WINDOW_STEPS)
    dynamics.use_residual = True
    hybrid_at_init_val_loss = evaluate(dynamics, states, val_starts, t_rel, WINDOW_STEPS)
    print(f"[sanity check] physics-only val loss:   {physics_only_val_loss:.3e}")
    print(f"[sanity check] hybrid-at-init val loss:  {hybrid_at_init_val_loss:.3e}")
    print("  (should match almost exactly -- confirms zero-init wiring is correct)")

    optimizer = torch.optim.Adam(residual_mlp.parameters(), lr=LR)
    train_losses, val_losses = [], []

    for epoch in range(N_EPOCHS):
        perm = np.random.permutation(len(train_starts))
        epoch_losses = []
        for b in range(0, len(perm), BATCH_SIZE):
            batch_idx = perm[b:b + BATCH_SIZE]
            if len(batch_idx) < 2:
                continue
            x0, target = windows_to_tensors(states, train_starts, WINDOW_STEPS, batch_idx)
            pred = odeint(dynamics, x0, t_rel, method="rk4", options={"step_size": SOLVER_SUBSTEP})
            loss = normalized_mse(pred, target.permute(1, 0, 2))
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            epoch_losses.append(loss.item())
        train_losses.append(np.mean(epoch_losses))
        if epoch % 10 == 0 or epoch == N_EPOCHS - 1:
            val_loss = evaluate(dynamics, states, val_starts, t_rel, WINDOW_STEPS)
            val_losses.append((epoch, val_loss))
            print(f"epoch {epoch:3d} | train {train_losses[-1]:.3e} | val {val_loss:.3e}")

    final_val_loss = evaluate(dynamics, states, val_starts, t_rel, WINDOW_STEPS)
    print(f"\nphysics-only {physics_only_val_loss:.3e} -> trained {final_val_loss:.3e}")
    print("Treat this comparison as PRELIMINARY -- see module docstring.")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(train_losses, label="train")
    xs, ys = zip(*val_losses)
    ax.plot(xs, ys, "o-", label="val")
    ax.axhline(physics_only_val_loss, color="gray", linestyle="--", label="physics-only baseline")
    ax.set_yscale("log"); ax.set_xlabel("epoch"); ax.legend()
    ax.set_title("Phase 2 training (preliminary -- single object)")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "..", "phase2_training.png"), dpi=130)

    torch.save(residual_mlp.state_dict(),
               os.path.join(os.path.dirname(__file__), "..", "residual_mlp.pt"))
    print("Saved phase2_training.png and residual_mlp.pt")


if __name__ == "__main__":
    main()