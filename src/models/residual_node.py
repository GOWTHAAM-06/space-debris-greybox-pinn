"""
Phase 2: grey-box residual Neural ODE.

dx/dt = f_physics(x)   [two-body + J2, same constants as Phase 1]
      + g_theta(x)      [small MLP, learns the unmodeled residual]

Design choices (matter for your methodology section, not just the code):

1. Canonical units for the MLP's INPUT view only. Position (~1e3-1e4 km)
   and velocity (~1-8 km/s) differ by orders of magnitude -- bad
   conditioning for a neural net. We rescale by DU/VU purely for what the
   MLP sees; the ODE integration itself stays in physical km/km-s,
   unchanged from Phase 1.

2. Zero-initialized final layer. At init the residual MLP outputs exactly
   zero, so hybrid == pure physics. This gives a free, exact sanity check
   (see train_residual_node.py) and means the network only ever learns a
   correction, never has to reconstruct gravity from scratch.

3. Autonomous dynamics (no explicit t input). J2 and short-horizon drag
   are both approximately time-independent (drag depends on altitude, not
   clock time) -- state this as a deliberate simplification / limitation
   in your report, not an oversight.

KNOWN LIMITATION (found by actually training this, not assumed): on a
single 72h trajectory of one object, training signal is weak and noisy --
validation loss does not reliably beat the physics-only baseline yet.
Do not report an "% improvement" number from this configuration alone.
See train_residual_node.py's docstring for the recommended next steps
(curriculum learning on window length + multi-object training set).
"""

import torch
import torch.nn as nn

# Same WGS72 constants as src/physics/frames_and_ode.py -- keep both files
# in sync if you ever change one.
MU_EARTH = 398600.8
R_EARTH = 6378.135
J2 = 0.001082616

DU = R_EARTH
TU = (DU**3 / MU_EARTH) ** 0.5
VU = DU / TU
AU = DU / TU**2


def two_body_j2_accel_torch(r: torch.Tensor) -> torch.Tensor:
    """Batched torch version of frames_and_ode.two_body_j2_accel.
    Verified numerically identical to the numpy version (max abs diff: 0.0)."""
    rn = torch.linalg.norm(r, dim=-1, keepdim=True)
    x, y, z = r[..., 0:1], r[..., 1:2], r[..., 2:3]

    a_two_body = -MU_EARTH * r / rn**3
    factor = 1.5 * J2 * MU_EARTH * R_EARTH**2 / rn**5
    zr2 = (z / rn) ** 2
    a_j2 = factor * torch.cat([
        x * (5 * zr2 - 1),
        y * (5 * zr2 - 1),
        z * (5 * zr2 - 3),
    ], dim=-1)
    return a_two_body + a_j2


class ResidualAccelMLP(nn.Module):
    def __init__(self, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 3),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, state_phys: torch.Tensor) -> torch.Tensor:
        r_norm = state_phys[..., :3] / DU
        v_norm = state_phys[..., 3:] / VU
        x = torch.cat([r_norm, v_norm], dim=-1)
        return self.net(x) * AU


class HybridDynamics(nn.Module):
    def __init__(self, residual_mlp: ResidualAccelMLP, use_residual: bool = True):
        super().__init__()
        self.residual = residual_mlp
        self.use_residual = use_residual  # False = pure-physics ablation

    def forward(self, t: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        r, v = state[..., :3], state[..., 3:]
        a_physics = two_body_j2_accel_torch(r)
        a_total = a_physics + self.residual(state) if self.use_residual else a_physics
        return torch.cat([v, a_total], dim=-1)