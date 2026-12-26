"""
Two-body + J2 physics, RTN frame conversion, and conserved-quantity drift checks.

IMPORTANT: these constants are WGS72, not WGS84. The python `sgp4` package
defaults to WGS72 (that is what the official SGP4 spec and CelesTrak's own
tutorial both mandate), so our "truth" generator and our grey-box physics
term MUST use the same constants SGP4 uses internally. Mixing WGS72 (SGP4)
with WGS84 (a different mu/J2) introduces a small, constant, non-physical
bias that a residual network would otherwise "learn" as if it were a real
unmodeled perturbation -- which would quietly corrupt the whole experiment.
"""

import numpy as np

# ---- WGS72 constants (match sgp4's default gravity model) ----
MU_EARTH = 398600.8          # km^3 / s^2  (WGS72; NOT 398600.4418, which is WGS84)
R_EARTH = 6378.135           # km          (WGS72 equatorial radius)
J2 = 0.001082616             # WGS72 J2 zonal harmonic (dimensionless)


def two_body_j2_accel(r_vec: np.ndarray) -> np.ndarray:
    """
    Acceleration from two-body gravity + J2 oblateness, in an inertial
    (TEME) frame. r_vec: shape (3,), km. Returns acceleration in km/s^2.
    """
    r = np.linalg.norm(r_vec)
    x, y, z = r_vec

    a_two_body = -MU_EARTH * r_vec / r**3

    factor = 1.5 * J2 * MU_EARTH * R_EARTH**2 / r**5
    zr2 = (z / r) ** 2
    a_j2 = factor * np.array([
        x * (5 * zr2 - 1),
        y * (5 * zr2 - 1),
        z * (5 * zr2 - 3),
    ])

    return a_two_body + a_j2


def two_body_j2_ode(t: float, state: np.ndarray) -> np.ndarray:
    """State-derivative function for scipy.integrate.solve_ivp.
    state = [x, y, z, vx, vy, vz] (km, km/s)."""
    r_vec = state[:3]
    v_vec = state[3:]
    a_vec = two_body_j2_accel(r_vec)
    return np.concatenate([v_vec, a_vec])


def _j2_potential(r_vec: np.ndarray) -> float:
    """J2 contribution to the specific potential energy. This MUST be
    included for the energy check below to mean anything: two-body energy
    alone (0.5 v^2 - mu/r) is not conserved once J2 is in the dynamics,
    because that ignores J2's own potential-energy term -- it's not a bug
    in the integrator, it's an incomplete invariant."""
    r = np.linalg.norm(r_vec)
    z = r_vec[2]
    return (MU_EARTH * J2 * R_EARTH**2) / (2 * r**3) * (3 * (z / r) ** 2 - 1)


def specific_energy(state: np.ndarray) -> float:
    """Total specific orbital energy under two-body + J2 (KE + full
    potential, including the J2 term). This IS exactly conserved along a
    true two-body+J2 trajectory -- drift here is a genuine integrator-
    tolerance sanity check. Expect ~1e-9 or better with rtol=atol=1e-10."""
    r_vec, v_vec = state[:3], state[3:]
    r = np.linalg.norm(r_vec)
    v2 = np.dot(v_vec, v_vec)
    return 0.5 * v2 - MU_EARTH / r + _j2_potential(r_vec)


def specific_angular_momentum(state: np.ndarray) -> np.ndarray:
    """Specific angular momentum vector h = r x v.

    CAUTION: under J2, only its z-component (H_z, along Earth's spin axis)
    is exactly conserved -- that's the textbook reason J2 causes orbit
    nodes to regress: the orbit plane itself rotates, so the full vector
    h (and |h|) is NOT conserved. Use h_z for a clean invariant check;
    treat any drift in |h| as expected secular precession, not a bug."""
    r_vec, v_vec = state[:3], state[3:]
    return np.cross(r_vec, v_vec)


def eci_to_rtn_matrix(r_vec: np.ndarray, v_vec: np.ndarray) -> np.ndarray:
    """Rotation matrix from inertial (ECI/TEME) frame to RTN
    (Radial-Transverse-Normal). Use: err_rtn = R @ (pos_pred - pos_true)."""
    r_hat = r_vec / np.linalg.norm(r_vec)
    h_vec = np.cross(r_vec, v_vec)
    n_hat = h_vec / np.linalg.norm(h_vec)
    t_hat = np.cross(n_hat, r_hat)
    return np.vstack([r_hat, t_hat, n_hat])


def position_error_rtn(r_pred, r_true, r_ref_for_frame, v_ref_for_frame):
    """Project a position error vector into the RTN frame defined by a
    reference state (conventionally the 'truth' state at that epoch)."""
    rot = eci_to_rtn_matrix(r_ref_for_frame, v_ref_for_frame)
    return rot @ (r_pred - r_true)