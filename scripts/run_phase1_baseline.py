"""
Phase 1 baseline: SGP4 vs an independent RK45 (two-body + J2) integration.
Run: python scripts/run_phase1_baseline.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data.celestrak_sgp4 import load_satellite_from_tle, propagate_sgp4
from src.physics.frames_and_ode import (
    two_body_j2_ode, specific_energy, specific_angular_momentum, eci_to_rtn_matrix,
)

# Placeholder TLE (ISS, public test vector) -- swap for a real debris TLE
# fetched from CelesTrak once you're running this with internet access.
LINE1 = "1 25544U 98067A   20194.88612269 -.00002218  00000-0 -31515-4 0  9992"
LINE2 = "2 25544  51.6461 221.2784 0001413  89.1723 280.4612 15.49507896236008"

DURATION_HOURS = 48.0
STEP_SECONDS = 60.0


def main():
    sat = load_satellite_from_tle(LINE1, LINE2)

    sgp4_out = propagate_sgp4(sat, sat.jdsatepoch, sat.jdsatepochF, DURATION_HOURS, STEP_SECONDS)
    t_sec, r_sgp4, v_sgp4 = sgp4_out["t_sec"], sgp4_out["r"], sgp4_out["v"]

    state0 = np.concatenate([r_sgp4[0], v_sgp4[0]])
    sol = solve_ivp(two_body_j2_ode, (t_sec[0], t_sec[-1]), state0,
                     t_eval=t_sec, method="RK45", rtol=1e-10, atol=1e-10)
    if not sol.success:
        raise RuntimeError(f"RK45 integration failed: {sol.message}")

    r_rk45, v_rk45 = sol.y[:3].T, sol.y[3:].T

    pos_err = r_sgp4 - r_rk45
    pos_err_3d = np.linalg.norm(pos_err, axis=1)
    rmse_3d = np.sqrt(np.mean(pos_err_3d**2))

    rtn_err = np.array([eci_to_rtn_matrix(r_rk45[i], v_rk45[i]) @ pos_err[i]
                         for i in range(len(t_sec))])
    rmse_r, rmse_t, rmse_n = [np.sqrt(np.mean(rtn_err[:, k]**2)) for k in range(3)]

    energies = np.array([specific_energy(sol.y[:, i]) for i in range(sol.y.shape[1])])
    h_vecs = np.array([specific_angular_momentum(sol.y[:, i]) for i in range(sol.y.shape[1])])
    h_z, h_mags = h_vecs[:, 2], np.linalg.norm(h_vecs, axis=1)

    energy_drift = (energies.max() - energies.min()) / abs(energies[0])
    hz_drift = (h_z.max() - h_z.min()) / abs(h_z[0])
    hmag_drift = (h_mags.max() - h_mags.min()) / abs(h_mags[0])

    print(f"3D RMSE (SGP4 vs RK45 J2): {rmse_3d*1000:.2f} m")
    print(f"RTN RMSE -> R:{rmse_r*1000:.2f} T:{rmse_t*1000:.2f} N:{rmse_n*1000:.2f} m")
    print(f"Energy drift (invariant): {energy_drift:.2e} | H_z drift (invariant): {hz_drift:.2e}")
    print(f"|h| drift (expected nodal regression, not a bug): {hmag_drift:.2e}")

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes[0, 0].plot(t_sec/3600, pos_err_3d*1000); axes[0, 0].set_title("3D position error")
    axes[0, 1].plot(t_sec/3600, rtn_err[:, 0]*1000, label="R")
    axes[0, 1].plot(t_sec/3600, rtn_err[:, 1]*1000, label="T")
    axes[0, 1].plot(t_sec/3600, rtn_err[:, 2]*1000, label="N")
    axes[0, 1].set_title("RTN error"); axes[0, 1].legend()
    axes[1, 0].plot(t_sec/3600, (energies-energies[0])/abs(energies[0]))
    axes[1, 0].set_title("Energy drift (sanity check)")
    axes[1, 1].plot(t_sec/3600, (h_z-h_z[0])/abs(h_z[0]), label="H_z (invariant)")
    axes[1, 1].plot(t_sec/3600, (h_mags-h_mags[0])/abs(h_mags[0]), label="|h| (expected drift)")
    axes[1, 1].set_title("Angular momentum checks"); axes[1, 1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "..", "phase1_baseline.png"), dpi=130)
    print("Saved phase1_baseline.png")


if __name__ == "__main__":
    main()