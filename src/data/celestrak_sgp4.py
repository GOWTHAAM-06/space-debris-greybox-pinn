"""
Phase 1: fetch (or load cached) TLE, propagate with SGP4, and produce a
chronological (never shuffled) train/val/test split of the resulting trajectory.
"""

from __future__ import annotations
import numpy as np
from sgp4.api import Satrec, WGS72


def load_satellite_from_tle(line1: str, line2: str) -> Satrec:
    """Build an sgp4 Satrec from two TLE lines, forcing WGS72 so it stays
    numerically consistent with frames_and_ode.py."""
    return Satrec.twoline2rv(line1, line2, WGS72)


def fetch_tle_from_celestrak(group: str = "stations",
                              name_filter: str | None = None,
                              save_path: str | None = None):
    """
    Pulls a TLE group file from CelesTrak -- needs real internet access,
    run this on your own laptop, not inside any sandboxed tool. If you
    can't reach the network, save TLE lines to a local .txt (3 lines per
    satellite) and call load_satellite_from_tle() directly instead.
    """
    import requests
    url = f"https://celestrak.org/NORAD/elements/gp.php?GROUP={group}&FORMAT=tle"
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    lines = [l for l in resp.text.splitlines() if l.strip()]

    sats = []
    for i in range(0, len(lines) - 2, 3):
        name, l1, l2 = lines[i].strip(), lines[i + 1], lines[i + 2]
        if name_filter and name_filter.lower() not in name.lower():
            continue
        sats.append((name, l1, l2))

    if save_path:
        with open(save_path, "w") as f:
            for name, l1, l2 in sats:
                f.write(f"{name}\n{l1}\n{l2}\n")
    return sats


def propagate_sgp4(sat: Satrec, start_jd: float, start_fr: float,
                    duration_hours: float, step_seconds: float) -> dict:
    """Propagate a Satrec forward with SGP4 at fixed cadence."""
    n_steps = int(duration_hours * 3600 / step_seconds) + 1
    t_sec = np.arange(n_steps) * step_seconds

    jd_arr = np.full(n_steps, start_jd)
    fr_arr = start_fr + t_sec / 86400.0

    err, r, v = sat.sgp4_array(jd_arr, fr_arr)

    if np.any(err != 0):
        bad = np.unique(err[err != 0])
        raise RuntimeError(f"sgp4 returned nonzero error code(s) {bad} -- "
                            f"check TLE validity and propagation window length.")

    return {"t_sec": t_sec, "r": r, "v": v, "error_codes": err}


def chronological_split(t_sec: np.ndarray, train_frac: float = 0.6,
                         val_frac: float = 0.2):
    """NEVER shuffle a trajectory before splitting, or you leak future
    dynamics into training. Returns (train_idx, val_idx, test_idx) masks."""
    n = len(t_sec)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)

    train_idx = np.zeros(n, dtype=bool)
    val_idx = np.zeros(n, dtype=bool)
    test_idx = np.zeros(n, dtype=bool)

    train_idx[:n_train] = True
    val_idx[n_train:n_train + n_val] = True
    test_idx[n_train + n_val:] = True
    return train_idx, val_idx, test_idx