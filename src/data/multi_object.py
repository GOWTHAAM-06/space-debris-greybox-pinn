"""
Multi-object support: generate a small synthetic LEO population directly
from orbital elements (bypassing TLE strings, via sgp4init), so object-
level held-out testing works without needing live internet access.

For REAL experiments: fetch real debris TLEs on my own machine with
celestrak_sgp4.fetch_tle_from_celestrak(save_path=...), then use
load_tle_catalog_from_file() below instead of the synthetic generator.
"""

from __future__ import annotations
import numpy as np
from sgp4.api import Satrec, WGS72, jday
from .celestrak_sgp4 import load_satellite_from_tle

MU_EARTH = 398600.8
R_EARTH = 6378.135
JD_1949_DEC_31 = 2433281.5  


def _epoch_days(year, month, day, hour=0, minute=0, second=0.0):
    jd, fr = jday(year, month, day, hour, minute, second)
    return (jd + fr) - JD_1949_DEC_31, jd, fr


def make_synthetic_population(n_objects: int, seed: int = 0,
                               altitude_km_range=(450.0, 750.0),
                               inclination_deg_range=(30.0, 98.0),
                               bstar_center: float = -3.0e-5,
                               bstar_spread: float = 0.3e-5,
                               epoch=(2025, 6, 1)):
    rng = np.random.default_rng(seed)
    epoch_days, jd, fr = _epoch_days(*epoch)

    population = []
    for i in range(n_objects):
        alt = rng.uniform(*altitude_km_range)
        a = R_EARTH + alt
        ecc = rng.uniform(0.0001, 0.005)
        incl_deg = rng.uniform(*inclination_deg_range)
        raan_deg = rng.uniform(0.0, 360.0)
        argp_deg = rng.uniform(0.0, 360.0)
        ma_deg = rng.uniform(0.0, 360.0)
        bstar = bstar_center + rng.uniform(-bstar_spread, bstar_spread)

        n_rad_per_sec = np.sqrt(MU_EARTH / a**3)
        no_kozai = n_rad_per_sec * 60.0  

        sat = Satrec()
        sat.sgp4init(
            WGS72, 'i', 90000 + i, epoch_days,
            bstar, 0.0, 0.0,
            ecc,
            np.radians(argp_deg), np.radians(incl_deg), np.radians(ma_deg),
            no_kozai, np.radians(raan_deg),
        )
        population.append({
            "name": f"SYN-{90000+i}",
            "satrec": sat,
            "elements": dict(altitude_km=alt, eccentricity=ecc,
                              inclination_deg=incl_deg, raan_deg=raan_deg,
                              argp_deg=argp_deg, mean_anomaly_deg=ma_deg,
                              bstar=bstar),
        })
    return population


def load_tle_catalog_from_file(path: str):
    """Load a cached multi-satellite TLE file (3 lines per object: name,
    line1, line2 -- matches fetch_tle_from_celestrak(save_path=...))."""
    with open(path) as f:
        lines = [l for l in f.read().splitlines() if l.strip()]
    population = []
    for i in range(0, len(lines) - 2, 3):
        name, l1, l2 = lines[i].strip(), lines[i + 1], lines[i + 2]
        sat = load_satellite_from_tle(l1, l2)
        population.append({"name": name, "satrec": sat, "elements": None})
    return population