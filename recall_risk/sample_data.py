"""Generate small fake files in NHTSA's exact flat-file layout, for tests and CI.

Real NHTSA files are hundreds of MB, so they are not stored in the repo.
"""
from pathlib import Path

import numpy as np

from . import config

MAKES = {"FORD": ["F-150", "ESCAPE", "EXPLORER"], "CHEVROLET": ["EQUINOX", "SILVERADO", "MALIBU"],
         "JEEP": ["WRANGLER", "CHEROKEE"], "HONDA": ["CIVIC", "ACCORD"], "TOYOTA": ["CAMRY", "RAV4"]}
SYSTEMS = ["POWER TRAIN:AUTOMATIC TRANSMISSION", "ENGINE", "ELECTRICAL SYSTEM", "AIR BAGS",
           "SERVICE BRAKES, HYDRAULIC", "STEERING", "BACK OVER PREVENTION:REARVIEW CAMERA"]
N_CMPL_FIELDS, N_RCL_FIELDS = 51, 29


def _ym(idx):
    return idx // 12, idx % 12 + 1


def _date(idx, rng):
    y, m = _ym(idx)
    return f"{y}{m:02d}{int(rng.integers(1, 28)):02d}"


def generate(out_dir, seed=7):
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    start, end = config.month_index(2008, 1), config.month_index(2024, 12)

    cmpl_rows, rcl_rows = [], []
    odino, campaign = 10000000, 0
    for make, models in MAKES.items():
        for model in models:
            for year in range(2008, 2023):
                for system in SYSTEMS:
                    launch = config.month_index(year - 1, 9)
                    rate = rng.uniform(0.05, 0.6)
                    rate_by_month = {m: rate for m in range(launch, end + 1)}
                    roll = rng.random()
                    if roll < 0.18:
                        # Real defect: complaints climb for months, then a recall, then a news surge
                        rmonth = int(rng.integers(launch + 18, min(end, launch + 90)))
                        ramp = int(rng.integers(4, 12))
                        for m in range(rmonth - ramp, rmonth):
                            rate_by_month[m] = rate + rng.uniform(2.5, 6.0)
                        for m in range(rmonth, min(end, rmonth + 4) + 1):
                            rate_by_month[m] = rate + 8.0
                        campaign += 1
                        rcl_rows.append((campaign, make, model, year, system, rmonth))
                    elif roll < 0.24:
                        # Recall found by the automaker's own testing: no complaint spike
                        rmonth = int(rng.integers(launch + 12, min(end, launch + 90)))
                        campaign += 1
                        rcl_rows.append((campaign, make, model, year, system, rmonth))
                    elif roll < 0.32:
                        # False alarm: a spike that never becomes a recall
                        sm = int(rng.integers(launch + 12, min(end, launch + 90)))
                        for m in range(sm, sm + 3):
                            rate_by_month[m] = rate + rng.uniform(3.0, 6.0)
                    for m, lam in rate_by_month.items():
                        if m < start or m > end:
                            continue
                        for _ in range(rng.poisson(lam)):
                            odino += 1
                            row = [""] * N_CMPL_FIELDS
                            row[0], row[1], row[2] = str(odino), str(odino), f"{make} MOTOR CO"
                            row[3], row[4], row[5] = make, model, str(year)
                            row[6] = "Y" if rng.random() < 0.05 else "N"
                            row[8] = "Y" if rng.random() < 0.01 else "N"
                            row[9], row[10] = str(int(rng.random() < 0.03)), "0"
                            row[11] = system
                            row[15] = row[16] = _date(m, rng)
                            row[19] = "CAR DID SOMETHING UNEXPECTED"
                            row[45] = "V"
                            cmpl_rows.append("\t".join(row))

    cmpl_path = out / "FLAT_CMPL_SAMPLE.txt"
    cmpl_path.write_text("\n".join(cmpl_rows) + "\n", encoding="latin-1")

    lines = []
    for i, (camp, make, model, year, system, rmonth) in enumerate(rcl_rows, start=1):
        y, _ = _ym(rmonth)
        row = [""] * N_RCL_FIELDS
        row[0] = str(i)
        row[1] = f"{y % 100:02d}V{camp % 1000:03d}000"
        row[2], row[3], row[4] = make, model, str(year)
        row[6] = system + ":FAKE PART"
        row[7] = f"{make} MOTOR CO"
        row[10] = "V"
        row[15] = _date(rmonth, rng)
        lines.append("\t".join(row))
    rcl_path = out / "FLAT_RCL_SAMPLE.txt"
    rcl_path.write_text("\n".join(lines) + "\n", encoding="latin-1")
    return cmpl_path, rcl_path
