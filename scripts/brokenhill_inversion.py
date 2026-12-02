"""Broken Hill: full 3-D ModEM inversion of the published data through pyCSAMT.

Re-inverts the observed data of AlQahtani et al. (2026; JGR Solid Earth,
doi:10.1029/2026JB035666; data doi:10.5281/zenodo.21272106, CC-BY) with
Mod3DMT driven by ``pycsamt.models.modem``. The authors' starting model,
covariance and control settings are not part of the data release (they are
described only in their Supporting Information), so this run uses stated,
standard choices and is compared against the published final model:

* mesh   : the published model grid (129 x 120 x 55 cells), unchanged;
* start  : uniform 100 ohm-m half-space on that grid;
* data   : ``BH_31.dat`` exactly as released (authors' errors);
* covariance : smoothing 0.3 in x, y, z, 1 smoothing pass;
* NLCG   : lambda0 = 10, lambda divisor 10, target RMS 1.05, 100 iterations.

Usage (HPC, inside a Slurm allocation)::

    python brokenhill_inversion.py prep --out RUN
    python brokenhill_inversion.py run  --out RUN --np 49 --binary /path/Mod3DMT
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import sys
import time
import os
from pathlib import Path

import numpy as np

REPO = Path(os.environ.get("PYCSAMT_REPO", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO))
SRC = REPO / "data" / "MT" / "broken-hill" / "final-models"

SETTINGS = {
    "initial_rho": 100.0, "smooth_x": 0.3, "smooth_y": 0.3, "smooth_z": 0.3,
    "n_smooth_iter": 1, "initial_lambda": 10.0, "lambda_divisor": 10.0,
    "target_rms": 1.05, "max_iterations": 100, "output_stem": "BH_pycsamt",
}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def cfg_for(binary: str | None = None, n_procs: int = 1):
    from pycsamt.models.modem.config import ModEmConfig
    cfg = ModEmConfig(**SETTINGS)
    cfg.mode = "3d"
    if binary:
        cfg.binary_3d = binary
    cfg.use_mpi = n_procs > 1
    cfg.n_procs = n_procs
    return cfg


def prep(out: Path) -> None:
    from pycsamt.models.modem.control import ModEmControl
    from pycsamt.models.modem.covariance import ModEmCovariance
    from pycsamt.models.modem.model3d import ModEmModel3D

    out.mkdir(parents=True, exist_ok=True)
    for f in ("BH_31.dat", "BH_31_NLCG_030.rho", "BH_31_NLCG_030.dat"):
        shutil.copy2(SRC / f, out / f)
    cfg = cfg_for()
    model = ModEmModel3D.read(out / "BH_31_NLCG_030.rho")
    published = np.array(model.rho_loge, copy=True)
    model.rho_loge = np.full_like(published, np.log(cfg.initial_rho))
    model.write(out / "BH_start.rho")
    cov = ModEmCovariance.from_model(model, config=cfg)
    cov.write(out / "BH.cov")
    ModEmControl.from_config(cfg).write(out / "BH.inv")
    rec = {
        "dataset": "Broken Hill (AlQahtani et al. 2026), CC-BY, doi:10.5281/zenodo.21272106",
        "settings": SETTINGS,
        "grid": {"nx": int(model.nx), "ny": int(model.ny), "nz": int(model.nz)},
        "inputs": {f: sha256(out / f) for f in
                   ("BH_31.dat", "BH_31_NLCG_030.rho", "BH_start.rho", "BH.cov", "BH.inv")},
    }
    (out / "prep_record.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec["grid"]), "prepared in", out)


def run(out: Path, n_procs: int, binary: str) -> None:
    from pycsamt.models.modem.runner import ModEmRunner

    cfg = cfg_for(binary, n_procs)
    runner = ModEmRunner(out, config=cfg)
    t0 = time.time()
    rec = json.loads((out / "prep_record.json").read_text())
    rec.update({"binary": binary, "binary_sha256": sha256(Path(binary)), "n_procs": n_procs,
                "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                                "node": platform.node()},
                "started": time.strftime("%Y-%m-%dT%H:%M:%S")})
    (out / "run_record.json").write_text(json.dumps(rec, indent=2))
    res = runner.run("BH_start.rho", "BH_31.dat", "BH.inv", covariance="BH.cov",
                     mode="3d", use_mpi=n_procs > 1, n_procs=n_procs, load_result=False)
    rec["elapsed_s"] = time.time() - t0
    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    rec["result"] = None if res is None else str(res)
    (out / "run_record.json").write_text(json.dumps(rec, indent=2))
    print("done", rec["elapsed_s"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("prep", "run"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--np", type=int, default=49)
    ap.add_argument("--binary", default="Mod3DMT")
    ap.add_argument("--initial-rho", type=float, default=None,
                    help="half-space start and prior (ohm m); default 100")
    a = ap.parse_args()
    if a.initial_rho is not None:
        SETTINGS["initial_rho"] = a.initial_rho
    out = Path(a.out).resolve()
    if a.action == "prep":
        prep(out)
    else:
        run(out, a.np, a.binary)


if __name__ == "__main__":
    main()
