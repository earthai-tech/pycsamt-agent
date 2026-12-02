"""Direct-library ("manual") Occam2D inversion of Baohuashan AMT line L26.

Processing mirrors the published expert study (Kouabena et al., 2025,
Ore Geol. Rev. 185, 106798): 27 frequencies 10.16-1032 Hz, rotation to the
geoelectric strike (52.5 deg for L26), AMA static-shift correction and a joint
TE+TM Occam2D inversion (25 iterations).

This is the reference run that the agent-driven workflow must reproduce.
Usage (from the repository root)::

    python PAPERS/CAGEO/R2/scripts/field_baohuashan_manual.py --line L26PLT \
        --strike 52.5 --out PAPERS/CAGEO/R2/experiments/field/baohuashan_L26/manual
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
import os
from pathlib import Path

import numpy as np

REPO = Path(os.environ.get("PYCSAMT_REPO", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--line", default="L26PLT")
    ap.add_argument("--strike", type=float, default=52.5)
    ap.add_argument("--fmin", type=float, default=10.0)
    ap.add_argument("--fmax", type=float, default=1100.0)
    ap.add_argument("--err-rho", type=float, default=0.10)
    ap.add_argument("--err-phase", type=float, default=2.86)
    ap.add_argument("--max-iter", type=int, default=25)
    ap.add_argument("--n-layers", type=int, default=45)
    ap.add_argument("--max-depth", type=float, default=4000.0)
    ap.add_argument("--cell-x", type=float, default=50.0)
    ap.add_argument("--depth-scale", type=float, default=1.12)
    ap.add_argument("--top-cell", type=float, default=10.0,
                    help="thickness of the first layer [m]; with --depth-scale and "
                    "--n-layers it sets the mesh depth (--max-depth only caps it)")
    ap.add_argument("--quadrant", type=float, nargs=2, default=(0.0, 90.0),
                    help="phase window in degrees; out-of-quadrant rows are masked")
    ap.add_argument("--edi-dir", default=None,
                    help="EDI folder (default: data/AMT/WILLY_DATA/<line>)")
    ap.add_argument("--static-shift", choices=("ama", "none"), default="ama")
    ap.add_argument("--no-run", action="store_true")
    ap.add_argument("--binary", default=None,
                    help="Occam2D executable (default: the vendored Windows build)")
    ap.add_argument("--timeout-h", type=float, default=6.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from pycsamt.api import read_edis
    from pycsamt.emtools.ss import correct_ss_ama
    from pycsamt.inversion import run_inversion
    from pycsamt.inversion.config import InversionConfig
    from pycsamt.site.edit import rotate_all, select_freq_all

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    edi_dir = Path(a.edi_dir).resolve() if a.edi_dir else REPO / "data" / "AMT" / "WILLY_DATA" / a.line
    edis = sorted(edi_dir.glob("*.edi"))
    t0 = time.time()

    sites = read_edis(str(edi_dir), recursive=False, verbose=0)
    sites = select_freq_all(sites, fmin=a.fmin, fmax=a.fmax)
    sites = rotate_all(sites, a.strike)
    if a.static_shift == "ama":
        sites = correct_ss_ama(sites, pband=(1.0 / a.fmax, 1.0 / a.fmin))

    binary = Path(a.binary).resolve() if a.binary else (
        REPO / "pycsamt" / "models" / "occam2d" / "_source" / "Occam2D.exe")
    cfg = InversionConfig(
        method="mt", dimension="2d", backend="occam2d",
        data=sites, workdir=str(out / "occam"), output_dir=str(out / "occam"),
        error_floor=a.err_rho, phase_error=a.err_phase,
        max_iter=a.max_iter, run_external=not a.no_run,
        backend_options={
            "modes": ["TE", "TM"],
            "n_layers": a.n_layers,
            "max_depth": a.max_depth,
            "cell_size_horizontal": a.cell_x,
            "depth_scale": a.depth_scale,
            "cell_size_vertical_top": a.top_cell,
            "phase_quadrant": tuple(a.quadrant),
            "binary_path": str(binary),
            "runner": {"timeout": int(a.timeout_h * 3600)},
        },
    )
    res = run_inversion(cfg)
    masked = list((getattr(res, "metadata", {}) or {}).get("masked_rows", []))
    elapsed = time.time() - t0

    record = {
        "route": "direct_library",
        "line": a.line,
        "inputs": {p.name: sha256(p) for p in edis},
        "edi_dir": str(edi_dir.relative_to(REPO)) if edi_dir.is_relative_to(REPO) else str(edi_dir),
        "settings": {k: v for k, v in vars(a).items() if k not in ("out", "edi_dir", "binary", "timeout_h")},
        "binary_sha256": sha256(binary) if binary.exists() else None,
        "status": str(getattr(res, "status", None)),
        "rms": float(getattr(res, "rms", np.nan)),
        "n_iter": int(getattr(res, "n_iter", 0) or 0),
        "warnings": list(getattr(res, "warnings", []) or []),
        "metadata": {k: (v if isinstance(v, (bool, int, float, type(None))) else str(v))
                     for k, v in (getattr(res, "metadata", {}) or {}).items()
                     if k != "masked_rows"},
        "elapsed_s": elapsed,
        "masked_rows": masked,
        "environment": {"python": sys.version, "platform": platform.platform(),
                        "numpy": np.__version__},
    }
    (out / "run_record.json").write_text(json.dumps(record, indent=2))
    print(json.dumps({k: record[k] for k in ("status", "rms", "n_iter", "elapsed_s")}),
          "masked:", len(masked))


if __name__ == "__main__":
    main()
