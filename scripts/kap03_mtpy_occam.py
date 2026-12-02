"""KAP03: build the Occam2D data file with mtpy-v2 from the same EDIs.

Independent-software comparison for the pyCSAMT route
(``field_baohuashan_manual.py --edi-dir data/MT/kap03lmt_edis ...``).
Same choices: rotation by the strike angle, joint TE+TM (log10 rho + phase),
10 % error floor on |Z| (= 20 % on rho, 5.73 deg on phase), same band.

Run with the mtpy-v2 interpreter (E:/_DATA/envs/mtpy-v2)::

    python kap03_mtpy_occam.py --edi-dir <repo>/data/MT/kap03lmt_edis --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--edi-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--strike", type=float, default=-45.0)
    ap.add_argument("--z-err", type=float, default=10.0, help="percent floor on |Z|")
    ap.add_argument("--utm-epsg", type=int, default=32735)
    ap.add_argument("--fmin", type=float, default=5e-5)
    ap.add_argument("--fmax", type=float, default=0.05)
    a = ap.parse_args()

    import mtpy
    from mtpy import MT
    from mtpy.core import MTData

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    edis = sorted(Path(a.edi_dir).glob("*.edi"))
    md = MTData()
    md.utm_epsg = a.utm_epsg
    # MTData.rotate() fails on this collection in mtpy-v2 2.1.4 (pandas
    # InvalidIndexError in the batch path); rotating each MT object with the
    # same angle and convention before adding it is equivalent.
    mts, n_dropped = [], {}
    for f in edis:
        m = MT(f)
        m.read()
        m.utm_epsg = a.utm_epsg  # otherwise east/north stay 0 in mtpy-v2 2.1.4
        # KAP03 EDIs pad the >FREQ block with 999.0 sentinels (duplicated
        # periods); mtpy-v2 has no band selection before rotation, so keep the
        # inversion band explicitly -- the same rule as pyCSAMT select_freq_all.
        f = 1.0 / np.asarray(m.period)
        keep = np.where((f >= a.fmin) & (f <= a.fmax))[0]
        n_dropped[f.name if False else Path(m.fn).name] = int(f.size - keep.size)
        m._transfer_function = m._transfer_function.isel(period=keep)
        m.rotate(a.strike)
        mts.append(m)
    md.add_station(mts)
    md.compute_relative_locations()
    md.compute_model_errors(z_error_value=a.z_err, z_error_type="geometric_mean", z_floor=True)

    loc = md.station_locations.sort_values("east")
    x1, y1 = float(loc.east.iloc[0]), float(loc.north.iloc[0])
    x2, y2 = float(loc.east.iloc[-1]), float(loc.north.iloc[-1])
    prof = md.get_profile(x1, y1, x2, y2, radius=200_000)
    od = prof.to_occam2d(model_mode="4", geoelectric_strike=a.strike)
    od.write_data_file(out / "OccamDataFile.dat")
    (out / "mtpy_record.json").write_text(json.dumps({
        "mtpy_version": mtpy.__version__, "n_edis": len(edis), "n_profile": int(prof.n_stations)
        if hasattr(prof, "n_stations") else None,
        "strike": a.strike, "z_err_percent": a.z_err, "utm_epsg": a.utm_epsg,
        "profile_endpoints": [x1, y1, x2, y2], "band_hz": [a.fmin, a.fmax],
        "periods_dropped_outside_band": n_dropped}, indent=2))
    print("written", out / "OccamDataFile.dat")


if __name__ == "__main__":
    main()
