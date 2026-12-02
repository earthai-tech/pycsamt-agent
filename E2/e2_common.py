"""Read an E2 workbook in English or French into canonical English keys/values."""
from __future__ import annotations

from openpyxl import load_workbook

import e2_fr as fr

_REV = {v: k for k, v in fr.HEADERS_FR.items()}


def read_requests(path):
    """Return (rows, lang). Header names, oui/non and the French "no line" label are mapped back."""
    wb = load_workbook(path, data_only=True)
    lang = "fr" if "Requetes" in wb.sheetnames else "en"
    ws = wb["Requetes" if lang == "fr" else "Requests"]
    hdr = [_REV.get(c.value, c.value) for c in ws[1]]
    rows = []
    for r in ws.iter_rows(min_row=2, values_only=True):
        d = {k: (v.strip() if isinstance(v, str) else v) for k, v in zip(hdr, r)}
        for k in ("execution_allowed", "unsupported"):
            d[k] = fr.YES_NO_FR.get(d.get(k), d.get(k))
        if isinstance(d.get("line"), str) and d["line"].startswith(("aucun", "none")):
            d["line"] = None
        rows.append(d)
    return rows, lang
