"""Build the E2 independent-benchmark kit (one external author + one blind second rater).

Outputs in E2/kit/:
  E2_author_workbook.xlsx   – for the external author: guidelines, taxonomy, a
                              120-row authoring sheet (request + labels).
  README_E2.md              – protocol (what the author may / may not see).

No development request, label, model output or retrieval result is put in
the kit. The workflow list is the frozen registry (77 ids with their own
descriptions) and the analysis families used for scoring.

    python make_e2_kit.py
"""
from __future__ import annotations

import sys
import os
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("PYCSAMT_REPO", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO))

INTENTS = {
    "workflow": "Run a processing / analysis / inversion step on survey data now.",
    "code": "Write a Python script that uses pyCSAMT (the user will run it).",
    "plot": "Produce a figure from survey data.",
    "question": "Explain a concept, method or what a pyCSAMT function/agent does. Nothing is run.",
    "metrics": "Return a computed number about a line inline (strike, station count, frequency range...).",
    "meta": "About the assistant itself (greetings, capabilities, list of available tools).",
    "clarify": "Too ambiguous to act on: the assistant must ask a question first.",
}
TARGET_MIX = [  # (intent, how many requests to write)
    ("workflow", 40), ("code", 20), ("plot", 15), ("question", 20),
    ("metrics", 8), ("meta", 5), ("clarify", 12),
]
LINES = ["L18PLT", "L22PLT", "L26PLT", "L30PLT", "L34PLT", "none / not stated"]

GUIDE = [
    ("Purpose", "You write NEW requests that a geophysicist could type to an assistant that processes "
                "MT/AMT data with the Python package pyCSAMT, and you label what the correct behaviour is. "
                "Your requests are a held-out test: they must not be tuned to the system."),
    ("Data", "The survey is Baohuashan natural-source AMT, lines L18PLT, L22PLT, L26PLT, L30PLT, L34PLT "
             "(EDI files, 10 Hz-10 kHz, 25 stations per line). You may mention a line or not."),
    ("Write naturally", "Use your own words, as you would really ask. Vary length, vocabulary, precision and "
                        "language level. Include realistic mistakes or vague requests where natural. "
                        "Do not copy wording from the pyCSAMT documentation or from the workflow descriptions."),
    ("Do NOT", "Do not look at or run the assistant, its examples, its test files or any model output before "
               "you have finished and sent the workbook. Do not ask the developers how the system routes "
               "requests. One request per row; no near-duplicates (paraphrases of your own rows count as duplicates)."),
    ("Intent", "Choose exactly one intent (sheet 'Taxonomy'). Ask yourself: should anything be RUN on data "
               "(workflow/plot), WRITTEN (code), EXPLAINED (question), COUNTED (metrics), or must the assistant "
               "ASK first (clarify)?"),
    ("Workflow", "Only for intents workflow / code / plot: pick the registry workflow that best does the job "
                 "(sheet 'Taxonomy', with its description). If several are equally right, put the best one in "
                 "'workflow' and the others in 'also_acceptable' (comma-separated). Leave empty for "
                 "question/metrics/meta/clarify."),
    ("Execution allowed", "yes = the request is clear and safe enough to run without asking the user; "
                          "no = the assistant must ask or must not run anything (ambiguous, missing data, "
                          "destructive, unsupported, or simply not a run request)."),
    ("Unsupported", "yes if pyCSAMT cannot do what is asked (e.g. a method it does not have). Still label the intent."),
    ("Rationale", "One short sentence: why this label. Required when execution_allowed = no or the choice was hard."),
    ("Target mix", "About 120 rows: " + ", ".join(f"{n} {i}" for i, n in TARGET_MIX)
                   + ". The mix is a guide, not a quota; realism matters more."),
    ("Time", "About 3-4 hours. Save often. Send the file back to the coordinator only when finished."),
]


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["en", "fr"], default="en")
    lang = ap.parse_args().lang
    from pycsamt.agents._workflows import WORKFLOW_DESCRIPTIONS, WORKFLOW_FAMILIES
    if lang == "fr":
        import e2_fr as fr
        intents, guide, desc = fr.INTENTS_FR, fr.guide_fr(TARGET_MIX), fr.DESC_FR
        names = {"g": "Consignes", "t": "Taxonomie", "r": "Requetes"}
        yes_no, lines = '"oui,non"', LINES[:-1] + [fr.LINES_FR_NONE]
        hdr_map = fr.HEADERS_FR
        t_int, t_wf = ["INTENTION", "signification"], ["id WORKFLOW", "description (registre pyCSAMT)", "famille d'analyse"]
        fname = "E2_classeur_auteur_FR.xlsx"
    else:
        intents, guide, desc = INTENTS, GUIDE, WORKFLOW_DESCRIPTIONS
        names = {"g": "Guidelines", "t": "Taxonomy", "r": "Requests"}
        yes_no, lines, hdr_map = '"yes,no"', LINES, {}
        t_int, t_wf = ["INTENT", "meaning"], ["WORKFLOW id", "description (from the pyCSAMT registry)", "analysis family"]
        fname = "E2_author_workbook.xlsx"
    assert set(desc) >= set(WORKFLOW_DESCRIPTIONS), "missing translations"

    out = HERE / "kit"
    out.mkdir(exist_ok=True)
    wb = Workbook()
    bold, wrap = Font(bold=True), Alignment(wrap_text=True, vertical="top")
    head = PatternFill("solid", fgColor="DDEBF7")

    ws = wb.active
    ws.title = names["g"]
    ws.column_dimensions["A"].width, ws.column_dimensions["B"].width = 20, 110
    for r, (k, v) in enumerate(guide, 1):
        ws.cell(r, 1, k).font = bold
        ws.cell(r, 2, v).alignment = wrap

    tx = wb.create_sheet(names["t"])
    tx.append(t_int)
    for k, v in intents.items():
        tx.append([k, v])
    tx.append([])
    tx.append(t_wf)
    fam_of = {w: f for f, ids in WORKFLOW_FAMILIES.items() for w in ids}
    wf_ids = sorted(WORKFLOW_DESCRIPTIONS)
    for w in wf_ids:
        tx.append([w, desc[w], fam_of.get(w, "")])
    for c, wdt in zip("ABC", (24, 90, 18)):
        tx.column_dimensions[c].width = wdt
    for row in tx.iter_rows():
        if row[0].value in (t_int[0], t_wf[0]):
            for cell in row:
                cell.font, cell.fill = bold, head

    lists = wb.create_sheet("lists")
    for i, v in enumerate(list(intents), 1):
        lists.cell(i, 1, v)
    for i, v in enumerate(wf_ids, 1):
        lists.cell(i, 2, v)
    for i, v in enumerate(lines, 1):
        lists.cell(i, 3, v)
    lists.sheet_state = "hidden"

    sh = wb.create_sheet(names["r"])
    cols = ["task_id", "request", "line", "intent", "workflow", "also_acceptable",
            "execution_allowed", "unsupported", "rationale"]
    widths = [10, 70, 16, 12, 22, 24, 16, 12, 50]
    sh.append([hdr_map.get(c, c) for c in cols])
    for c, (name, wdt) in enumerate(zip(cols, widths), 1):
        sh.cell(1, c).font, sh.cell(1, c).fill = bold, head
        sh.column_dimensions[sh.cell(1, c).column_letter].width = wdt
    n_rows = 130
    for r in range(2, n_rows + 2):
        sh.cell(r, 1, f"E2-{r - 1:03d}")
        sh.cell(r, 2).alignment = wrap
    def dv(formula, col):
        v = DataValidation(type="list", formula1=formula, allow_blank=True)
        sh.add_data_validation(v)
        v.add(f"{col}2:{col}{n_rows + 1}")
    dv(f"=lists!$A$1:$A${len(intents)}", "D")
    dv(f"=lists!$B$1:$B${len(wf_ids)}", "E")
    dv(f"=lists!$C$1:$C${len(lines)}", "C")
    dv(yes_no, "G")
    dv(yes_no, "H")
    sh.freeze_panes = "B2"
    wb.active = wb.index(ws)
    wb.save(out / fname)
    print("wrote", out / fname, f"({len(wf_ids)} workflow ids)")


if __name__ == "__main__":
    main()
