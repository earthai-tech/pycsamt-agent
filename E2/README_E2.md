# E2 — independent held-out benchmark (one external author + one blind second rater)

Answers R1-M2 ("independent annotators, agreement, N per metric, no tuning on test data").

## Roles
- **External author (A1):** a geophysicist who has not worked on pyCSAMT-Agent. Writes ~120 new
  requests and labels them in `kit/E2_author_workbook.xlsx`. Sees only that workbook
  (guidelines + frozen taxonomy). Does **not** see the assistant, its examples, tests, the 240
  development requests, or any model output, and does not discuss routing with developers.
- **Second rater (R2):** labels the frozen requests blind in `kit/E2_second_rater_workbook.xlsx`
  (generated at freeze time), without seeing A1's labels. If R2 is a co-author, the paper says so.
- **Coordinator:** sends files, runs the scripts, never edits requests or labels.

## Steps
1. Send `kit/E2_author_workbook.xlsx` to A1 (≈3–4 h of work). Record A1's expertise and any prior
   exposure to pyCSAMT in a private note (not in the repository).
2. When it comes back: `python e2_ingest.py --workbook <returned.xlsx> --author A1`.
   It validates every row, rejects exact duplicates of development requests, lists the 25 closest
   ones for manual overlap review (`frozen/overlap_review.csv`), freezes requests and labels with
   sha256 (`frozen/MANIFEST.json`) and writes the blind second-rater workbook.
3. Commit the freeze **before** any system is run on it.
4. Send `kit/E2_second_rater_workbook.xlsx` to R2; ingest with `e2_agreement.py` (Cohen's κ for
   intent, workflow family on actionable rows, execution_allowed; disagreements kept, then
   adjudicated with written reasons).
5. Only then run the router, the cross-check rule and E1 conditions on `frozen/requests.jsonl`.

## En bref (FR)
Une personne extérieure écrit et étiquette ~120 nouvelles requêtes dans le classeur ; elle ne voit
ni l'assistant ni nos données de développement. On fige (hash) avant tout essai. Une deuxième
personne étiquette à l'aveugle pour le κ. Aucun réglage du système n'est permis après le gel.
