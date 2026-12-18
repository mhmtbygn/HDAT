# Held-out plug-in check (S15, S16)

S15 and S16 are designs constructed for this check; they are not published schemes. They live in
`plugins/heldout_designs.py`, with their transcribed facts in `plugins/heldout_designs.facts.json`.
Their expected HDC, LC and GDC verdicts were written to `plugins/EXPECTED.json` before any experiment
was run on them.

Order of work:
1. `code_freeze_before.json`: hashes of `hdat/` and the three experiment scripts, taken before the plug-ins were written.
2. Plug-ins and expected verdicts written; E1, E4, E5 and E10 run into this folder (`HDAT_WORKDIR=heldout`).
3. Issuing the certificates exposed one generic defect: `hdat/evidence.py` raised an error when a bound file
   named in the facts was absent from an output root. The fix names no scheme. `code_freeze.json` was taken after it.
4. `python experiments/heldout_audit.py` checks the code against `code_freeze.json`, issues the certificates
   with the same engine and knowledge base, and writes `heldout_report.json` (6 of 6 expected verdicts matched).
   The record of that freeze is kept as `code_freeze_first_run.json`.
5. After a later revision of the knowledge base (a premise for key spaces claimed without a size, reworded
   explanations, a numerical-agreement fact), `code_freeze.json` was taken again and the full held-out audit
   was re-run with it. No premise of HDC, LC or GDC changed, and 6 of 6 expected verdicts were again matched.

The plug-ins are not part of the 14 audited schemes or their 126 certificates.
