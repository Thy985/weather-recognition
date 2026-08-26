# Paper Outline (Manuscript in preparation)

> Status: **experimental study complete, manuscript in preparation.** Do not cite as published work.
> Draft prose lives in [`paper.md`](paper.md) (8 sections) + [`sections/`](sections/); this outline is the writing plan.

## Target contribution statement

An evidence-traced case study of model selection under hidden-test distribution shift in a
small-sample image classification competition: what transferred, what inverted, and how an
auditable claim→source system changes experimental practice.

## Section plan ↔ existing assets

| # | Section | Source asset | Status |
| - | ------- | ------------ | ------ |
| 1 | Introduction & problem framing (Local vs hidden judge) | paper.md §1 · research_map §0–1 | drafted |
| 2 | Related work (distribution shift, negative results publishing) | — | **to write** |
| 3 | Setup: data, constraints, baseline discipline | paper.md §2–3 · reproducibility/ | drafted |
| 4 | The reversal catalog (256px / N4 / RN18 / blend weight) | ledger §A–C · platform_gap hub | drafted |
| 5 | Quantified complementarity (Q=0.956; disagreement ranking) | analysis/ensemble/ensemble_complementarity.md | drafted |
| 6 | Error floor (8 consensus errors, careful wording) | oracle json · confusion_patterns | drafted |
| 7 | Methodology: epistemic labels, provenance chain, freeze audit | ledger · retrospective Part6–7 | to formalize |
| 8 | Limitations & future work | conclusions "仍未知" · future_work | drafted |

## Assets

- Tables: [`tables.md`](tables.md) (incl. negative-evidence table with costs)
- Figures: generate via `python paper/generate_figures.py`; target dir `paper/figures/`
- References: collect into `references.bib` (**not started**)
- Numbers rule: every figure/table value must resolve to an `evidence_ledger.md` row.
