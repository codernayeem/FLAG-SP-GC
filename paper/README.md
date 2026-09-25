# Paper: FLAG 2027 system description

Two-page ICASSP 2027 Grand Challenge paper (plus one page of references).

## Template files (not in this repo)

`main.tex` uses `\usepackage{spconf}` and `\bibliographystyle{IEEEbib}`. Both files come from the
official ICASSP 2027 author kit and are not copied here:

- `spconf.sty`
- `IEEEbib.bst`

Where to get them: the "Paper Kit" (author kit) page of the ICASSP 2027 conference website, linked
from the call for papers. The exact URL is **unverified**: the 2027 site was not checked when this
folder was written. Earlier ICASSP editions ship the same two files in a LaTeX zip on their paper
kit page. Download the kit, then copy `spconf.sty` and `IEEEbib.bst` into this folder. Check the
Grand Challenge instructions for any change to the page limit or anonymity rules.

## Build

```bash
python -m flag.paper.tables          # regenerates tables/*.tex from ledger.csv and runs/
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Rules for the text

- Every number in the paper comes from `tables/*.tex`, which `flag.paper.tables` builds from
  `ledger.csv` (CodaBench results), `runs/*/summary.json` and `runs/*/cv.csv` (local CV) and
  `docs/ablations/*.md`. Do not type result numbers into `sections/*.tex`.
- Missing content is marked `\TBD{...}` and prints in red. Before submission,
  `grep -rn TBD paper/` must return nothing outside `main.tex` (the macro definition).
- Plain, specific writing. No em-dashes, no hype words.
- Encoders and datasets in the paper must match `docs/declarations.md`.

## Ablation stages

The ablation table has fixed rows: `baseline`, `encoders`, `external`, `gender`, `tier_a`, `fusion`.
Record each stage in `docs/ablations/<anything>.md` with key lines:

```
stage: encoders
sub_id: p007
run: 20261001T120000Z_ab12cd34
```

`sub_id` is the ledger row with the dev result; `run` is the run folder with the local CV.
