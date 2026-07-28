# AuNCs-AAE reproducibility package

This folder is organized from the revised manuscript folder `MM大修后` and treats the manuscript source data as the authoritative record.

## Contents

- `data/raw/`: copied canonical Excel workbooks used by the study.
- `data/processed/`: manuscript-ground-truth CSV/XLSX tables exported from the revised manuscript workflow.
- `data/intermediate/`: hash-checked computed outputs referenced by `source_manifest.csv`.
- `paper_figures/`: final manuscript figure PDFs for visual comparison.
- `src/auncs_aae/`: reusable Python package for data loading, fold-local AAE logic, metrics, plotting, and checks.
- `scripts/`: command-line entry points.
- `outputs/`: generated figures and tables after running the scripts.

## Quick start

```bash
python -m pip install -r requirements.txt
python scripts/run_all.py
```

The command above verifies the copied data, exports the manuscript tables, and regenerates PDF versions of the data-driven figures.

## Main commands

```bash
python scripts/check_manuscript_values.py
python scripts/export_tables.py
python scripts/reproduce_figures.py --fig all
python scripts/run_fold_local_aae.py --workbook data/raw/gold_data_loader改.xlsm --feature-sheet features_c --label-sheet labels --label-column class --augment 20000
```

The first three commands reproduce the submitted manuscript values from `data/processed`. The last command is an executable fold-local AAE protocol template for rerunning the augmentation experiment from a raw workbook.

The English-named workbooks in `data/raw/` are convenience copies for repository readers. `54 sets of Au NCs data.xlsm` is file-identical to the canonical 54-record workbook; `34 sets of Au25 data.xlsm` is content-identical to the canonical 34-record workbook but saved as `.xlsm`, so its file hash differs.

## Repository note

The experimental code and data are prepared for upload to `https://github.com/youziyue0603/AuNCs-AAE`.
