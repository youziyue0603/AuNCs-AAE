from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from auncs_aae.config import OUTPUT_TABLES_DIR, ensure_output_dirs
from auncs_aae.data_io import load_workbook_xy
from auncs_aae.pipeline.aae import AAEConfig
from auncs_aae.pipeline.fold_local import evaluate_fold_local_aae


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a fold-local AAE cross-validation experiment from a raw workbook.")
    parser.add_argument("--workbook", required=True, help="Workbook path; relative paths are resolved under data/raw.")
    parser.add_argument("--feature-sheet", default="features_c")
    parser.add_argument("--label-sheet", default="labels")
    parser.add_argument("--label-column", default="class")
    parser.add_argument("--augment", type=int, default=0, help="Number of virtual training-fold samples per fold.")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.6)
    parser.add_argument("--membership-threshold", type=float, default=0.98)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    ensure_output_dirs()
    x, y = load_workbook_xy(args.workbook, args.feature_sheet, args.label_sheet, args.label_column)
    run = evaluate_fold_local_aae(
        x,
        y,
        augment=args.augment,
        random_state=args.seed,
        aae_config=AAEConfig(
            alpha=args.alpha,
            beta=args.beta,
            membership_threshold=args.membership_threshold,
            random_state=args.seed,
        ),
    )

    suffix = f"aae_{args.augment}" if args.augment else "no_augmentation"
    fold_path = OUTPUT_TABLES_DIR / f"fold_local_{suffix}_fold_metrics.csv"
    summary_path = OUTPUT_TABLES_DIR / f"fold_local_{suffix}_summary.csv"
    run.fold_metrics.to_csv(fold_path, index=False)
    run.summary.to_csv(summary_path, index=False)
    print(f"Wrote {fold_path}")
    print(f"Wrote {summary_path}")
    print(run.summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
