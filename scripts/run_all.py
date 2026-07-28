from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from auncs_aae.checks import run_all_checks
from auncs_aae.config import ensure_output_dirs
from auncs_aae.figures.fig4 import reproduce_fig4
from auncs_aae.figures.fig5 import reproduce_fig5
from auncs_aae.figures.fig6 import reproduce_fig6
from auncs_aae.figures.fig7 import reproduce_fig7
from auncs_aae.figures.fig8 import reproduce_fig8
from auncs_aae.figures.fig9 import reproduce_fig9
from auncs_aae.figures.si_figures import reproduce_all_si_figures
from auncs_aae.figures.static_manifest import copy_static_references
from auncs_aae.tables import export_all_tables


def main() -> int:
    ensure_output_dirs()

    checks = run_all_checks()
    failed = checks[~checks["passed"]]
    print(checks.to_string(index=False))
    if not failed.empty:
        print("\nStop: manuscript/data checks failed.")
        return 1

    table_outputs = export_all_tables()
    figure_outputs = []
    figure_outputs.extend(copy_static_references())
    figure_outputs.extend([reproduce_fig4(), reproduce_fig5(), reproduce_fig6(), reproduce_fig7(), reproduce_fig8(), reproduce_fig9()])
    figure_outputs.extend(reproduce_all_si_figures())

    print(f"\nExported {len(table_outputs)} table files.")
    print(f"Generated/copied {len(figure_outputs)} figure PDFs.")
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
