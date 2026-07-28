from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from auncs_aae.config import ensure_output_dirs
from auncs_aae.figures.fig4 import reproduce_fig4
from auncs_aae.figures.fig5 import reproduce_fig5
from auncs_aae.figures.fig6 import reproduce_fig6
from auncs_aae.figures.fig7 import reproduce_fig7
from auncs_aae.figures.fig8 import reproduce_fig8
from auncs_aae.figures.fig9 import reproduce_fig9
from auncs_aae.figures.si_figures import (
    reproduce_all_si_figures,
    reproduce_figS1,
    reproduce_figS3,
    reproduce_figS4,
    reproduce_figS5,
    reproduce_figS6,
    reproduce_figS7,
    reproduce_figS8,
    reproduce_figS9,
)
from auncs_aae.figures.static_manifest import copy_static_references


FIGURE_FUNCTIONS = {
    "fig4": reproduce_fig4,
    "fig5": reproduce_fig5,
    "fig6": reproduce_fig6,
    "fig7": reproduce_fig7,
    "fig8": reproduce_fig8,
    "fig9": reproduce_fig9,
    "figS1": reproduce_figS1,
    "figS3": reproduce_figS3,
    "figS4": reproduce_figS4,
    "figS5": reproduce_figS5,
    "figS6": reproduce_figS6,
    "figS7": reproduce_figS7,
    "figS8": reproduce_figS8,
    "figS9": reproduce_figS9,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce data-driven manuscript figures.")
    parser.add_argument(
        "--fig",
        default="all",
        choices=["all", "main", "si", "static", *FIGURE_FUNCTIONS.keys()],
        help="Figure set to reproduce.",
    )
    args = parser.parse_args(argv)

    ensure_output_dirs()
    outputs: list[str] = []
    if args.fig == "all":
        outputs.extend(copy_static_references())
        outputs.extend([reproduce_fig4(), reproduce_fig5(), reproduce_fig6(), reproduce_fig7(), reproduce_fig8(), reproduce_fig9()])
        outputs.extend(reproduce_all_si_figures())
    elif args.fig == "main":
        outputs.extend(copy_static_references())
        outputs.extend([reproduce_fig4(), reproduce_fig5(), reproduce_fig6(), reproduce_fig7(), reproduce_fig8(), reproduce_fig9()])
    elif args.fig == "si":
        outputs.extend(copy_static_references())
        outputs.extend(reproduce_all_si_figures())
    elif args.fig == "static":
        outputs.extend(copy_static_references())
    else:
        outputs.append(FIGURE_FUNCTIONS[args.fig]())

    print("Generated/copied figures:")
    for path in outputs:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
