from __future__ import annotations

import shutil
from pathlib import Path

from ..config import OUTPUT_FIGURES_DIR, PAPER_FIGURES_DIR


STATIC_REFERENCE_FIGURES = [
    "graphical_abstract.pdf",
    "fig1.pdf",
    "fig2.pdf",
    "fig3.pdf",
    "figS2.pdf",
]


def copy_static_references() -> list[str]:
    OUTPUT_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for name in STATIC_REFERENCE_FIGURES:
        source = PAPER_FIGURES_DIR / name
        if not source.exists():
            continue
        target = OUTPUT_FIGURES_DIR / name.replace(".pdf", "_reference.pdf")
        shutil.copy2(source, target)
        copied.append(str(target))
    return copied
