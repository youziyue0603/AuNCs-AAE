from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from auncs_aae.checks import run_all_checks


def main() -> int:
    checks = run_all_checks()
    print(checks.to_string(index=False))
    failed = checks[~checks["passed"]]
    if not failed.empty:
        print("\nFAILED checks:")
        print(failed.to_string(index=False))
        return 1
    print(f"\nAll {len(checks)} manuscript/data checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
