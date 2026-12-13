# -*- coding: utf-8 -*-


# =============================================================================
# Docstring
# =============================================================================

"""
Test Runner
===========

Run the dreamstack.raster test suite: ``python bin/run_tests.py [pytest args]``.
"""


# =============================================================================
# Imports
# =============================================================================

# Import | Future
from __future__ import annotations

# Import | Standard Library
import os
import sys
from pathlib import Path

# Import | Libraries


# Import | Local Modules


# =============================================================================
# Main
# =============================================================================


def main() -> int:
    """
    Run pytest from the repository root with src/ on sys.path.

    pytest.ini's ``testpaths = tst`` picks the tests; extra CLI args pass
    through, e.g. ``python bin/run_tests.py -q -k palette``.
    """
    # Run from the repository root with src/ importable, wherever we're called.
    repo_root = Path(__file__).resolve().parent.parent
    os.chdir(repo_root)
    sys.path.insert(0, str(repo_root / "src"))  # makes `dreamstack.raster` importable

    try:
        import pytest  # type: ignore
    except ImportError:
        print(
            "pytest is not installed in the current environment.",
            file=sys.stderr,
        )
        return 1

    return int(pytest.main(sys.argv[1:]))


if __name__ == "__main__":
    raise SystemExit(main())
