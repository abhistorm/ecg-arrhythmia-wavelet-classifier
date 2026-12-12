"""Pytest bootstrap: make the project package importable.

The tests are written with ``unittest.TestCase`` so they run under
both pytest (``python3 -m pytest tests -q``) and the standard
library runner (``python3 -m unittest discover -s tests``) when
pytest is not installed.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
