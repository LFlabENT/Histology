"""Input and output locations for validation of the derived spatial indices."""

import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.getenv("HISTOLOGY_STUDY_ROOT", str(REPO))).resolve()
T = ROOT / "results" / "tables"
N = ROOT / "results" / "validation"
FIG = ROOT / "results" / "frontiers" / "figures"
SENSITIVITY = ROOT / "results" / "sensitivity"
sys.path.insert(0, str(REPO / "src"))
