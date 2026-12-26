"""Locations shared by portable calculations and optional source generation."""
import os
from pathlib import Path
SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parents[1]
DATA = ROOT / "data/dual"
SCAN42 = ROOT / "PUL_scan42"
FROZEN_NPZ = ROOT / "data/replay/frozen_inputs.npz"
YOU = Path(os.environ.get("PUL_DATA_ROOT", ROOT))
BRAIN = Path(os.environ.get("PUL_STRUCTURE_ROOT", YOU / "structures"))
ST = Path(os.environ.get("PUL_STRUCTURE_OUTPUT", ROOT / "runs/STRUCTURAL_3D_POCKET_AUDIT"))
SCRATCH = Path(os.environ.get("PUL_RUN", ROOT / "runs/extensions"))
SCRATCH.mkdir(exist_ok=True, parents=True)
