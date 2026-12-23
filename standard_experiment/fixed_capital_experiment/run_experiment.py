"""Optional manual entry for the five independently solved fixed-fleet searches."""
from pathlib import Path
import runpy
import sys

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
runpy.run_path(str(root / "run_fixed_capital_experiment.py"), run_name="__main__")
