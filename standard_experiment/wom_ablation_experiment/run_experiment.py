"""Click Run for four fresh WOM ablation scenarios, with at most two workers."""
from pathlib import Path
import runpy
import sys


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    runpy.run_path(str(root / "run_wom_ablation_experiment.py"), run_name="__main__")
