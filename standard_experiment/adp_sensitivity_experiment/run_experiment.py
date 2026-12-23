"""Run the approved ten-case ADP sensitivity experiment from the project root."""
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
if __name__ == '__main__':
    runpy.run_path(str(ROOT / 'run_adp_sensitivity_experiment.py'), run_name='__main__')
