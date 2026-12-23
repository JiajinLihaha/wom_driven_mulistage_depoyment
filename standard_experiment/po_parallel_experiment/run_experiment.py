"""Four 5000-wan ADP rival-price scenarios; Codex owns the scheduled launch."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from run_po_parallel_experiment import main
if __name__=='__main__':raise SystemExit(main())
