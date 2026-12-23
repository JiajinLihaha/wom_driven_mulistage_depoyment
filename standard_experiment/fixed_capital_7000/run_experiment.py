"""7000-wan fixed-fleet single scenario; historical five scenarios stay untouched."""
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from run_fixed_capital_experiment import main

if __name__ == '__main__':
    if '--resume-batch' not in sys.argv and '--scenario-worker' not in sys.argv and '--license-probe' not in sys.argv:
        sys.argv[1:1] = ['--credit-limit', '70000000', '--max-parallel', '1',
                         '--output-root', str(Path(__file__).resolve().parent)]
    raise SystemExit(main())
