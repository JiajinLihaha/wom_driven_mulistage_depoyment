"""在IDE中打开本文件，点击运行即可并行启动500/1000/1500万元ADP实验。"""
from pathlib import Path
import runpy


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    runpy.run_path(str(project_root / "run_capital_parallel_experiment.py"), run_name="__main__")
