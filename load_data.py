"""读取当前成都需求，或读取调用方已核验的独立实验输入。"""
import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
DATA_DIR = str(ROOT / "data")
DATA_PATH = str(ROOT / "data" / "real_data.npz")
CURRENT_DEMAND_SHA256 = "17bdefdb7caa00d2242821b66b9a483fa9ef7d7b3d22761cdf8452614dafdc44"
_REFERENCE_INPUT = ROOT / "standard_experiment" / "vfa_shared_20261203" / "input" / "real_data.npz"


def _verified_bytes(path):
    payload = Path(path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != CURRENT_DEMAND_SHA256:
        raise ValueError(f"需求数据与已核验的成都 280001 版本不一致: {path}")
    return payload


def verify_current_demand(path=DATA_PATH):
    """核对整份输入（含需求和行程时间）。"""
    _verified_bytes(path)
    return CURRENT_DEMAND_SHA256


def generate_data(save_path=DATA_PATH):
    """从已核验的主实验输入恢复，不使用旧需求表，也不覆盖来源未知的文件。"""
    dest = Path(save_path)
    if dest.exists():
        payload = _verified_bytes(dest)
    else:
        payload = _verified_bytes(_REFERENCE_INPUT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as stream:
            stream.write(payload)
    with np.load(BytesIO(payload), allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def load_data(path=DATA_PATH):
    """读取 npz。带有独立清单或微型数据的调用方可传入自己的路径。"""
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


if __name__ == "__main__":
    generate_data()
