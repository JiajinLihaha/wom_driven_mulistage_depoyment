"""
虚拟数据生成模块
================
生成模型所需的外部输入数据（行程时间、市场容量）
并以 .npz 格式保存/加载。
"""

import os
import numpy as np
from config import N_REGIONS, T_PERIODS


DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
DATA_PATH = os.path.join(DATA_DIR, "dummy_data.npz")


def generate_dummy_data(save_path: str = DATA_PATH, seed: int = 42) -> dict:
    """
    生成全部虚拟数据并保存为 .npz 文件。

    Returns:
        包含 tau, M 两个 numpy 数组的字典。
    """
    rng = np.random.default_rng(seed)

    # 行程时间矩阵 tau[i][j]
    tau = rng.integers(1, 4, size=(N_REGIONS, N_REGIONS))

    # 市场总容量 M[i][j][t]
    M = rng.integers(0, 151, size=(N_REGIONS, N_REGIONS, T_PERIODS))  ##2公里

    # 对角线 OD（i == j）置零：同区域无需求
    for i in range(N_REGIONS):
        tau[i, i] = 0
        M[i, i, :] = 0.0

    # 保存
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.savez(save_path, tau=tau, M=M)
    print(f"[数据] 虚拟数据已保存至 {save_path}")

    return {"tau": tau, "M": M} 


def load_data(path: str = DATA_PATH) -> dict:
    """加载已保存的数据文件。"""
    data = np.load(path)
    return {k: data[k] for k in data.files}   #这里的 data.files 的值就是 ['tau', 'M']


if __name__ == "__main__":
    generate_dummy_data()
