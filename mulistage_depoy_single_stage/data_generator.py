"""
虚拟数据生成模块
================
生成模型所需的外部输入数据（行程时间、竞品效用、市场容量、初始渗透量），
并以 .npz 格式保存/加载。
"""

import os
import numpy as np
from config import N_REGIONS, T_PERIODS, N_STAGES


DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
DATA_PATH = os.path.join(DATA_DIR, "dummy_data.npz")


def generate_dummy_data(save_path: str = DATA_PATH, seed: int = 42) -> dict:
    """
    生成全部虚拟数据并保存为 .npz 文件。

    Returns:
        包含 tau, V_o, M, UN_init 四个 numpy 数组的字典。
    """
    rng = np.random.default_rng(seed)

    # --- 行程时间矩阵 tau[i][j]，单位：时段数（1~4） ---
    tau = rng.integers(1, 5, size=(N_REGIONS, N_REGIONS))
    np.fill_diagonal(tau, 0)

    # --- 竞品平台效用 V_o[i][j][t][Z]（外生参数） ---
    V_o = rng.uniform(-2.0, -0.5, size=(N_REGIONS, N_REGIONS, T_PERIODS, N_STAGES))

    # --- 市场总容量 M[i][j][t] ---
    M = rng.integers(5, 51, size=(N_REGIONS, N_REGIONS, T_PERIODS)).astype(float)

    # --- 初始用户渗透量 UN_init[i][j][t]（阶段 1） ---
    UN_init = rng.uniform(1, 15, size=(N_REGIONS, N_REGIONS, T_PERIODS))

    # 对角线 OD（i == j）置零：同区域无出行需求
    for i in range(N_REGIONS):
        tau[i, i] = 0
        V_o[i, i, :, :] = 0.0
        M[i, i, :] = 0.0
        UN_init[i, i, :] = 0.0

    # 保存
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.savez(save_path, tau=tau, V_o=V_o, M=M, UN_init=UN_init)
    print(f"[数据] 虚拟数据已保存至 {save_path}")

    return {"tau": tau, "V_o": V_o, "M": M, "UN_init": UN_init}


def load_data(path: str = DATA_PATH) -> dict:
    """加载已保存的数据文件。"""
    data = np.load(path)
    return {k: data[k] for k in data.files}


# 直接运行此文件可生成虚拟数据
if __name__ == "__main__":
    generate_dummy_data()
