"""
真实数据加载模块
================
从 Excel 文件读取模型所需的外部输入数据（行程时间、市场容量）
并以 .npz 格式保存/加载。
"""

import os
import numpy as np
import pandas as pd
from config import N_REGIONS, T_PERIODS


DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
DATA_PATH = os.path.join(DATA_DIR, "real_data.npz")


def generate_data(save_path: str = DATA_PATH) -> dict:
    """
    读取真实数据文件（Consume.xlsx, Chengdu_OD_extend10.xlsx）
    提取对应 N_REGIONS 和 T_PERIODS 的子集，并保存为 .npz 文件。

    Returns:
        包含 tau, M 两个 numpy 数组的字典。
    """
    consume_file = os.path.join(DATA_DIR, "Consume.xlsx")
    od_file = os.path.join(DATA_DIR, "Chengdu_OD_scaled28.xlsx")
    
    # 1. 行程时间矩阵 tau[i][j]
    df_tau = pd.read_excel(consume_file, index_col=0)
    tau = df_tau.values[:N_REGIONS, :N_REGIONS].astype(int)

    # 2. 市场总容量 M[i][j][t]
    M = np.zeros((N_REGIONS, N_REGIONS, T_PERIODS))
    xl = pd.ExcelFile(od_file)
    for t in range(min(T_PERIODS, len(xl.sheet_names))):
        df_od = xl.parse(xl.sheet_names[t], header=None)
        M[:, :, t] = df_od.values[:N_REGIONS, :N_REGIONS]

    # 对角线 OD（i == j）置零：同区域无需求
    for i in range(N_REGIONS):
        tau[i, i] = 0
        M[i, i, :] = 0.0

    # 保存
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.savez(save_path, tau=tau, M=M)
    print(f"[数据] 真实数据已保存至 {save_path}")

    return {"tau": tau, "M": M} 


def load_data(path: str = DATA_PATH) -> dict:
    """加载已保存的数据文件。"""
    data = np.load(path)
    return {k: data[k] for k in data.files}


if __name__ == "__main__":
    generate_data()
