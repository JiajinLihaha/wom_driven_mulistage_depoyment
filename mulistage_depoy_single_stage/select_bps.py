"""
BPS 断点数量自动选择
====================
遍历不同断点数 M，计算分段线性逼近 ln(x) 的累积误差，
绘制"断点数 vs 误差"曲线，并用拐点法自动选择最优 M 值。

用法：
    python select_bps.py          # 运行并展示图像 + 推荐值
    python select_bps.py --apply  # 同时将推荐值写回 config.py
"""

from __future__ import annotations
import argparse
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import bps_points
0
# ---------- 参数 ----------
M_RANGE = range(3, 16)         # 待测试的断点数范围
KNEE_RATIO = 0.2               # 拐点阈值：相邻误差降幅 < 20% 时停止


def segment_error(px: list[float], py: list[float]) -> float:
    """计算相邻断点间的分段线性逼近累积误差（仅相邻段）。"""
    total = 0.0
    for k in range(len(px) - 1):
        dx = px[k + 1] - px[k]
        if abs(dx) < 1e-15:
            continue
        slope = (py[k + 1] - py[k]) / dx
        total += slope * (px[k + 1] + px[k]) - 1.0 - slope**2 * px[k + 1] * px[k]
    return abs(total)


def find_best_m(ms: list[int], errors: list[float]) -> int:
    """拐点法：误差相对降幅首次低于阈值时，取前一个 M。"""
    for i in range(1, len(errors)):
        if errors[i - 1] == 0:
            return ms[i - 1]
        ratio = (errors[i - 1] - errors[i]) / errors[i - 1]
        if ratio < KNEE_RATIO:
            return ms[i - 1]
    return ms[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true",
                        help="将推荐断点数写回 config.py")
    args = parser.parse_args()

    ms, errors = [], []
    for m in M_RANGE:
        px, py = bps_points(m)
        err = segment_error(px, py)
        ms.append(m)
        errors.append(err)
        print(f"  M={m:2d}  |  断点: {[f'{x:.2f}' for x in px]}  |  误差={err:.6f}")

    best_m = find_best_m(ms, errors)
    best_px, best_py = bps_points(best_m)
    print(f"\n>>> 推荐断点数 BPS_POINTS = {best_m}  "
          f"(阈值 KNEE_RATIO={KNEE_RATIO})\n")

    # ---------- 输出推荐断点坐标 ----------
    print(f"{'断点':>4s} | {'x (概率)':>10s} | {'y = ln(x)':>10s}")
    print("-" * 32)
    for k in range(len(best_px)):
        print(f"  {k:2d}  | {best_px[k]:10.2f} | {best_py[k]:10.2f}")
    print()

    # ---------- 绘图设置 ----------
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False

    # 图1：断点数 vs 误差曲线
    fig1, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(ms, errors, "o-", color="#2563eb", linewidth=2, markersize=6)
    ax1.axvline(best_m, color="#dc2626", linestyle="--", linewidth=1.5,
                label=f"推荐 M={best_m}")
    ax1.set_xlabel("断点数 M", fontsize=12)
    ax1.set_ylabel("累积逼近误差", fontsize=12)
    ax1.set_title("BPS 断点数量 vs ln(x) 分段线性逼近误差", fontsize=13)
    ax1.legend(fontsize=11)
    ax1.grid(alpha=0.3)
    fig1.tight_layout()
    path1 = "mulistage_depoy_single_stage/bps_error_curve.png"
    fig1.savefig(path1, dpi=150)
    print(f"[图像] 误差曲线已保存至 {path1}")

    # 图2：ln(x) 真实曲线 vs 分段线性逼近
    fig2, ax2 = plt.subplots(figsize=(8, 4.5))
    x_dense = np.linspace(best_px[0], 1.0, 500)
    ax2.plot(x_dense, np.log(x_dense), color="#2563eb", linewidth=2,
             label="ln(x) 真实曲线")
    ax2.plot(best_px, best_py, "o--", color="#dc2626", linewidth=1.8,
             markersize=7, label=f"分段线性逼近 (M={best_m})")
    ax2.scatter(best_px, best_py, color="#dc2626", zorder=5, s=50)
    ax2.set_xlabel("x (概率 P)", fontsize=12)
    ax2.set_ylabel("ln(x)", fontsize=12)
    ax2.set_title(f"ln(x) 分段线性逼近 — {best_m} 个最优断点", fontsize=13)
    ax2.legend(fontsize=11)
    ax2.grid(alpha=0.3)
    fig2.tight_layout()
    path2 = "mulistage_depoy_single_stage/bps_approx.png"
    fig2.savefig(path2, dpi=150)
    print(f"[图像] 逼近对比图已保存至 {path2}")


    # ---------- 写回 config.py ----------
    if args.apply:
        cfg_path = "config.py"
        with open(cfg_path, "r", encoding="utf-8") as f:
            text = f.read()
        new_text = re.sub(
            r"(BPS_POINTS\s*=\s*)\d+",
            rf"\g<1>{best_m}",
            text,
        )
        with open(cfg_path, "w", encoding="utf-8") as f:
            f.write(new_text)
        print(f"[配置] BPS_POINTS 已更新为 {best_m} (config.py)")


if __name__ == "__main__":
    main()
