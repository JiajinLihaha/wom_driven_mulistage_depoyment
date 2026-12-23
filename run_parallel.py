import subprocess
import os
import sys
import math
import numpy as np
from pathlib import Path
from run_adp_credit_scan import create_scan_batch

def calibrate_p_o(target_prob: float, tau_avg: float, p_mid: float,
                  beta1: float, beta2: float, beta3: float, delta: float) -> float:
    """基于目标初始选择概率反解竞争平台价格 p^o。

    竞争平台效用现在与本平台同构：V^o = β₁·p^o·τ + β₂·WOM^o + β₃·τ。
    在参考初始状态（WOM^a = WOM^o = 0, p = P_mid, τ = τ_avg）下，
    使本平台 MNL 选择概率恰好等于 target_prob，反解 p^o。

    公式推导（WOM=0 时 V^a、V^o 只差第一项）：
        V_a_ref = β₁·p_mid·τ + β₃·τ
        V_o_ref = β₁·p^o·τ  + β₃·τ
        P = exp(δ·V_a_ref) / (exp(δ·V_a_ref) + exp(δ·V_o_ref))
        => V_o_ref = V_a_ref + ln((1-P)/P) / δ
        => β₁·p^o·τ = β₁·p_mid·τ + ln((1-P)/P) / δ
        => p^o = p_mid + ln((1-P)/P) / (δ·β₁·τ_avg)

    因 β₁<0：目标概率 P 越低 → p^o 越低（竞争方越便宜）→ 竞争越激烈，符合直觉。

    Args:
        target_prob: 目标初始选择概率（0~1）
        tau_avg:     参考行程时间（τ 矩阵非对角线元素均值）
        p_mid:       本平台参考价格（P_MIN 与 P_MAX 的中间值）
        beta1~3:     MNL 效用函数参数
        delta:       Logit 尺度参数

    Returns:
        校准后的竞争平台价格 p^o
    """
    p_o = p_mid + math.log((1.0 - target_prob) / target_prob) / (delta * beta1 * tau_avg)
    return p_o


def main():
    # ==================== 加载数据计算参考行程时间 ====================
    # 添加当前目录到路径以导入 config
    script_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, script_dir)

    from config import BETA_1, BETA_2, BETA_3, DELTA, P_MIN, P_MAX

    # 加载 tau 矩阵计算平均行程时间
    data_path = os.path.join(script_dir, "data", "real_data.npz")
    if os.path.exists(data_path):
        data = np.load(data_path)
        tau = data["tau"]
    else:
        # 如果没有预生成数据，先生成
        from load_data import generate_data
        d = generate_data()
        tau = d["tau"]

    # 非对角线元素的平均行程时间
    mask = ~np.eye(tau.shape[0], dtype=bool)
    tau_avg = float(tau[mask].mean())
    p_mid = (P_MIN + P_MAX) / 2.0

    print(f"[校准参数] τ_avg={tau_avg:.2f}, P_mid={p_mid:.2f}")
    print(f"[校准参数] β₁={BETA_1}, β₂={BETA_2}, β₃={BETA_3}, δ={DELTA}")
                                                                                                                                                    
    # ==================== 直接指定竞争平台定价 p^o ====================
    # 以 p^o 定价本身作为场景标识（不再反解初始选择概率）。
    # p^o 越低 → 竞争方越便宜 → 竞争越激烈，我方初始份额越低。
    p_o_levels = [6.0, 8.0, 10.0, 12.0, 14.0]
    

    print("  [场景 p^o 定价与初始选择概率]")
    for p_o in p_o_levels:
        # 初始状态（WOM^a=WOM^o=0）下本平台 MNL 选择概率，仅供参考
        V_a_ref = BETA_1 * p_mid * tau_avg + BETA_2 * 0.0 + BETA_3 * tau_avg
        V_o_ref = BETA_1 * p_o * tau_avg + BETA_2 * 0.0 + BETA_3 * tau_avg
        P_check = math.exp(DELTA * V_a_ref) / (math.exp(DELTA * V_a_ref) + math.exp(DELTA * V_o_ref))
        print(f"    p^o={p_o:.1f}: 初始选择概率≈{P_check:.2%}")

    # 定义五种竞争环境的配置（按 p^o 定价标识）
    # 新批次隔离无息/阶段利润求和口径，保留所有历史场景。
    output_root = create_scan_batch(Path(script_dir) / "ParaTestResult/parallel_no_interest")
    scenarios = [
        {
            "name": f"p^o={p_o:.0f} 竞争场景",
            "P_O": f"{p_o:.6f}",
            "output_dir": str(output_root / f"po{p_o:.0f}"),
            "file_prefix": f"po{p_o:.0f}",
        }
        for p_o in p_o_levels
    ]

    # ==================== 分批并行执行 ====================
    # 每批最多同时运行的进程数，根据机器配置调整：
    MAX_PARALLEL = 3

    total = len(scenarios)
    batches = [scenarios[i:i + MAX_PARALLEL] for i in range(0, total, MAX_PARALLEL)]

    print(f"\n共 {total} 个场景，每批最多 {MAX_PARALLEL} 个并行，分 {len(batches)} 批运行...\n")

    for batch_idx, batch in enumerate(batches, start=1):
        print(f"{'='*60}")
        print(f"【第 {batch_idx}/{len(batches)} 批】启动 {len(batch)} 个场景...")
        print(f"{'='*60}")

        batch_processes = []

        for scenario in batch:
            print(f"  启动: {scenario['name']}")
            print(f"        P_O={scenario['P_O']},  输出目录={scenario['output_dir']}")

            # 复制当前环境变量，并更新为该场景专用的变量
            env = os.environ.copy()
            env["P_O"] = scenario["P_O"]
            env["ADP_OUTPUT_DIR"] = scenario["output_dir"]
            env["ADP_FILE_PREFIX"] = scenario["file_prefix"]

            # 将输出重定向到各个目录下的 log.txt 文件，方便查看运行进度
            os.makedirs(scenario["output_dir"], exist_ok=False)
            log_file_path = os.path.join(
                scenario["output_dir"],
                "run_stdout.log"
            )
            log_file = open(log_file_path, "x", encoding="utf-8")

            # 启动子进程执行 main.py
            p = subprocess.Popen(
                [sys.executable, "main.py"],
                cwd=script_dir,
                env=env,
                stdout=log_file,
                stderr=subprocess.STDOUT
            )
            batch_processes.append((p, scenario, log_file))

        # 等待本批所有进程结束后，再启动下一批
        print(f"\n  等待第 {batch_idx} 批全部完成...")
        for p, scenario, log_file in batch_processes:
            p.wait()
            log_file.close()
            status = "✓ 成功" if p.returncode == 0 else f"✗ 失败(返回码:{p.returncode})"
            print(f"  [{status}] {scenario['name']}  ->  {scenario['output_dir']}")

        print(f"  第 {batch_idx} 批完成！\n")

    print("=" * 60)
    print("所有批次并行计算全部完成！")
    print("=" * 60)

if __name__ == "__main__":
    main()
