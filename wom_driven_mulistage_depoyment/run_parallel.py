import subprocess
import os
import sys
import math
import numpy as np

def calibrate_v_o(target_prob: float, tau_avg: float, p_mid: float,
                  beta1: float, beta2: float, beta3: float, delta: float) -> float:
    """基于目标选择概率反推其他平台效用值 V_O。

    在参考状态（WOM=0, p=P_mid, τ=τ_avg）下，使 MNL 选择概率恰好等于 target_prob。

    公式推导：
        P = exp(δ·V_a) / (exp(δ·V_a) + exp(δ·V_O))
        => V_O = V_a + ln((1-P)/P) / δ

    Args:
        target_prob: 目标选择概率（0~1）
        tau_avg:     参考行程时间（τ 矩阵非对角线元素均值）
        p_mid:       参考价格（P_MIN 与 P_MAX 的中间值）
        beta1~3:     MNL 效用函数参数
        delta:       Logit 尺度参数

    Returns:
        校准后的 V_O 值
    """
    # 参考状态下的本平台效用
    V_a_ref = beta1 * p_mid * tau_avg + beta2 * 0.0 + beta3 * tau_avg
    # 反推 V_O
    v_o = V_a_ref + math.log((1.0 - target_prob) / target_prob) / delta
    return v_o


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
        from data_generator import generate_data
        d = generate_data()
        tau = d["tau"]

    # 非对角线元素的平均行程时间
    mask = ~np.eye(tau.shape[0], dtype=bool)
    tau_avg = float(tau[mask].mean())
    p_mid = (P_MIN + P_MAX) / 2.0

    print(f"[校准参数] τ_avg={tau_avg:.2f}, P_mid={p_mid:.2f}")
    print(f"[校准参数] β₁={BETA_1}, β₂={BETA_2}, β₃={BETA_3}, δ={DELTA}")
                                                                                                                                                    
    # ==================== 基于目标选择概率校准 V_O ====================
    # 目标选择概率：在参考价格 P_mid、WOM=0 时的选择概率
    target_probs = {                                              
        "强竞争": 0.10,   # 10% —— 市场被强势竞争者主导                                                   
        "普通竞争": 0.25, # 30% —— 竞争较为激烈
        "弱竞争": 0.50,   # 50% —— 我方有显著优势
    }                 
                                           
    calibrated = {}                                                                                                                                                                                                                                                       
    for name, prob in target_probs.items():
        v_o = calibrate_v_o(prob, tau_avg, p_mid, BETA_1,BETA_2, BETA_3, DELTA)
        calibrated[name] = v_o
        # 验证：反算选择概率
        V_a_ref = BETA_1 * p_mid * tau_avg + BETA_2 * 0.0 + BETA_3 * tau_avg
        P_check = math.exp(DELTA * V_a_ref) / (math.exp(DELTA * V_a_ref) + math.exp(DELTA * v_o))
        print(f"  {name}: V_O={v_o:.4f}, 验证选择概率={P_check:.2%}")                                                                              

    # 定义三种竞争环境的配置
    scenarios = [                                                               
        {                                          
            "name": "强竞争 (Strong Competition)",
            "V_O": f"{calibrated['强竞争']:.6f}",
            "output_dir": "adp_results_strong_competition",
            "file_prefix": "strong"
        },
        {
            "name": "普通竞争 (Normal Competition)",
            "V_O": f"{calibrated['普通竞争']:.6f}",
            "output_dir": "adp_results_normal_competition",
            "file_prefix": "normal"
        },
        {
            "name": "弱竞争 (Weak Competition)",
            "V_O": f"{calibrated['弱竞争']:.6f}",
            "output_dir": "adp_results_weak_competition",
            "file_prefix": "weak"
        }
    ]

    processes = []

    print("\n开始并行运行不同竞争环境的 ADP 训练...")

    # 启动所有子进程
    for scenario in scenarios:
        print(f"启动场景: {scenario['name']}, V_O={scenario['V_O']}, 输出目录={scenario['output_dir']}")

        # 复制当前环境变量，并更新为该场景专用的变量
        env = os.environ.copy()
        env["V_O"] = scenario["V_O"]
        env["ADP_OUTPUT_DIR"] = scenario["output_dir"]
        env["ADP_FILE_PREFIX"] = scenario["file_prefix"]

        # 将输出重定向到各个目录下的 log.txt 文件中，方便查看运行进度
        os.makedirs(scenario["output_dir"], exist_ok=True)
        log_file_path = os.path.join(scenario["output_dir"], f"{scenario['file_prefix']}_console_output.log")

        log_file = open(log_file_path, "w", encoding="utf-8")

        # 启动子进程执行 main.py
        p = subprocess.Popen(
            [sys.executable, "main.py"],
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT
        )

        processes.append((p, scenario, log_file))

    # 等待所有进程结束
    for p, scenario, log_file in processes:
        p.wait()
        log_file.close()
        print(f"场景 {scenario['name']} 运行结束 (返回码: {p.returncode})。")
        print(f"  -> 结果保存在: {scenario['output_dir']}")

    print("所有并行计算完成！")

if __name__ == "__main__":
    main()
