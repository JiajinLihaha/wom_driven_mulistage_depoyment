import os
import config
from data_generator import generate_dummy_data, load_data, DATA_PATH
from network import TSEN
from demand import DemandModel
from adp_trainer import ADPTrainer

def run_experiment(init_type="greedy"):
    # 强制覆盖训练阶段配置为2次medium迭代
    config.TRAINING_PHASES = [
        {"label": "medium", "n_iter": 2, "time_limit": 1200, "bps": 5, "mip_gap": 0.01},
    ]

    print(f"==================================================")
    print(f"Running Experiment with {init_type} initialization")
    print(f"==================================================")

    # 准备数据
    if not os.path.exists(DATA_PATH):
        generate_dummy_data()
    data = load_data()

    tsen = TSEN(data["tau"])
    dm = DemandModel(data)

    output_dir = f"adp_results_{init_type}_init"
    trainer = ADPTrainer(tsen, dm, output_dir=output_dir)

    if init_type == "greedy":
        trainer.greedy_init()
    elif init_type == "zero":
        trainer._zero_init()
        # 为了兼容性，构造空的 greedy_records 避免后续 evaluate 打印时报错
        trainer.greedy_records = None
    else:
        raise ValueError("Unknown init_type")

    trainer.train()
    trainer.evaluate()
    trainer.save_results()
    
    print(f"\nExperiment {init_type} finished. Results saved to {output_dir}\n")

def main():
    # 实验1: 贪心初始化
    run_experiment(init_type="greedy")
    
    # 实验2: 0斜率初始化
    run_experiment(init_type="zero")

if __name__ == "__main__":
    main()
