"""临时测试脚本：运行四阶段贪心模式，验证价格离散化方案效果
使用与旧实验一致的 E_GIVE 参数进行公平对比"""
import sys
import os

# 强制无缓冲输出
sys.stdout.reconfigure(line_buffering=True)

# 临时覆盖配置以匹配旧实验条件
import config
config.ADP_ENABLED = False
config.N_STAGES = 6
# 使用与旧实验一致的资金注入参数
config.E_GIVE = [7500, 5000, 2500, 3000, 3000, 3000]

from data_generator import generate_dummy_data, load_data, DATA_PATH
from demand import DemandModel
from network import TSEN
from main import run_greedy

if not os.path.exists(DATA_PATH):
    generate_dummy_data()
data = load_data()
tsen = TSEN(data['tau'])
dm = DemandModel(data)
run_greedy(tsen, dm)
