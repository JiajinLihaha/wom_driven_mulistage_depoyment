"""
诊断脚本：检查full_model.py运行中的关键数据
"""
import numpy as np
import pandas as pd
from data_reader import read_trip_time, read_market_potential
from genVARC import genVARC

# 参数设置（与full_model.py一致）
S = list(range(30))
Z = [1, 2, 3, 4]
T_time = list(range(64))

print("="*60)
print("模型诊断报告")
print("="*60)

# 1. 检查市场潜力数据
print("\n1. 检查市场潜力数据...")
try:
    M = read_market_potential(S, T_time)
    total_M = sum(M.values())
    non_zero_M = sum(1 for v in M.values() if v > 0)
    print(f"   ✓ 市场潜力数据读取成功")
    print(f"   - 总市场潜力: {total_M:,.0f}")
    print(f"   - 非零市场潜力数量: {non_zero_M}/{len(M)}")
    print(f"   - 平均市场潜力: {np.mean(list(M.values())):.2f}")
    print(f"   - 最大市场潜力: {np.max(list(M.values())):.2f}")
    print(f"   - 最小市场潜力: {np.min(list(M.values())):.2f}")
    
    if total_M == 0:
        print("   ⚠️ 警告：总市场潜力为0！")
    if non_zero_M == 0:
        print("   ⚠️ 警告：所有市场潜力都为0！")
except Exception as e:
    print(f"   ✗ 读取市场潜力数据失败: {e}")

# 2. 检查行程时间数据
print("\n2. 检查行程时间数据...")
try:
    trip_time = read_trip_time(S)
    avg_travel_time = np.mean(list(trip_time.values()))
    max_travel_time = np.max(list(trip_time.values()))
    print(f"   ✓ 行程时间数据读取成功")
    print(f"   - 平均行程时间: {avg_travel_time:.2f}")
    print(f"   - 最大行程时间: {max_travel_time:.2f}")
except Exception as e:
    print(f"   ✗ 读取行程时间数据失败: {e}")

# 3. 模拟第一阶段用户基数计算
print("\n3. 模拟第一阶段用户基数计算...")
try:
    from full_model import BDModel
    
    bd_model = BDModel(S, T_time, M, p=0.01, q=0.1)
    UN_prev = {}
    
    # 计算第一阶段用户基数
    UN_stage1 = {}
    total_delta_UN = 0
    for i in S:
        for j in S:
            if i != j:
                for t in T_time:
                    UN_prev_value = UN_prev.get((i, j, t, 0), 0)  # Z-1=0不存在，返回0
                    M_ijt = M.get((i, j, t), 1000)
                    
                    # 计算新增用户
                    if M_ijt > 0:
                        delta_UN = (bd_model.p + bd_model.q * UN_prev_value / M_ijt) * (M_ijt - UN_prev_value)
                    else:
                        delta_UN = 0
                    delta_UN = max(0, delta_UN)
                    total_delta_UN += delta_UN
                    
                    UN_new = UN_prev_value + delta_UN
                    UN_stage1[(i, j, t, 1)] = UN_new
    
    total_UN_stage1 = sum(UN_stage1.values())
    print(f"   ✓ 第一阶段用户基数计算完成")
    print(f"   - 第一阶段总用户基数: {total_UN_stage1:.2f}")
    print(f"   - 第一阶段新增用户总数: {total_delta_UN:.2f}")
    
    if total_UN_stage1 == 0:
        print("   ⚠️ 警告：第一阶段用户基数为0！这会导致需求为0")
    if total_delta_UN < 1:
        print("   ⚠️ 警告：第一阶段新增用户数过少（<1），可能是参数设置问题")
        
except Exception as e:
    print(f"   ✗ 用户基数计算失败: {e}")
    import traceback
    traceback.print_exc()

# 4. 模拟第一阶段需求计算
print("\n4. 模拟第一阶段需求计算...")
try:
    from full_model import DCModel
    
    dc_model = DCModel(S, T_time, trip_time, beta1=-0.01, beta2=1.0, delta=1.0, V_o_constant=0.3)
    
    # 使用第一阶段用户基数计算需求
    if 'UN_stage1' in locals() and total_UN_stage1 > 0:
        Price_init = {(i, j, t): 1.0 for i in S for j in S if i != j for t in T_time}
        WOM_T = 0  # 第一阶段口碑为0
        
        total_demand = 0
        total_probability = 0
        count = 0
        
        for i in S:
            for j in S:
                if i != j:
                    for t in T_time:
                        UN_ijt = UN_stage1.get((i, j, t, 1), 0)
                        Price_ijt = Price_init.get((i, j, t), 1.0)
                        
                        V_a = dc_model.compute_utility(Price_ijt, WOM_T, i, j, t, 1)
                        V_o = dc_model.V_o_constant
                        P = dc_model.compute_choice_probability(V_a, V_o)
                        D = dc_model.compute_demand(UN_ijt, P)
                        
                        total_demand += D
                        total_probability += P
                        count += 1
        
        avg_probability = total_probability / count if count > 0 else 0
        print(f"   ✓ 第一阶段需求计算完成")
        print(f"   - 第一阶段总需求: {total_demand:.0f}")
        print(f"   - 平均选择概率: {avg_probability:.4f}")
        
        if total_demand == 0:
            print("   ⚠️ 警告：第一阶段总需求为0！")
            print("   - 可能原因：")
            print("     1. 用户基数为0")
            print("     2. 选择概率过低（效用函数参数设置问题）")
            print("     3. 价格过高导致效用为负")
    else:
        print("   ⚠️ 跳过：用户基数为0，无法计算需求")
        
except Exception as e:
    print(f"   ✗ 需求计算失败: {e}")
    import traceback
    traceback.print_exc()

# 5. 检查效用函数参数
print("\n5. 检查效用函数参数...")
print(f"   - beta1 (价格系数): -0.1")
print(f"   - beta2 (口碑系数): 0.5")
print(f"   - V_o_constant (其他平台效用): 1.0")
print(f"   - delta (Logit敏感性): 1.0")
print(f"\n   示例计算（Price=1.0, TravelTime={avg_travel_time:.2f}, WOM=0）:")
V_a_example = -0.1 * 1.0 * avg_travel_time + 0.5 * 0
V_o_example = 1.0
P_example = np.exp(1.0 * V_a_example) / (np.exp(1.0 * V_a_example) + np.exp(1.0 * V_o_example))
print(f"   - V_a = {V_a_example:.4f}")
print(f"   - V_o = {V_o_example:.4f}")
print(f"   - P = {P_example:.4f}")
if V_a_example < V_o_example:
    print(f"   ⚠️ 警告：V_a < V_o，选择概率较低")
if P_example < 0.01:
    print(f"   ⚠️ 警告：选择概率过低（<1%），需求可能被向下取整为0")

print("\n" + "="*60)
print("诊断完成")
print("="*60)
