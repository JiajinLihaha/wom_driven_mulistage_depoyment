from gurobipy import GRB
import gurobipy as gp
import numpy as np
import pandas as pd
from genVARC import genVARC
import math
import time

"""
完整数学模型实现
包含：DC模型（需求选择）、BD模型（行为动力学）、TSEN模型（时空能量网络优化）
"""


def read_trip_time(S):
    """
    读取节点之间的行程时间消耗数据
    
    参数:
        S: 节点集合（区域索引列表）
    
    返回:
        trip_time: 行程时间字典 {(i, j): time}
    """
    data = pd.read_excel('Consume.xlsx')
    trip_time = {}
    
    # 提取对应区域的数据
    data_ = data.iloc[S[0]:S[-1]+1, S[0]+1:S[-1]+2]
    
    # 遍历DataFrame，将每个值赋给字典
    for i in S:
        for j in S:
            trip_time[(i, j)] = data_.iloc[i-S[0], j-S[0]]
    
    return trip_time


def read_market_potential(S, T):
    """
    读取初始市场潜力数据（从ODT_ub.xlsx）
    不同时间间隔对应不同的sheet表，每个sheet包含不同节点之间的需求量
    
    参数:
        S: 节点集合（区域索引列表）
        T: 时间集合
    
    返回:
        M: 市场潜力字典 {(i, j, t): market_potential}
            其中 i, j 是区域索引，t 是时间索引
    """
    M = {}
    
    # 遍历每个时间间隔（每个sheet表）
    for t in T:
        # 读取对应时间间隔的sheet表（sheet名称格式为字符串数字，如'0', '1', '2'等）
        od_data = pd.read_excel('ODT_ub.xlsx', sheet_name='{}'.format(t), header=None)
        
        # 提取对应区域的数据
        # 尝试两种切片方式：1) 假设第一列是索引列（从S[0]+1开始）；2) 直接从S[0]开始
        od_data_ = od_data.iloc[S[0]:S[-1]+1, S[0]+1:S[-1]+2]
        
        # 检查提取的数据维度是否匹配
        if od_data_.shape[0] != len(S) or od_data_.shape[1] != len(S):
            # 如果维度不匹配，尝试从S[0]开始切片（假设第一列不是索引列）
            od_data_ = od_data.iloc[S[0]:S[-1]+1, S[0]:S[-1]+1]
        
        # 再次检查维度
        if od_data_.shape[0] != len(S) or od_data_.shape[1] != len(S):
            raise ValueError(
                f"数据维度不匹配：期望 {len(S)}x{len(S)}，实际 {od_data_.shape[0]}x{od_data_.shape[1]}。\n"
                f"Excel文件 'ODT_ub.xlsx' 的sheet '{t}' 形状为 {od_data.shape}。\n"
                f"请检查：1) Excel文件是否有足够的数据行和列；2) 区域数S是否正确（当前为{len(S)}个区域）"
            )
        
        od_data_.index = S
        od_data_.columns = S
        
        # 将数据存入字典（排除自己到自己的情况）
        for i in S:
            for j in S:
                if i != j:
                    M[(i, j, t)] = od_data_.at[i, j]
    
    return M

class DCModel:
    """DC模型：需求选择模型（Demand Choice Model）"""
    
    def __init__(self, S, T, trip_time, beta1=1.0, beta2=1.0, delta=1.0, V_o_constant=1.0):
        """
        初始化DC模型
        :param S: 区域集合
        :param T: 时间集合
        :param trip_time: 行程时间字典
        :param beta1: 价格系数
        :param beta2: 口碑系数
        :param delta: Logit模型敏感性参数
        :param V_o_constant: 其他平台的效用常数
        """
        self.S = S
        self.T = T
        self.trip_time = trip_time
        self.beta1 = beta1
        self.beta2 = beta2
        self.delta = delta
        self.V_o_constant = V_o_constant
        self.WOM = {}  # 口碑字典 {Z: WOM_value}
        
    def compute_utility(self, Price, WOM_Z, i, j, t, Z):
        """
        计算我们平台的效用
        V^a_{i,j,t,Z} = β₁ × Price^a_{i,j,t,Z} × TravelTime_{i,j} + β₂ × WOM^a_Z
        """
        return self.beta1 * Price * self.trip_time[i, j] + self.beta2 * WOM_Z
    
    def compute_choice_probability(self, V_a, V_o):
        """
        计算选择概率（Logit模型）
        P_{i,j,t,Z} = e^(δ×V^a) / (e^(δ×V^a) + e^(δ×V^o))
        """
        exp_V_a = math.exp(self.delta * V_a)
        exp_V_o = math.exp(self.delta * V_o)
        return exp_V_a / (exp_V_a + exp_V_o)
    
    def compute_demand(self, UN, P):
        """
        计算实际需求
        D_{i,j,t,Z} = ⌊UN_{i,j,t,Z} × P_{i,j,t,Z}⌋
        """
        return math.floor(UN * P)
    
    def update_WOM(self, Z, lambda1, lambda2, x_M_prev, D_prev):
        """
        更新口碑
        WOM^a_Z = λ₁ × Σ_{Z-1} x^M - λ₂ × Σ_{Z-1} (D - x^M)
        """
        satisfied_sum = sum(x_M_prev.values()) if isinstance(x_M_prev, dict) else x_M_prev
        unsatisfied_sum = sum((D_prev[k] - x_M_prev[k]) for k in D_prev.keys() if k in x_M_prev)
        
        WOM_Z = lambda1 * satisfied_sum - lambda2 * unsatisfied_sum
        self.WOM[Z] = WOM_Z
        return WOM_Z


class BDModel:
    """BD模型：行为动力学模型（Behavioral Dynamics Model）"""
    
    def __init__(self, S, T, M, p=0.01, q=0.1):
        """
        初始化BD模型
        :param S: 区域集合
        :param T: 时间集合
        :param M: 市场潜力字典 {(i,j,t): market_size}
        :param p: 基础创新系数（外部影响）
        :param q: 改进创新系数（内部影响，口碑传播）
        """
        self.S = S
        self.T = T
        self.M = M
        self.p = p
        self.q = q
        self.UN = {}  # 用户基数字典 {(i,j,t,Z): user_base}
        
    def compute_new_users(self, UN_prev, i, j, t, Z):
        """
        计算新增用户数量（Bass扩散模型）
        ΔUN_{i,j,t,Z} = (p + q × UN_{i,j,t,Z-1}) × (M_{i,j,t} - UN_{i,j,t,Z-1})
        """
        M_ijt = self.M.get((i, j, t), 1000)  # 默认市场潜力
        UN_prev_value = UN_prev.get((i, j, t, Z-1), 0)
        
        delta_UN = (self.p + self.q * UN_prev_value) * (M_ijt - UN_prev_value)
        return max(0, delta_UN)  # 确保非负
    
    def update_user_base(self, UN_prev, i, j, t, Z):
        """
        更新用户基数
        UN_{i,j,t,Z} = UN_{i,j,t,Z-1} + ΔUN_{i,j,t,Z}
        """
        UN_prev_value = UN_prev.get((i, j, t, Z-1), 0)
        delta_UN = self.compute_new_users(UN_prev, i, j, t, Z)
        UN_new = UN_prev_value + delta_UN
        
        self.UN[(i, j, t, Z)] = UN_new
        return UN_new


class TSENModel:
    """TSEN模型：时空网络优化模型（无电量维度、无充电弧）"""
    
    def __init__(self, S, T, varc, trip_time, c_a=0.4, c_v=10000, 
                 P_min=0.1, P_max=2.0, E_give=100000):
        """
        初始化TSEN模型
        :param S: 区域集合
        :param T: 时间集合（阶段内的时间）
        :param varc: 弧集合（由 genVARC 生成，包含 A_arc_SOURCE / A_arc_SINK / arc_S / arc_R / arc_I）
        :param trip_time: 行程时间字典
        :param c_a: 车辆单位时间的移动成本
        :param c_v: 部署一辆AV车的成本
        :param P_min: 最低出行时间单价
        :param P_max: 最高出行时间单价
        :param E_give: 每阶段新投入的资金
        """
        self.S = S
        self.T = T
        self.varc = varc
        self.trip_time = trip_time
        self.c_a = c_a
        self.c_v = c_v
        self.P_min = P_min
        self.P_max = P_max
        self.E_give = E_give
        self.model = None
        
    def build_model(self, D, F_prev=0, E_prev=0, z=1):
        """
        构建TSEN优化模型
        :param D: 需求字典 {(i,j,t): demand}
        :param F_prev: 上一阶段的车队规模
        :param E_prev: 上一阶段的利润
        :param z: 当前部署阶段编号
        """
        model = gp.Model(f'TSEN_Stage_{z}')
        
        # 决策变量
        # 价格变量（每个OD对每个时间）
        Price = model.addVars(
            [(i, j, t) for i in self.S for j in self.S if i != j for t in self.T],
            lb=self.P_min, ub=self.P_max, vtype=GRB.CONTINUOUS, name='Price'
        )
        
        # 服务弧流量（自动驾驶车辆）
        x_M_A = model.addVars(
            self.varc['arc_S']['A'],
            lb=0, vtype=GRB.CONTINUOUS, name='x_M_A'
        )
        
        # 调度/充电弧流量（自动驾驶车辆）
        x_R_A = model.addVars(
            self.varc['arc_R']['A'],
            lb=0, vtype=GRB.CONTINUOUS, name='x_R_A'
        )
        
        # 等待弧流量（自动驾驶车辆）
        x_I_A = model.addVars(
            self.varc['arc_I']['A'],
            lb=0, vtype=GRB.CONTINUOUS, name='x_I_A'
        )
        
        # 源弧和汇弧
        x_SC = model.addVars(
            self.varc['A_arc_SOURCE'],
            lb=0, vtype=GRB.CONTINUOUS, name='x_SC'
        )
        
        x_SK = model.addVars(
            self.varc['A_arc_SINK'],
            lb=0, vtype=GRB.CONTINUOUS, name='x_SK'
        )
        
        # 车队规模变量
        F_T = model.addVar(lb=0, vtype=GRB.INTEGER, name='F_T')
        
        # 约束1：车队规模约束（源弧总量 = 车队规模）
        source_arcs = [(len(self.S), 0, i, 1) for i in self.S]
        model.addConstr(
            gp.quicksum(x_SC[arc] for arc in source_arcs if arc in x_SC) == F_T,
            name='fleet_size'
        )
        
        # 约束2：车队规模变化约束
        if z > 1:
            delta_F_max = (E_prev + self.E_give) / self.c_v
            model.addConstr(F_T - F_prev <= delta_F_max, name='fleet_change')
        
        # 约束3：需求满足约束
        for i in self.S:
            for j in self.S:
                if i != j:
                    for t in self.T:
                        demand_key = (i, j, t)
                        if demand_key in D:
                            service_sum = x_M_A.sum(i, t, j, '*')
                            model.addConstr(service_sum <= D[demand_key], name=f'demand_{i}_{j}_{t}')
        
        # 约束4：流量平衡约束（节点 (i,t) 的流入 = 流出）
        a_y_ARC = [x_SC, x_SK, x_M_A, x_R_A, x_I_A]
        model.addConstrs(
            gp.quicksum(y_arc.sum('*', '*', i, t) for y_arc in a_y_ARC) -
            gp.quicksum(y_arc.sum(i, t, '*', '*') for y_arc in a_y_ARC) == 0
            for i in self.S for t in self.T 
        )
        
        # 约束5：车队平衡约束（源汇平衡）
        for i in self.S:
            source_arc = (len(self.S), 0, i, 1)
            sink_arc = (i, len(self.T)-1, len(self.S)+1, len(self.T))
            if source_arc in x_SC and sink_arc in x_SK:
                model.addConstr(
                    x_SC[source_arc] - x_SK[sink_arc] == 0,
                    name=f'fleet_balance_{i}'
                )
        
        # 目标函数：最大化利润
        # E_T = Σ Price × TravelTime × x^M - Σ c_a × (x^R + x^M) - c_v × F_T
        # 注意：Price × x_M 是非线性项，需要Gurobi的非线性求解能力
        revenue = gp.quicksum(
            Price[i, j, t] * self.trip_time[i, j] * x_M_A[i, t, j, t_]
            for i, t, j, t_ in self.varc['arc_S']['A']
            if (i, j, t) in Price
        )
        
        operational_cost = gp.quicksum(
            self.c_a * x_R_A[i, t, j, t_]
            for i, t, j, t_ in self.varc['arc_R']['A']
        ) + gp.quicksum(
            self.c_a * x_M_A[i, t, j, t_]
            for i, t, j, t_ in self.varc['arc_S']['A']
        )
        
        fixed_cost = self.c_v * F_T
        
        profit = revenue - operational_cost - fixed_cost
        
        model.setObjective(profit, GRB.MAXIMIZE)
        
        self.model = model
        self.Price = Price
        self.x_M_A = x_M_A
        self.x_R_A = x_R_A
        self.x_I_A = x_I_A
        self.x_SC = x_SC
        self.x_SK = x_SK
        self.F_T = F_T
        
        return model
    
    def solve(self):
        """求解模型"""
        if self.model is None:
            raise ValueError("模型尚未构建，请先调用build_model")
        
        self.model.setParam('OutputFlag', 1)
        self.model.setParam('NonConvex', 2)  # 允许非线性
        self.model.optimize()
        
        if self.model.status == GRB.OPTIMAL:
            return {
                'status': 'optimal',
                'profit': self.model.ObjVal,
                'F_T': self.F_T.X,
                'Price': {k: self.Price[k].X for k in self.Price},
                'x_M': {k: self.x_M_A[k].X for k in self.x_M_A}
            }
        else:
            return {'status': 'not_optimal', 'status_code': self.model.status}


def solve_full_model(S, Z, T_time, num_iterations=10):
    """
    求解完整的多阶段模型
    
    :param S: 区域集合
    :param Z: 部署阶段集合 [1, 2, 3, 4]
    :param T_time: 每个阶段内的时间集合
    :param num_iterations: 每个阶段内的迭代次数（用于DC和BD模型的迭代）
    """
    start_time = time.time()
    
    # 读取基础数据
    print("读取行程时间数据...")
    trip_time = read_trip_time(S)  # 读取节点之间的行程时间消耗
    varc = genVARC(trip_time, S, T_time, safe=2, time_interval=15)
    
    # 读取市场潜力数据
    print("读取市场潜力数据...")
    M = read_market_potential(S, T_time)  # 从ODT_ub.xlsx读取初始市场潜力
    
    # 初始化模型
    dc_model = DCModel(S, T_time, trip_time, beta1=-0.1, beta2=0.5, delta=1.0, V_o_constant=1.0)
    bd_model = BDModel(S, T_time, M, p=0.01, q=0.1)
    
    tsen_model = TSENModel(S, T_time, varc, trip_time, c_a=0.4, c_v=10000, 
                           P_min=0.1, P_max=2.0, E_give=100000)
    
    # 存储结果
    results = {}
    F_prev = 0
    E_prev = 0
    UN_prev = {}
    x_M_prev = {}  # 上一阶段的服务量 {(i,j,t): service_amount}
    D_prev = {}  # 上一阶段的需求 {(i,j,t): demand}
    
    # 多阶段迭代
    for z in Z:
        print(f"\n{'='*50}")
        print(f"阶段 {z} 开始")
        print(f"{'='*50}")
        
        # BD模型：更新用户基数
        print("更新用户基数...")
        UN_current = {}
        for i in S:
            for j in S:
                if i != j:
                    for t in T_time:
                        UN_current[(i, j, t, z)] = bd_model.update_user_base(
                            UN_prev, i, j, t, z
                        )
        
        # DC模型：计算需求
        print("计算需求...")
        D_current = {}
        WOM_T = dc_model.WOM.get(z-1, 0) if z > 1 else 0
        
        # 初始化价格（使用上一阶段的价格或默认值）
        Price_init = {}
        if z > 1 and 'Price' in results[z-1]:
            Price_init = results[z-1]['Price']
        else:
            Price_init = {(i, j, t): 1.0 for i in S for j in S if i != j for t in T_time}
        
        # 计算初始需求（基于初始价格）
        for i in S:
            for j in S:
                if i != j:
                    for t in T_time:
                        UN_ijt = UN_current.get((i, j, t, z), 0)
                        Price_ijt = Price_init.get((i, j, t), 1.0)
                        
                        V_a = dc_model.compute_utility(Price_ijt, WOM_T, i, j, t, z)
                        V_o = dc_model.V_o_constant
                        P = dc_model.compute_choice_probability(V_a, V_o)
                        D_current[(i, j, t)] = dc_model.compute_demand(UN_ijt, P)
        
        # TSEN模型：优化求解
        print("构建并求解TSEN模型...")
        tsen_model.build_model(D_current, F_prev, E_prev, z)
        result = tsen_model.solve()
        
        if result['status'] == 'optimal':
            E_current = result['profit']
            F_current = result['F_T']
            Price_current = result['Price']
            x_M_current = result['x_M']
            
            # 更新口碑（用于下一阶段）
            if z < max(Z):
                lambda1 = 0.1
                lambda2 = 0.2
                # 将x_M_current转换为字典格式 {(i,j,t): amount}
                x_M_dict = {}
                for (i, t, j, t_), value in x_M_current.items():
                    key = (i, j, t)
                    if key not in x_M_dict:
                        x_M_dict[key] = 0
                    x_M_dict[key] += value
                
                WOM_next = dc_model.update_WOM(z, lambda1, lambda2, x_M_dict, D_current)
                dc_model.WOM[z] = WOM_next
            
            # 保存结果
            results[z] = {
                'profit': E_current,
                'F_T': F_current,
                'Price': Price_current,
                'x_M': x_M_current,
                'D': D_current,
                'UN': UN_current
            }
            
            # 更新用于下一阶段
            F_prev = F_current
            E_prev = E_current
            UN_prev = UN_current
            
            # 将x_M_current转换为字典格式 {(i,j,t): amount}用于下一阶段
            x_M_dict = {}
            for (i, t, j, t_ ), value in x_M_current.items():
                key = (i, j, t)
                if key not in x_M_dict:
                    x_M_dict[key] = 0
                x_M_dict[key] += value
            x_M_prev = x_M_dict
            D_prev = D_current
            
            print(f"阶段 {z} 完成:")
            print(f"  利润: {E_current:.2f}")
            print(f"  车队规模: {F_current:.0f}")
            print(f"  平均价格: {np.mean(list(Price_current.values())):.2f}")
        else:
            print(f"阶段 {z} 求解失败，状态码: {result.get('status_code', 'unknown')}")
            break
    
    end_time = time.time()
    print(f"\n{'='*50}")
    print(f"总运行时间: {end_time - start_time:.2f} 秒")
    print(f"总利润: {sum(r['profit'] for r in results.values()):.2f}")
    print(f"{'='*50}")
    
    return results


if __name__ == "__main__":
    """
    主程序入口
    
    使用说明：
    1. 确保实验数据文件夹中包含所需的数据文件
    2. 根据实际情况调整参数（区域数、阶段数、时间点等）
    3. 注意：由于包含非线性项（价格×服务量），需要Gurobi的非线性求解能力
       如果Gurobi版本不支持，可能需要使用其他求解器或进行线性化处理
    """
    # 参数设置
    S = list(range(30))  # 30个区域
    Z = [1, 2, 3, 4]  # 4个阶段
    T_time = list(range(64))  # 每个阶段64个时间点（使用唯一整数索引，避免重复键）
    
    print("="*60)
    print("完整数学模型求解")
    print("="*60)
    print(f"区域数: {len(S)}")
    print(f"阶段数: {len(Z)}")
    print(f"每阶段时间点数: {len(T_time)}")
    print("="*60)
    
    try:
        # 求解完整模型
        results = solve_full_model(S, Z, T_time, num_iterations=5)
        
        # 保存结果到Excel
        print("\n保存结果到Excel...")
        result_data = []
        for stage, data in results.items():
            result_data.append({
                '阶段': stage,
                '利润': data['profit'],
                '车队规模': data['F_T'],
                '平均价格': np.mean(list(data['Price'].values())) if data['Price'] else 0,
                '总需求': sum(data['D'].values()) if data['D'] else 0,
                '总服务量': sum(data['x_M'].values()) if data['x_M'] else 0
            })
        
        df_results = pd.DataFrame(result_data)
        df_results.to_excel('full_model_results.xlsx', index=False)
        print("结果已保存到 full_model_results.xlsx")
        
    except Exception as e:
        print(f"求解过程中出现错误: {e}")
        import traceback
        traceback.print_exc()