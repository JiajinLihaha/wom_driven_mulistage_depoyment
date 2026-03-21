import pandas as pd

"""
数据读取模块
包含：行程时间数据读取、市场潜力数据读取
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
