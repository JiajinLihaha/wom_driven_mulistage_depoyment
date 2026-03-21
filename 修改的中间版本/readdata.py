import pandas as pd
import numpy as np
import math

def read_DTB(S):
    """
    读取29个节点之间的行程时间数据
    
    参数:
        S: 节点集合（区域索引列表）
    
    返回:
        trip_time: 行程时间字典 {(i, j): time}
    """
    data = pd.read_excel('实验数据/Consume.xlsx')
    trip_time = {}
    
    # 提取对应区域的数据
    data_ = data.iloc[S[0]:S[-1]+1, S[0]+1:S[-1]+2]
    
    # 遍历DataFrame，将每个值赋给字典
    for i in S:
        for j in S:
            # 创建一个元组作为字典的键，其中包含行索引和列索引
            # 将值赋给字典
            trip_time[i, j] = data_.iloc[i-S[0], j-S[0]]
    
    return trip_time


def read_OD(S, T):
    """
    读取OD（Origin-Destination）需求数据
    
    参数:
        S: 节点集合（区域索引列表）
        T: 时间集合
    
    返回:
        OD: OD需求字典 {(i, j, t): demand}
            其中 i, j 是区域索引，t 是时间索引
    """
    OD = {}
    
    # 遍历每个时间间隔（每个sheet表）
    for t in T:
        # 读取对应时间间隔的sheet表
        od_data = pd.read_excel('实验数据/ODT_ub.xlsx', sheet_name='{}'.format(t), header=None)
        
        # 提取对应区域的数据
        od_data_ = od_data.iloc[S[0]:S[-1]+1, S[0]+1:S[-1]+2]
        od_data_.index = S
        od_data_.columns = S
        
        # 将数据存入字典
        for i in S:
            for j in S:
                OD[(i, j, t)] = od_data_.at[i, j]
    
    return OD

def readOD(S,T,para_A,para_B ,para_H):
    """
    读取并处理OD（Origin-Destination）数据函数
    参数:
        S: 集合S，表示节点集合
        T: 时间集合
        para_A: 参数A，用于调整OD数据
        para_B: 参数B，用于调整OD数据
        para_H: 参数H，用于调整OD数据
    返回:
        d_A_ub: A参数的上界OD矩阵
        d_A_lb: A参数的下界OD矩阵
        d_B_ub: B参数的上界OD矩阵
        d_B_lb: B参数的下界OD矩阵
        d_H_ub: H参数的上界OD矩阵
        d_H_lb: H参数的下界OD矩阵
    """
    # 注释掉的代码是使用字典类型的初始化方式
    # d_A_ub = {}
    # d_A_lb = {}
    # d_B_ub = {}
    # d_B_lb = {}
    # d_H_ub = {}
    # d_H_lb = {}
    # d_A_ub = np.zeros([len(S), len(S), len(T)]).astype(int)
    # d_A_lb = np.zeros([len(S), len(S), len(T)]).astype(int)
    # d_B_ub = np.zeros([len(S), len(S), len(T)]).astype(int)
    # d_B_lb = np.zeros([len(S), len(S), len(T)]).astype(int)
    # d_H_ub = np.zeros([len(S), len(S), len(T)]).astype(int)
    # d_H_lb = np.zeros([len(S), len(S), len(T)]).astype(int)

    d_A_ub = np.zeros([len(S), len(S), len(T)])
    d_A_lb = np.zeros([len(S), len(S), len(T)])
    d_B_ub = np.zeros([len(S), len(S), len(T)])
    d_B_lb = np.zeros([len(S), len(S), len(T)])
    d_H_ub = np.zeros([len(S), len(S), len(T)])
    d_H_lb = np.zeros([len(S), len(S), len(T)])

 ### 普通是没有后缀  确定性是2 轻度不确定性是3 重度是4 需求还需要改pi

    for i in range(len(T)):
        d_A_ub_ = pd.read_excel('实验数据/ODT_ub.xlsx', sheet_name='{}'.format(i), header=None).iloc[S, S] * para_A
        d_A_ub_.index =S
        d_A_ub_.columns = S
        for row in S:
            for col in S:
                d_A_ub[(row, col, i)] = (d_A_ub_.at[row, col])
        d_A_lb_ = pd.read_excel('实验数据/ODT_lb.xlsx', sheet_name='{}'.format(i), header=None).iloc[S, S] * para_A
        d_A_lb_.index =S
        d_A_lb_.columns = S
        for row in S:
            for col in S:
                d_A_lb[(row, col, i)] = (d_A_lb_.at[row, col])
        d_B_ub_ = pd.read_excel('实验数据/ODT_ub.xlsx',sheet_name='{}'.format(i),header=None).iloc[S, S]*para_B
        d_B_ub_.index =S
        d_B_ub_.columns = S
        for row in S:
            for col in S:
                d_B_ub[(row, col, i)] = (d_B_ub_.at[row, col])

        d_B_lb_ = pd.read_excel('实验数据/ODT_lb.xlsx',sheet_name='{}'.format(i), header=None).iloc[S, S]*para_B
        d_B_lb_.index =S
        d_B_lb_.columns = S
        for row in S:
            for col in S:
                d_B_lb[(row, col, i)] = (d_B_lb_.at[row, col])

        d_H_ub_ = pd.read_excel('实验数据/ODT_ub.xlsx',sheet_name='{}'.format(i), header=None).iloc[S, S]*para_H
        d_H_ub_.index =S
        d_H_ub_.columns = S
        for row in S:
            for col in S:
                d_H_ub[(row, col, i)] = (d_H_ub_.at[row, col])

        d_H_lb_ = pd.read_excel('实验数据/ODT_lb.xlsx',sheet_name='{}'.format(i), header=None).iloc[S, S]*para_H
        d_H_lb_.index =S
        d_H_lb_.columns = S
        for row in S:
            for col in S:
                d_H_lb[(row, col, i)] =(d_H_lb_.at[row, col])

    d_A_ub = np.round(d_A_ub).astype(int)
    d_A_lb = np.round(d_A_lb).astype(int)
    d_B_ub = np.round(d_B_ub).astype(int)
    d_B_lb = np.round(d_B_lb).astype(int)
    d_H_ub = np.round(d_H_ub).astype(int)
    d_H_lb = np.round(d_H_lb).astype(int)
    return d_A_ub ,d_A_lb ,d_B_ub,d_B_lb ,d_H_ub,d_H_lb


def read_Pi(T):
    # 读取Pi_ub，确保它是一维数组
    Pi_ub = pd.read_excel('实验数据/Demand_Pi.xlsx', sheet_name='Pi_ub', header=None, nrows=len(T)).values.flatten().astype(int)
    # 读取Pi_lb，确保它是一维数组
    Pi_lb = pd.read_excel('实验数据/Demand_Pi.xlsx', sheet_name='Pi_lb', header=None, nrows=len(T)).values.flatten().astype(int)
    return Pi_lb, Pi_ub
 ### 普通是没有后缀  确定性是2 轻度不确定性是3 重度是4
def read_SE_and_SD(S,T):
    bili123 = 0.67
    SE_ub = {}
    SE_lb = {}
    SD_ub = {}
    SD_lb = {}
    u_E = {}
    u_D = {}
    SE_ub_data = pd.read_excel('实验数据/drivers_supply.xlsx',sheet_name='SE_ub')
    SE_ub_data_ = SE_ub_data.loc[S,T]
    SE_lb_data = pd.read_excel('实验数据/drivers_supply.xlsx',sheet_name='SE_lb')
    SE_lb_data_ = SE_lb_data.loc[S,T]
    SD_ub_data = pd.read_excel('实验数据/drivers_supply.xlsx',sheet_name='SD_ub')
    SD_ub_data_ = SD_ub_data.loc[S,T]
    SD_lb_data = pd.read_excel('实验数据/drivers_supply.xlsx',sheet_name='SD_lb')
    SD_lb_data_ = SD_lb_data.loc[S,T]
    for i in S:
        for t in T:
            SE_ub[i,t] =  np.round(SE_ub_data_.loc[i,t]* bili123)
            SE_lb[i, t] = np.round(SE_lb_data_.loc[i, t] * bili123)
            SD_ub[i, t] = np.round(SD_ub_data_.loc[i, t] * bili123)
            SD_lb[i, t] = np.round(SD_lb_data_.loc[i, t] * bili123)
            u_E[i,t] = (SE_lb[i,t]+SE_ub[i,t])/2
            u_D[i, t] = (SD_lb[i, t] + SD_ub[i, t])/2
    # # 1. 转成 Series 再 unstack 成 DataFrame
    # s = pd.Series(SE_ub)  # 多级索引 Series，索引就是 (i,t)
    # df = s.unstack(level=1)  # 把 t 提到列索引，i 保持行索引
    # # 2. 写 Excel
    # df.to_excel('检验程序数据\SE_ub.xlsx')

    # s = pd.Series(SE_lb)  # 多级索引 Series，索引就是 (i,t)
    # df = s.unstack(level=1)  # 把 t 提到列索引，i 保持行索引
    # df.to_excel('检验程序数据\SE_lb.xlsx', sheet_name='Sheet1')
    # print('已保存为完毕')
    # s = pd.Series(SD_ub)  # 多级索引 Series，索引就是 (i,t)
    # df = s.unstack(level=1)  # 把 t 提到列索引，i 保持行索引
    # # 2. 写 Excel
    # df.to_excel('检验程序数据\SD_ub.xlsx')
    #
    # s = pd.Series(SD_lb)  # 多级索引 Series，索引就是 (i,t)
    # df = s.unstack(level=1)  # 把 t 提到列索引，i 保持行索引
    # df.to_excel('检验程序数据\SD_lb.xlsx', sheet_name='Sheet1')
    # print('已保存为完毕')
    # s = pd.Series(u_D)  # 多级索引 Series，索引就是 (i,t)
    # df = s.unstack(level=1)  # 把 t 提到列索引，i 保持行索引
    # df.to_excel('检验程序数据\D1.xlsx', sheet_name='Sheet1')
    # print('已保存为完毕')

    return  SE_ub,SE_lb,SD_ub,SD_lb,u_E,u_D


# def readS(S, T):
#     SE = {'N': {}, 'd': {}}
#     u_E = {}
#     sigma_E = {}
#     OD11 = {}
#     OD1 = pd.read_excel('实验数据/drivers_supply.xlsx', sheet_name='SE_lb').loc[S,T]
#     for i in S:
#         for t in T:
#             OD11[i, t] = np.round(OD1.loc[i, t]*0.67)
#     OD22 = {}
#     OD2 = pd.read_excel('实验数据/drivers_supply.xlsx', sheet_name='SE_ub').loc[S,T]
#     for i in S:
#         for t in T:
#             OD22[i, t] = np.round(OD2.loc[i, t]*0.67)
#
#     for i in S:
#         for t in T:
#             odmax = max(OD11[i, t], OD22[i, t])
#             odmin = min(OD11[i, t], OD22[i, t])
#             SE['N'][i, t] = int(odmax - odmin + 1)
#             for n in range(int(SE['N'][i, t])):
#                 SE['d'][i, t, n] = odmin + n
#             u_E[i, t] = np.mean([OD11[i, t], OD22[i, t]])
#             sigma_E[i, t] = np.var([OD11[i, t], OD22[i, t]], ddof=0)
#     d_E = (SE['d'])
#     M_E = (SE['N'])
#
#     SD = {'N': {}, 'd': {}}
#     u_D = {}
#     sigma_D = {}
#     OD11 = {}
#     OD1 = pd.read_excel('实验数据/drivers_supply.xlsx', sheet_name='SD_lb').loc[S,T]
#     for i in S:
#         for t in T:
#             OD11[i, t] = np.round(OD1.loc[i, t] *0.67)
#     OD22 = {}
#     OD2 = pd.read_excel('实验数据/drivers_supply.xlsx', sheet_name='SD_ub').loc[S,T]
#     for i in S:
#         for t in T:
#             OD22[i, t] = np.round(OD2.loc[i, t]*0.67)
#
#     for i in S:
#         for t in T:
#             odmax = max(OD11[i, t], OD22[i, t])
#             odmin = min(OD11[i, t], OD22[i, t])
#             SD['N'][i, t] = int(odmax - odmin + 1)
#             for n in range(int(SD['N'][i, t])):
#                 SD['d'][i, t, n] = odmin + n
#             u_D[i, t] = np.mean([OD11[i, t], OD22[i, t]])
#             sigma_D[i, t] = np.var([OD11[i, t], OD22[i, t]], ddof=0)
#     d_D = SD['d']
#     M_D = SD['N']
#
#     nested = {}
#     for (i, t, n), x in d_D.items():
#         nested.setdefault(t, {}).setdefault(i, {})[n] = x
#
#     # 2. 每个 t 做成一个 DataFrame（自动对齐行列）
#     writer = pd.ExcelWriter('检验程序数据\SD.xlsx', engine='openpyxl')  # 文件名随意
#     for t, data in nested.items():
#         df = pd.DataFrame.from_dict(data, orient='index', dtype='float64')
#         df = df.sort_index(axis=0).sort_index(axis=1)  # 行、列按序号排整齐
#         df.to_excel(writer, sheet_name=str(t))  # 写入对应 sheet
#
#     writer.close()
#     print('已保存为 SD.xlsx')
#
#     nested = {}
#     for (i, t, n), x in d_E.items():
#         nested.setdefault(t, {}).setdefault(i, {})[n] = x
#
#     # 2. 每个 t 做成一个 DataFrame（自动对齐行列）
#     writer = pd.ExcelWriter('检验程序数据\SE.xlsx', engine='openpyxl')  # 文件名随意
#     for t, data in nested.items():
#         df = pd.DataFrame.from_dict(data, orient='index', dtype='float64')
#         df = df.sort_index(axis=0).sort_index(axis=1)  # 行、列按序号排整齐
#         df.to_excel(writer, sheet_name=str(t))  # 写入对应 sheet
#
#     writer.close()
#     print('已保存为 SE.xlsx')
#     s = pd.Series(u_D)  # 多级索引 Series，索引就是 (i,t)
#     df = s.unstack(level=1)  # 把 t 提到列索引，i 保持行索引
#     df.to_excel('检验程序数据\D.xlsx')
#     print('已保存为完毕')
#
#
#     return u_D, sigma_D, d_D, M_D, u_E, sigma_E, d_E, M_E


def readA(S,T):
    N_A = np.load('OD\OD_A\OD_N for read.npy')[S[0]:S[-1]+1,S[0]:S[-1]+1,:len(T)]
    d_A = np.load('OD\OD_A\OD_d for read.npy')[S[0]:S[-1]+1,S[0]:S[-1]+1,:len(T),:]
    u_A = np.load('OD\OD_A\OD_U for read.npy')[S[0]:S[-1]+1,S[0]:S[-1]+1,:len(T)]
    sigma_A = np.load('OD\OD_A\OD_SIGMA for read.npy')[S[0]:S[-1]+1,S[0]:S[-1]+1,:len(T)]
    return N_A, d_A, u_A, sigma_A


def readB(S,T):
    N_B = np.load('OD\OD_B\OD_N for read.npy')[S[0]:S[-1]+1,S[0]:S[-1]+1,:len(T)]
    d_B = np.load('OD\OD_B\OD_d for read.npy')[S[0]:S[-1]+1,S[0]:S[-1]+1,:len(T),:]
    u_B = np.load('OD\OD_B\OD_U for read.npy')[S[0]:S[-1]+1,S[0]:S[-1]+1,:len(T)]
    sigma_B = np.load('OD\OD_B\OD_SIGMA for read.npy')[S[0]:S[-1]+1,S[0]:S[-1]+1,:len(T)]
    return N_B, d_B, u_B, sigma_B


def readH(S,T):
    N_H = np.load('OD\OD_H\OD_N for read.npy')[S[0]:S[-1]+1,S[0]:S[-1]+1,:len(T)]
    d_H = np.load('OD\OD_H\OD_d for read.npy')[S[0]:S[-1]+1,S[0]:S[-1]+1,:len(T),:]
    u_H = np.load('OD\OD_H\OD_U for read.npy')[S[0]:S[-1]+1,S[0]:S[-1]+1,:len(T)]
    sigma_H = np.load('OD\OD_H\OD_SIGMA for read.npy')[S[0]:S[-1]+1,S[0]:S[-1]+1,:len(T)]
    return N_H, d_H, u_H, sigma_H


# def read_d_and_N(S, T, param_A, param_B, param_H):
#     ODOD = {'N': np.zeros([len(S), len(S), len(T)]).astype(int),
#             'd': np.zeros([len(S), len(S), len(T), 200]).astype(int)}
#     U = np.zeros([len(S), len(S), len(T)])
#     SIGMA = np.zeros([len(S), len(S), len(T)])
#     ODs = []
#     OD = np.zeros([len(S), len(S), len(T)])
#     for i in range(len(T)):
#         OD[:, :, i] = np.round(pd.read_excel('实验数据\ODT_ub.xlsx', sheet_name='{}'.format(i), header=None) * param_A)
#     ODs.append(OD)
#
#     OD1 = np.zeros([len(S), len(S), len(T)])
#     for i in range(len(T)):
#         OD1[:, :, i] = np.round(pd.read_excel('实验数据\ODT_lb.xlsx', sheet_name='{}'.format(i), header=None) * param_A)
#     ODs.append(OD1)
#
#     for i in S:
#         for j in S:
#             if j != i:
#                 for t in T:
#                     odmax = max(ODs[0][i, j, t], ODs[1][i, j, t])
#                     odmin = min(ODs[0][i, j, t], ODs[1][i, j, t])
#                     odmax = np.ceil(odmax)
#                     odmin = np.ceil(odmin)
#                     ODOD['N'][i, j, t] = odmax - odmin + 1
#                     for n in range(int(ODOD['N'][i, j, t])):
#                         ODOD['d'][i, j, t, n] = odmin + n
#                     U[i, j, t] = np.mean([ODs[0][i, j, t], ODs[1][i, j, t]])
#                     SIGMA[i, j, t] = np.var([ODs[0][i, j, t], ODs[1][i, j, t]], ddof=0)
#
#     np.save('OD\OD_A\OD_U for read.npy', U)
#     np.save('OD\OD_A\OD_SIGMA for read.npy', SIGMA)
#     np.save('OD\OD_A\OD_N for read.npy', ODOD['N'])
#     np.save('OD\OD_A\OD_d for read.npy', ODOD['d'])
#
#     ODOD = {'N': np.zeros([len(S), len(S), len(T)]).astype(int),
#             'd': np.zeros([len(S), len(S), len(T), 200]).astype(int)}
#     U = np.zeros([len(S), len(S), len(T)])
#     SIGMA = np.zeros([len(S), len(S), len(T)])
#     ODs = []
#     OD = np.zeros([len(S), len(S), len(T)])
#     for i in range(len(T)):
#         OD[:, :, i] = np.round(pd.read_excel('实验数据\ODT_ub.xlsx', sheet_name='{}'.format(i), header=None) * param_B)
#     ODs.append(OD)
#
#     OD1 = np.zeros([len(S), len(S), len(T)])
#     for i in range(len(T)):
#         OD1[:, :, i] = np.round(pd.read_excel('实验数据\ODT_lb.xlsx', sheet_name='{}'.format(i), header=None) * param_B)
#     ODs.append(OD1)
#
#     for i in S:
#         for j in S:
#             if j != i:
#                 for t in T:
#                     odmax = max(ODs[0][i, j, t], ODs[1][i, j, t])
#                     odmin = min(ODs[0][i, j, t], ODs[1][i, j, t])
#                     odmax = np.ceil(odmax)
#                     odmin = np.ceil(odmin)
#                     ODOD['N'][i, j, t] = odmax - odmin + 1
#                     for n in range(ODOD['N'][i, j, t]):
#                         ODOD['d'][i, j, t, n] = odmin + n
#                     U[i, j, t] = np.mean([ODs[0][i, j, t], ODs[1][i, j, t]])
#                     SIGMA[i, j, t] = np.var([ODs[0][i, j, t], ODs[1][i, j, t]], ddof=0)
#
#     np.save('OD\OD_B\OD_U for read.npy', U)
#     np.save('OD\OD_B\OD_SIGMA for read.npy', SIGMA)
#     np.save('OD\OD_B\OD_N for read.npy', ODOD['N'])
#     np.save('OD\OD_B\OD_d for read.npy', ODOD['d'])
#
#     ODOD = {'N': np.zeros([len(S), len(S), len(T)]).astype(int),
#             'd': np.zeros([len(S), len(S), len(T), 200]).astype(int)}
#     U = np.zeros([len(S), len(S), len(T)])
#     SIGMA = np.zeros([len(S), len(S), len(T)])
#     ODs = []
#     OD = np.zeros([len(S), len(S), len(T)])
#     for i in range(len(T)):
#         OD[:, :, i] = np.round(pd.read_excel('实验数据\ODT_ub.xlsx', sheet_name='{}'.format(i), header=None) * param_H)
#     ODs.append(OD)
#
#     OD1 = np.zeros([len(S), len(S), len(T)])
#     for i in range(len(T)):
#         OD1[:, :, i] = np.round(pd.read_excel('实验数据\ODT_lb.xlsx', sheet_name='{}'.format(i), header=None) * param_H)
#     ODs.append(OD1)
#
#     for i in S:
#         for j in S:
#             if j != i:
#                 for t in T:
#                     odmax = max(ODs[0][i, j, t], ODs[1][i, j, t])
#                     odmin = min(ODs[0][i, j, t], ODs[1][i, j, t])
#                     odmax = np.ceil(odmax)
#                     odmin = np.ceil(odmin)
#                     ODOD['N'][i, j, t] = odmax - odmin + 1
#                     for n in range(ODOD['N'][i, j, t]):
#                         ODOD['d'][i, j, t, n] = odmin + n
#                     U[i, j, t] = np.mean([ODs[0][i, j, t], ODs[1][i, j, t]])
#                     SIGMA[i, j, t] = np.var([ODs[0][i, j, t], ODs[1][i, j, t]], ddof=0)
#
#     np.save('OD\OD_H\OD_U for read.npy', U)
#     np.save('OD\OD_H\OD_SIGMA for read.npy', SIGMA)
#     np.save('OD\OD_H\OD_N for read.npy', ODOD['N'])
#     np.save('OD\OD_H\OD_d for read.npy', ODOD['d'])
#


'''
def read_DTB(S, v_driving, normal_discharging_rate=1 / 225, charging_interval=1 / 150):
    data = pd.read_excel(r'parking station\location output[{}].xlsx'.format(len(S)))
    yita = 1.2
    distance = {}
    trip_time = {}
    battery = {}
    p_s = {}
    p_s_a = {}
    p_s_h = {}
    a_per_cost = 1 * 1.2  # 自动驾驶汽车每分钟1.2元
    h_per_cost = 0.2 * 1.2  # 人工驾驶汽车每分钟
    for i in data.iloc[:, 0]:
        for j in data.iloc[:, 0]:
            p1 = (data.iloc[i - 1, 1], data.iloc[i - 1, 2])
            p2 = (data.iloc[j - 1, 1], data.iloc[j - 1, 2])
            distance[i, j] = yita * gd(p1, p2).km
            # battery[i, j] = np.ceil(distance[i,j]*normal_discharging_rate/charging_interval).astype(int)
            trip_time[i, j] = np.ceil(distance[i, j] * 4 / v_driving).astype(int)
            battery[i, j] = trip_time[i, j]
            p_s_a[i, j] = np.ceil(15 * trip_time[i, j] * a_per_cost)
            p_s_h[i, j] = np.ceil(15 * trip_time[i, j] * h_per_cost)
            p_s['a'] = p_s_a
            p_s['h'] = p_s_h

    return distance, trip_time, battery, p_s




def readOD(S,T):
    OD = np.zeros([len(S), len(S), len(T)]).astype(int)
    for i in range(len(T)):
        OD[:,:,i]=pd.read_excel(r'OD\OD[{}].xlsx'.format(len(S)),sheet_name='{}'.format(i),header=0,index_col=0)
    np.save('OD\OD for read.npy', OD)
    return OD

def readOD1(S,T):
    OD = np.zeros([len(S), len(S), len(T)]).astype(int)
    for i in range(len(T)):
        OD[:,:,i]=pd.read_excel(r'OD1\OD[{}].xlsx'.format(len(S)),sheet_name='Sheet{}'.format(i),header=0,index_col=0)
    np.save('OD\OD for read.npy', OD)
    return OD


def readS(S):
    u_D = np.load('S\SD\SD[{}]_U for read.npy'.format(len(S)))
    sigma_D = np.load('S\SD\SD[{}]_SIGMA for read.npy'.format(len(S)))
    d_D = np.load('S\SD\SD[{}]_d for read.npy'.format(len(S)))
    M_D = np.load('S\SD\SD[{}]_N for read.npy'.format(len(S)))
    
    u_E = np.load('S\SE\SE[{}]_U for read.npy'.format(len(S)))
    sigma_E = np.load('S\SE\SE[{}]_SIGMA for read.npy'.format(len(S)))
    d_E = np.load('S\SE\SE[{}]_d for read.npy'.format(len(S)))
    M_E = np.load('S\SE\SE[{}]_N for read.npy'.format(len(S)))
    return  u_D,sigma_D ,d_D,M_D,u_E,sigma_E ,d_E,M_E

def readA(S):
    N_A = np.load('ODsss\OD_A\OD[{}]_N for read.npy'.format(len(S)))
    d_A = np.load('ODsss\OD_A\OD[{}]_d for read.npy'.format(len(S)))
    u_A = np.load('ODsss\OD_A\OD[{}]_U for read.npy'.format(len(S)))
    sigma_A = np.load('ODsss\OD_A\OD[{}]_SIGMA for read.npy'.format(len(S)))
    return N_A,d_A,u_A,sigma_A

def readB(S):
    N_B = np.load('ODsss\OD_B\OD[{}]_N for read.npy'.format(len(S)))
    d_B = np.load('ODsss\OD_B\OD[{}]_d for read.npy'.format(len(S)))
    u_B = np.load('ODsss\OD_B\OD[{}]_U for read.npy'.format(len(S)))
    sigma_B = np.load('ODsss\OD_B\OD[{}]_SIGMA for read.npy'.format(len(S)))
    return N_B,d_B,u_B,sigma_B

def readH(S):
    N_H = np.load('ODsss\OD_H\OD[{}]_N for read.npy'.format(len(S)))
    d_H = np.load('ODsss\OD_H\OD[{}]_d for read.npy'.format(len(S)))
    u_H = np.load('ODsss\OD_H\OD[{}]_U for read.npy'.format(len(S)))
    sigma_H = np.load('ODsss\OD_H\OD[{}]_SIGMA for read.npy'.format(len(S)))
    return N_H,d_H,u_H,sigma_H

def readSDE(S,T):
    SD = np.zeros([len(S), len(T)]).astype(int)
    for i in range(len(T)):
        SD[:,i]=pd.read_excel(r'S\SD0\SD[{}].xlsx'.format(len(S)),sheet_name='{}'.format(i),header=0)
    SE = np.zeros([len(S), len(T)]).astype(int)
    for i in range(len(T)):
        SE[:,i]=pd.read_excel(r'S\SE0\SE[{}].xlsx'.format(len(S)),sheet_name='{}'.format(i),header=0)
    
    return SD,SE
'''