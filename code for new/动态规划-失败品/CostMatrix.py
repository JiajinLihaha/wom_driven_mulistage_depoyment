import numpy as np
def cost_matrix(S,T,L,varc,time_interval,bp,time):
    # 构建成本矩阵
    cost = np.zeros((len(S)+2, len(T),len(L), len(S)+2, len(T),len(L)))
    # 出车成本
    for i,t,l,j,t_,l_ in varc[0]:
        cost[i,t,L.index(l),j,t_,L.index(l_)]=-bp['ca']
    # 充电弧占用停车位成本
    for i,t,l,j,t_,l_ in varc[1]:
        cost[i, t, L.index(l), j, t_, L.index(l_)] = - time_interval * bp['cs']
    # 服务收益
    for i,t,l,j,t_,l_ in varc[2]:
        cost[i,t,L.index(l),j,t_,L.index(l_)]=time[i,j] * time_interval * bp['prmax']
    # 搬迁成本
    for i,t,l,j,t_,l_ in varc[3]:
        cost[i, t, L.index(l), j, t_, L.index(l_)] = - time[i,j] * time_interval * bp['ce']
    # 汇弧无成本
    # 等待弧占用停车位成本
    for i,t,l,j,t_,l_ in varc[5]:
        cost[i, t, L.index(l), j, t_, L.index(l_)] = -time_interval * bp['cp']
    # V2G收益
    for i,t,l,j,t_,l_ in varc[6]:
        if t in T[4 * 2:4 * 2 + 4 * 3]:
            cost[i, t, L.index(l), j, t_, L.index(l_)] = time_interval * bp['re'] - time_interval * bp['cs']
    return cost
from BasicParameter import readBP
time_interval, T, S, L, bp, distance, time_,battery, OD, varc, normal, charge = readBP()
cost_matrix(S,T,L,varc,time_interval,bp,time_)