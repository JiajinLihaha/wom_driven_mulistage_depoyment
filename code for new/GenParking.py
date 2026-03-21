import numpy as np
import pandas as pd
import os
# 轮盘赌选择
def roulette(select_list):
    sum_val = sum(select_list)
    random_val = np.random.random()
    probability = 0  # 累计概率
    for i in range(len(select_list)):
        probability += select_list[i] / sum_val  # 加上该个体的选中概率
        if probability >= random_val:
            return i  # 返回被选中的下标
        else:
            continue

def TA_preprocess(T):
    # 15分钟为一个时段
    data=pd.read_excel('parking station\Time-of-day factor.xlsx')
    TA=np.zeros(24*4)
    data=list(data.iloc[11,1:25])
    for i in range(len(data)):
        TA[i*4:i*4+4]=data[i]
    # 索引出对应的运营时段，这里为6:00之后
    return TA[6*4:6*4+len(T)]

# 返回各时空不可用充电停车位与非充电停车位
def backparking(T,S,time,demand_num,param,PD):
    if os.path.exists('parking station\Available Parking Spaces[{},{},{}].xlsx'.format(len(S),len(T),PD)):
        data=pd.read_excel('parking station\Available Parking Spaces[{},{},{}].xlsx'.format(len(S),len(T),PD),sheet_name='available normal',index_col=0)
        if len(T)==data.shape[1]:
            return None
    unavailable = np.zeros([len(T[:-1]), len(T[:-1]), len(S)]).astype(int)
    time_attractiveness = TA_preprocess(T)[:-1]
    zone_attractiveness = []
    # 区域电动车与燃油车比例
    Pe=0.6
    Pd=0.4
    # 将占用时长具体分解到每一段时间被占用车位数
    normal=np.zeros([len(S),len(T)]).astype(int)
    charge=np.zeros([len(S),len(T)]).astype(int)
    # 各区域最大可租赁车位数
    Qmax=param['Qmax']
    Kmax=param['Kmax']
    FS=param['Fmax']
    for i in S:
        zone_attractiveness.append(np.sum([3 for j in S if time[i, j] == 1]) + np.sum([2 for j in S if time[i, j] == 2])
                                   + np.sum([1 for j in S if time[i, j] >= 3]))
    while np.sum(unavailable)<demand_num:
        starting_time = roulette(time_attractiveness)
        if starting_time==T[0]:
            if (Kmax + Qmax) * len(S) - (np.sum(normal[:, starting_time]) + np.sum(charge[:, starting_time])) < FS:
                continue
        ending_time = roulette(time_attractiveness)
        if ending_time==T[-2]:
            if (Kmax + Qmax) * len(S) - (np.sum(normal[:, ending_time]) + np.sum(charge[:, ending_time])) < FS:
                continue
        if starting_time<ending_time:
            departure_station=roulette(zone_attractiveness)
            tmp=np.random.choice([0,1],1,p=[Pe,Pd])
            if tmp!=0:
                if np.all(normal[departure_station, starting_time:ending_time + 1]<np.ones_like(normal[departure_station, starting_time:ending_time + 1])*Qmax):
                    normal[departure_station, starting_time:ending_time + 1] += 1
                    unavailable[T[starting_time], T[ending_time], S[departure_station]] += 1  # 将所有不可用停车容量统计成三维表单
                else:
                    pass
            else:
                if np.all(charge[departure_station, starting_time:ending_time + 1]<np.ones_like(charge[departure_station, starting_time:ending_time + 1])*Kmax):
                    charge[departure_station, starting_time:ending_time + 1] += 1
                    unavailable[T[starting_time], T[ending_time], S[departure_station]] += 1  # 将所有不可用停车容量统计成三维表单
                else:
                    pass
    Writer=pd.ExcelWriter('parking station\Available Parking Spaces[{},{},{}].xlsx'.format(len(S),len(T),PD))
    pd.DataFrame(Qmax-normal).to_excel(Writer,sheet_name='available normal')
    pd.DataFrame(Kmax-charge).to_excel(Writer, sheet_name='available charge')
    Writer._save()
    return None

# from BasicParameter import readBP
# time_interval, T, S, L, bp, distance, time, battery, OD, varc,normal,charge = readBP()
# backparking(T,S,time,demand_num=500,param=bp)