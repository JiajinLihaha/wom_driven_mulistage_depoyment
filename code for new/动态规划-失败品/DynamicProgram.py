import numpy as np
from CostMatrix import cost_matrix
from PriceFix import fix_price
from copy import deepcopy
from BasicParameter import readBP
time_interval, T, S, L, bp, distance, time_, battery, OD, varc, normal, charge = readBP()
cost=-cost_matrix(S,T,L,varc,time_interval,bp,time_)
price=bp['prmax']
price_sol,OD_tmp=fix_price(price,varc,time_,time_interval,OD)
# 预处理时间矩阵
time_matrix=time_
for i in range(len(S)):
    time_matrix[i,i]=1
# DP封装
def shortestpath(OD_tmp,X,vehid,Vprofit,battery,time_,cost,normal,charge):
    bigM=10000
    profit=0
    X[vehid]=np.zeros((len(S), len(T),len(L), len(S), len(T),len(L)), dtype=int)
    # 初始化累计行驶成本Cul，记录点PS, PT, PE
    Cul = np.zeros((len(S), len(T), len(L)))  # 车辆h在时空点(i,t,l)上的累计行驶成本
    # 在这里假设起始点为0
    PS = np.zeros((len(S)+2, len(T), len(L)))
    PT = np.zeros((len(S)+2, len(T), len(L)))
    PE = np.zeros((len(S)+2, len(T), len(L)))
    PE[:,0,:]=0
    Cul[:,1:,:]=bigM
    tracks=[]
    for t in T:
        for i in S:
            for j in S:
                if t+time_[i,j]<=T[-1]:
                    for l in L:
                        # 搬迁弧、服务弧与等待弧的场景
                        if l-battery[i,j]>=L[0]:
                            cl = l - battery[i, j]
                            # 如果变化的累计行驶成本小于现在的累计行驶成本，那么更新行驶成本
                            if Cul[i, t, L.index(l)] + cost[i, t, L.index(l),j, t + time_[i, j], [abs(cl - s) for s in L].index(min([abs(cl - s) for s in L]))] <= Cul[
                                j, t + time_[i, j], [abs(cl - s) for s in L].index(min([abs(cl - s) for s in L]))]:
                                Cul[j, t + time_[i, j], [abs(cl - s) for s in L].index(min([abs(cl - s) for s in L]))] = \
                                Cul[i, t, L.index(l)] + cost[i, t, L.index(l),j, t + time_[i, j], [abs(cl - s) for s in L].index(min([abs(cl - s) for s in L]))]
                                PS[j, t + time_[i, j], [abs(cl - s) for s in L].index(
                                    min([abs(cl - s) for s in L]))] = i
                                PT[j, t + time_[i, j], [abs(cl - s) for s in L].index(
                                    min([abs(cl - s) for s in L]))] = t
                                PE[j, t + time_[i, j], [abs(cl - s) for s in L].index(
                                    min([abs(cl - s) for s in L]))] = l
                        # 充电弧与放电弧场景
                        if i==j:
                            if l + bp['normal_charging_rate']*time_interval<=L[-1]:
                                if Cul[i, t, L.index(l)] + cost[i, t, L.index(l),j, t + time_[i, j], L.index(l)+1] <= Cul[
                                    j, t + time_[i, j], L.index(l)+1]:
                                    Cul[j, t + time_[i, j], L.index(l)+1] = \
                                    Cul[i, t, L.index(l)] + cost[i, t, L.index(l),j, t + time_[i, j], L.index(l)+1]
                                    PS[j, t + time_[i, j], L.index(l)+1] = i
                                    PT[j, t + time_[i, j], L.index(l)+1] = t
                                    PE[j, t + time_[i, j], L.index(l)+1] = l
                            if l - bp['normal_charging_rate']*time_interval>=L[0]:
                                if Cul[i, t, L.index(l)] + cost[i, t, L.index(l),j, t + time_[i, j], L.index(l)-1] <= Cul[
                                    j, t + time_[i, j], L.index(l)-1]:
                                    Cul[j, t + time_[i, j], L.index(l)-1] = \
                                    Cul[i, t, L.index(l)] + cost[i, t, L.index(l),j, t + time_[i, j], L.index(l)-1]
                                    PS[j, t + time_[i, j], L.index(l)-1] = i
                                    PT[j, t + time_[i, j], L.index(l)-1] = t
                                    PE[j, t + time_[i, j], L.index(l)-1] = l
                # if t+time_[i,j]==T[-1]:
                #     for l in L:
                #         if Cul[i, t, L.index(l)] + cost[i, t, L.index(l), j, t + 1, L.index(l)] <= Cul[
                #             j, t + 1, L.index(l)]:
                #             Cul[j, t + 1, L.index(l)] = \
                #                 Cul[i, t, L.index(l)] + cost[
                #                     i, t, L.index(l), j, t + 1, L.index(l)]
                #             PS[j, t + 1, L.index(l)] = i
                #             PT[j, t + 1, L.index(l)] = t
                #             PE[j, t + 1, L.index(l)] = l

    _min_=10000
    minID=0
    minL=0
    # 找最短路
    for i in S:
        for l in L:
            if Cul[i, T[-1], L.index(l)] < _min_:
                minID = i
                minL = l
                # 遍历最终时间T的所有车站和电量点，找到累计行驶成本最小时空旅行线
                _min_ = Cul[i, T[-1], L.index(l)]
    timepoint = T[-1]
    Firsttrack = [minID, timepoint, minL]
    tracks.append(Firsttrack)  # /回溯点添加终点作为第一个点
    while timepoint > 0:
        trackpoint = [0, 0, 0]
        trackpoint[0] = PS[int(tracks[-1][0]), int(tracks[-1][1]), L.index(tracks[-1][2])]
        trackpoint[1] = PT[int(tracks[-1][0]), int(tracks[-1][1]), L.index(tracks[-1][2])]
        trackpoint[2] = PE[int(tracks[-1][0]), int(tracks[-1][1]), L.index(tracks[-1][2])]
        # print(trackpoint[0],trackpoint[1],trackpoint[2])
        timepoint = trackpoint[1]
        # print(trackpoint[2], tracks[-1][2])
        X[vehid][int(trackpoint[0]), int(trackpoint[1]), L.index(trackpoint[2]), int(tracks[-1][0]), int(
            tracks[-1][1]), L.index(tracks[-1][2])] = 1
        profit += cost[int(trackpoint[0]), int(trackpoint[1]), L.index(trackpoint[2]), int(tracks[-1][0]), int(
            tracks[-1][1]), L.index(tracks[-1][2])]
        # print(cost[int(trackpoint[0]), int(trackpoint[1]), L.index(trackpoint[2]), int(tracks[-1][0]), int(
        #     tracks[-1][1]), L.index(tracks[-1][2])])
        if OD_tmp[int(trackpoint[0]),int(tracks[-1][0]),int(trackpoint[1])]>0:
            OD_tmp[int(trackpoint[0]),int(tracks[-1][0]),int(trackpoint[1])]-=1
            if OD_tmp[int(trackpoint[0]),int(tracks[-1][0]),int(trackpoint[1])]==0:
                cost[int(trackpoint[0]), int(trackpoint[1]), :, int(tracks[-1][0]), int(tracks[-1][1]), :]=bigM
        if int(trackpoint[0])==int(tracks[-1][0]):
            if L.index(trackpoint[2])!=L.index(tracks[-1][2]):
                charge[int(trackpoint[0]),int(trackpoint[1])]-=1
                if charge[int(trackpoint[0]),int(trackpoint[1])]==0:
                    cost[int(trackpoint[0]), int(trackpoint[1]), :, int(tracks[-1][0]), int(tracks[-1][1]), :]=bigM
                    if normal[int(trackpoint[0]),int(trackpoint[1])]>0:
                        np.fill_diagonal(cost[int(trackpoint[0]), int(trackpoint[1]), :, int(tracks[-1][0]), int(tracks[-1][1]), :],0)
            else:
                normal[int(trackpoint[0]),int(trackpoint[1])]-=1
                if normal[int(trackpoint[0]), int(trackpoint[1])] == 0:
                    np.fill_diagonal(cost[int(trackpoint[0]), int(trackpoint[1]), :, int(tracks[-1][0]), int(tracks[-1][1]), :],bigM)
        # print(trackpoint)
        tracks.append(trackpoint)
    Vprofit[vehid] = -profit + (-10)
    # Vprofit[vehid]=-profit+cost[len(S), 0, 1,int(tracks[-1][0]),int(tracks[-1][1]),int(tracks[-1][2])]

    # print(tracks)
    # print(cost[tracks[0][0],tracks[0][1],L.index(tracks[0][2]),int(tracks[1][0]),int(tracks[1][1]),L.index(tracks[1][2])])
    return Vprofit,OD_tmp,cost,X,charge,normal
X={}
Vprofit={}
normal_=deepcopy(normal)
charge_=deepcopy(charge)
solution=np.zeros((len(S), len(T),len(L), len(S), len(T),len(L)), dtype=int)
for vehid in range(bp['Fmax']):
    Vprofit,OD_tmp,cost,X,charge_,normal_=shortestpath(OD_tmp,X,vehid,Vprofit,battery,time_matrix,cost,normal_,charge_)
    print(Vprofit)
    solution+=X[vehid]
    # print(np.max(solution),np.argwhere(solution==np.max(solution)))
    # print(vehid)
    if Vprofit[vehid]<=0:
        break
print(np.max(solution))

# def shortestpath(OD_tmp,X,vehid,Vprofit,battery,time_,flag):
#     from BasicParameter import readBP
#     time_interval, T, S, L, bp, distance, time_, battery, OD, varc, sarc = readBP()
#     bigM = 100000
#     profit = 0
#     X[vehid] = np.zeros((len(S), len(T),len(L), len(S), len(T),len(L)), dtype=int)
#     # 初始化累计行驶成本Cul，记录点PS, PT, PE
#     Cul = np.zeros((len(S),len(T),len(L)))#车辆h在时空点(i,t,l)上的累计行驶成本
#     # 在这里假设起始点为0
#     PS = np.zeros((len(S),len(T),len(L)))
#     PT = np.zeros((len(S),len(T),len(L)))
#     PE = np.zeros((len(S),len(T),len(L)))
#     PE[:,0,:]=0
#     Cul[:,1:,:]=bigM
#     tracks = []
#
#     for t in T:
#         for i in S:
#             for j in S:
#                 if t+time_[i,j]<=T[-1]:#代表在t时刻，可以从车站i产生车辆弧到车站j，则此时X[i,t,j,k]存在
#                     if flag==2:
#                         if Cul[i,t,0]+OD[i,j,t]<=Cul[j,t+time_[i,j],0]:
#                             Cul[j,t+time_[i,j],0]=Cul[i,t,0]+OD[i,j,t]
#                             PS[j, t + time_[i, j],0]=i
#                             PT[j, t + time_[i, j],0]=t
#                             PE[j, t + time_[i, j],0]=0
#                     else:
#                         for l in L:
#                             # 车辆h于t时刻从车站i到j变化后的电量cl
#                             cl=0
#                             if l+battery[i,j]>=L[0]:
#                                 if l+battery[i,j]>=L[-1]:
#                                     #电量不能超过电容
#                                     cl=L[-1]
#                                 if l+battery[i,j]<L[-1]:
#                                     cl=l+battery[i,j]
#                                     # 如果变化的累计行驶成本小于现在的累计行驶成本，那么更新行驶成本
#                                     if Cul[i,t,L.index(l)]+OD_tmp[i,j,t]<=Cul[j,t+time_[i,j],[abs(cl - s) for s in L].index(min([abs(cl - s) for s in L]))]:
#                                         Cul[j,t+time_[i,j],[abs(cl - s) for s in L].index(min([abs(cl - s) for s in L]))]=Cul[i,t,L.index(l)]+OD_tmp[i,j,t]
#                                         PS[j,t+time_[i,j],[abs(cl - s) for s in L].index(min([abs(cl - s) for s in L]))]=i
#                                         PT[j,t+time_[i,j],[abs(cl - s) for s in L].index(min([abs(cl - s) for s in L]))]=t
#                                         PE[j,t+time_[i,j],[abs(cl - s) for s in L].index(min([abs(cl - s) for s in L]))]=l
#
#     _min_=100000
#     minID=0
#     minL=0
#     # 找最短路
#     for i in S:
#         if flag == 3:
#             if Cul[i,T[-1],0]<_min_:
#                 minID=i
#                 minL=0
#                 # 遍历最终时间T的所有车站和电量点，找到累计行驶成本最小时空旅行线
#                 _min_=Cul[i,T[-1],0]
#         else:
#             for l in L:
#                 if Cul[i,T[-1],L.index(l)]<_min_:
#                     minID=i
#                     minL=l
#                     # 遍历最终时间T的所有车站和电量点，找到累计行驶成本最小时空旅行线
#                     _min_=Cul[i,T[-1],L.index(l)]
#
#     timepoint=T[-1]
#     Firsttrack=[minID,timepoint,minL]
#     tracks.append(Firsttrack)#/回溯点添加终点作为第一个点
#     while timepoint>0:
#         trackpoint=[0,0,0]
#         if flag==2:
#             # 取回溯集合中的最后一个点，作为当前追溯的对象
#             trackpoint[0]=PS[int(tracks[-1][0]),int(tracks[-1][1]),0]
#             trackpoint[1]=PT[int(tracks[-1][0]),int(tracks[-1][1]),0]
#             trackpoint[2]=PE[int(tracks[-1][0]),int(tracks[-1][1]),0]
#             timepoint=trackpoint[1]
#             X[vehid][int(trackpoint[0]),int(trackpoint[1]),0,int(tracks[-1][0]),int(tracks[-1][1]),0]=1
#             # 更新X和对应的车辆利润
#             profit += OD_tmp[int(trackpoint[0]),int(tracks[-1][0]),int(trackpoint[1])]
#             tracks.append(trackpoint)
#         else:
#             trackpoint[0]=PS[int(tracks[-1][0]),int(tracks[-1][1]),L.index(tracks[-1][2])]
#             trackpoint[1]=PT[int(tracks[-1][0]),int(tracks[-1][1]),L.index(tracks[-1][2])]
#             trackpoint[2]=PE[int(tracks[-1][0]),int(tracks[-1][1]),L.index(tracks[-1][2])]
#             timepoint=trackpoint[1]
#             X[vehid][int(trackpoint[0]),int(trackpoint[1]),L.index(trackpoint[2]),int(tracks[-1][0]),int(tracks[-1][1]),L.index(tracks[-1][2])]=1
#             profit += OD_tmp[int(trackpoint[0]),int(tracks[-1][0]),int(trackpoint[1])]
#             tracks.append(trackpoint)
#     # 最后减去车辆花费得到车辆行驶的利润
#     if flag==0:
#         Vprofit[vehid]=-(profit+bp['ca'])
#     elif flag==1:
#         Vprofit[vehid] = -(profit + bp['ch'])
#     else:
#         Vprofit[vehid] = -(profit + bp['cs'])
#     return Vprofit,X,OD_tmp