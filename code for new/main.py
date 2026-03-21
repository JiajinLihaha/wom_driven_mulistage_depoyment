from ReadData import read_DTB,readOD
from GenGraph import genVARC
from GenParking import backparking
from BasicParameter import saveBP
from Setting import space_time_battery_network
from linearized_model import construct_model
import numpy as np
import pandas as pd
# 获取时空电池网络所需的各类参数
# 实验1
# Ss=[list(range(20)),list(range(20)),list(range(20)),list(range(20)),list(range(20)),list(range(20)),list(range(20)),list(range(20))]
# Ts=[np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),
#     np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int)]
# Ls=[np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:],
#     np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:]]
# cost_s=[6/(24*60)*1,6/(24*60)*1,6/(24*60)*1,6/(24*60)*1,6/(24*60)*1,6/(24*60)*1,6/(24*60)*1,6/(24*60)*1]
# cost_p=[2/(24*60)*1,2/(24*60)*1,2/(24*60)*1,2/(24*60)*1,2/(24*60)*1,2/(24*60)*1,2/(24*60)*1,2/(24*60)*1]
# FSs=[20*50,20*50,20*50,20*50,20*50,20*50,20*50,20*50]
# Sigs=[0.1,0.1,0.2,0.2,0.3,0.3,0.4,0.4]
# Res=[0.0089,]*8
# prices=[None,0.5,None,0.5,None,0.5,None,0.5]

# 实验2
# Ss=[list(range(10)),list(range(10)),list(range(10)),list(range(10))]
# Ts=[np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int)]
# Ls=[np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:]]
# cost_s=[48*6/(24*60)*1,6/(24*60)*1,48*6/(24*60)*1,6/(24*60)*1]
# cost_p=[48*2/(24*60)*1,2/(24*60)*1,48*2/(24*60)*1,2/(24*60)*1]
# FSs=[10*50,10*50,10*50,10*50]
# Sigs=[0.1,0.1,0.1,0.1]
# Res=[0.0089*1,0.0089*1,0.0089*1,0.0089*1]
# prices=[None,]*4
# PDs=[500,500,500,500]

# 实验3
Ss=[list(range(50)),list(range(10)),list(range(10)),list(range(10))]
Ts=[np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int)]
Ls=[np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:]]
cost_s=[6/(24*60)*1,6/(24*60)*1,6/(24*60)*1,6/(24*60)*1]
cost_p=[2/(24*60)*1,2/(24*60)*1,2/(24*60)*1,2/(24*60)*1]
FSs=[10*50,10*50,10*50,10*50]
Sigs=[0.1,0.1,0.1,0.1]
Res=[0.0089*1,0.0089*1,0.0089*1,0.0089*1]
prices=[None,]*4
PDs=[500,2500,1500,500]

# 实验4
# Ss=[list(range(20)),list(range(20)),list(range(20)),list(range(20)),list(range(20)),list(range(20)),list(range(20)),list(range(20)),list(range(20)),list(range(20)),list(range(20)),list(range(20)),list(range(20)),list(range(20)),list(range(20)),list(range(20)),list(range(20)),list(range(20)),list(range(20)),list(range(20))]
# Ts=[np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int)]
# Ls=[np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:]]
# cost_s=[6/(24*60)*2,6/(24*60)*1.5,6/(24*60)*1,6/(24*60)*0.5,6/(24*60)*2,6/(24*60)*1.5,6/(24*60)*1,6/(24*60)*0.5,6/(24*60)*2,6/(24*60)*1.5,6/(24*60)*1,6/(24*60)*0.5,6/(24*60)*2,6/(24*60)*1.5,6/(24*60)*1,6/(24*60)*0.5,6/(24*60)*2,6/(24*60)*1.5,6/(24*60)*1,6/(24*60)*0.5]
# cost_p=[2/(24*60)*2,2/(24*60)*1.5,2/(24*60)*1,2/(24*60)*0.5,2/(24*60)*2,2/(24*60)*1.5,2/(24*60)*1,2/(24*60)*0.5,2/(24*60)*2,2/(24*60)*1.5,2/(24*60)*1,2/(24*60)*0.5,2/(24*60)*2,2/(24*60)*1.5,2/(24*60)*1,2/(24*60)*0.5,2/(24*60)*2,2/(24*60)*1.5,2/(24*60)*1,2/(24*60)*0.5]
# FSs=[20*10,20*10,20*10,20*10,20*20,20*20,20*20,20*20,20*30,20*30,20*30,20*30,20*40,20*40,20*40,20*40,20*50,20*50,20*50,20*50]
# Sigs=[0.1,]*20
# Res=[0.0089,]*20

# 实验5
# Ss=[list(range(20)),list(range(50)),list(range(50)),list(range(50)),list(range(50)),list(range(50))]
# Ts=[np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int)]
# Ls=[np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:]]
# cost_s=[6/(24*60)*1,6/(24*60)*1,6/(24*60)*1,6/(24*60)*1,6/(24*60)*1,6/(24*60)*1]
# cost_p=[2/(24*60)*1,2/(24*60)*1,2/(24*60)*1,2/(24*60)*1,2/(24*60)*1,2/(24*60)*1]
# FSs=[20*50,50*50,50*50,50*50,50*50,50*50]
# Sigs=[0.1,0.1,0.1,0.1,0.1,0.1]
# Res=[0.0089*3,0.0089*2,0.0089*1,0.0089*3,0.0089*2,0.0089*1]
# prices=[None,]*6
# PDs=[1500,]*6

# 实验6

# 实验3
# Ss=[list(range(10)),list(range(10)),list(range(10))]
# Ts=[np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int)]
# Ls=[np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:]]
# cost_s=[6/(24*60)*1,6/(24*60)*1,6/(24*60)*1]
# cost_p=[2/(24*60)*1,2/(24*60)*1,2/(24*60)*1]
# FSs=[10*50,10*50,10*50]
# Sigs=[0.1,0.1,0.1]
# Res=[0.0089*1,0.0089*1,0.0089*1]
# prices=[None,]*4
# PDs=[500,500,500]

# Ss=[list(range(20)),]*80
# Ts=[np.linspace(0, 48, 48 + 1).astype(int),]*80
# Ls=[np.linspace(0, 1, 10 + 1)[2:],]*80
# cost_s=[6/(24*60)*1,]*80
# cost_p=[2/(24*60)*1,]*80
# FSs=[20*50,]*80
# sigs4=[0.4,]*20
# sigs3=[0.3,]*20
# sigs2=[0.2,]*20
# sigs1=[0.1,]*20
# Sigs=sigs4+sigs3+sigs2+sigs1
# prices=np.repeat(np.linspace(0.3,0.5,20+1).reshape(1,-1),4,axis=0).ravel()


# Ss=[list(range(10)),list(range(10)),list(range(10)),list(range(20)),list(range(20))]
# Ts=[np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int)]
# Ls=[np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 15 + 1)[3:],np.linspace(0, 1, 20 + 1)[4:],np.linspace(0, 1, 10 + 1)[2:],np.linspace(0, 1, 10 + 1)[2:]]
# Ss=[
#     list(range(10)),list(range(10)),list(range(10)),
#     list(range(20)),list(range(20)),list(range(20)),
#     list(range(30)),list(range(30)),list(range(30)),
#     # list(range(50)),list(range(50)),list(range(50)),
#     ]
# Ts=[
#     np.linspace(0, 18, 18 + 1).astype(int),np.linspace(0, 36, 36 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),
#     np.linspace(0, 18, 18 + 1).astype(int),np.linspace(0, 36, 36 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),
#     np.linspace(0, 18, 18 + 1).astype(int),np.linspace(0, 36, 36 + 1).astype(int),np.linspace(0, 48, 48 + 1).astype(int),
#     # np.linspace(0, 18, 18 + 1).astype(int),np.linspace(0, 36, 36 + 1).astype(int),np.linspace(0, 54, 54 + 1).astype(int)
#     ]
# Ls=[
#     np.linspace(0, 1, 10 + 1)[2:], np.linspace(0, 1, 10 + 1)[2:], np.linspace(0, 1, 15 + 1)[3:],
#     np.linspace(0, 1, 10 + 1)[2:], np.linspace(0, 1, 10 + 1)[2:], np.linspace(0, 1, 15 + 1)[3:],
#     np.linspace(0, 1, 10 + 1)[2:], np.linspace(0, 1, 10 + 1)[2:], np.linspace(0, 1, 15 + 1)[3:],
#     # np.linspace(0, 1, 10 + 1)[2:], np.linspace(0, 1, 10 + 1)[2:], np.linspace(0, 1, 15 + 1)[3:]
#     ]
scernarios={'Ss':Ss,'Ts':Ts,'Ls':Ls,'cost_s':cost_s,'cost_p':cost_p,'FSs':FSs,'Sigs':Sigs,'Res':Res,'Prices':prices,'PDs':PDs}
# scernarios={'Ss':Ss,'Ts':Ts,'Ls':Ls,'cost_s':cost_s,'cost_p':cost_p,'FSs':FSs,'Sigs':Sigs}
for i in range(4):
    # if i>2:
        print('场景{}'.format(i+1))
        L = scernarios['Ls'][i]
        T = scernarios['Ts'][i]
        S = scernarios['Ss'][i]
        s_cost = scernarios['cost_s'][i]
        p_cost = scernarios['cost_p'][i]
        FS=scernarios['FSs'][i]
        Sig=scernarios['Sigs'][i]
        re=scernarios['Res'][i]
        price = scernarios['Prices'][i]
        PD = scernarios['PDs'][i]
        S,T,L,time_interval,bp,parking_demand=space_time_battery_network(S,T,L,s_cost,p_cost,FS,re,price,PD)

        # 计算地理距离与出行时间
        distance_matrix,time_matrix,battery_matrix = read_DTB(S,bp['v_driving'],bp['normal_discharging_rate'],bp['charging_interval'])
        # 读取OD
        OD=readOD(S,T)
        backparking(T,S,time_matrix,parking_demand,bp,PD)
        # 生成车流与人流的弧
        varc = genVARC(time_matrix,battery_matrix,S,T,L,OD,safe=bp['safe'],time_interval=time_interval)
        # 储存上述参数
        saveBP(time_interval, T, S, L, bp, distance_matrix, time_matrix,battery_matrix, varc)
        from BPSmodel import BPS
        points_x,points_y=BPS(5)
        # points=pd.read_excel('breakpoints.xlsx')
        # points_x=points.loc[:,'x']
        # points_y=points.loc[:,'y']
        M=len(points_x)
        sol,varnames=construct_model(points_x,points_y,M,Sig,PD)
        # from Algorithm import algorithm_start
        # algorithm_start(points_x, points_y, M, i, Sig, PD)
        # if i==0:
        #     from Algorithm import algorithm_starts1
        #     algorithm_starts1(points_x,points_y,M,i,Sig,PD)
        # if i==1:
        #     from Algorithm import algorithm_starts2
        #     algorithm_starts2(points_x,points_y,M,i,Sig,PD)
        # if i==2:
        #     from Algorithm import algorithm_starts3
        #     algorithm_starts3(points_x,points_y,M,i,Sig,PD)
        # if i==3:
        #     from Algorithm import algorithm_starts4
        #     algorithm_starts4(points_x,points_y,M,i,Sig,PD)

        # from Algorithm import algorithm_start
        # algorithm_start(points_x,points_y,M,i,Sig,PD)
        # if i+1==1:
        #     from Algorithm import algorithm_starta
        #     algorithm_starta(points_x,points_y,M,i,Sig,PD)
        # if i+1==2:
        #     from Algorithm import algorithm_starta
        #     algorithm_starta(points_x,points_y,M,i,Sig)
        # if i+1==3:
        #     from Algorithm import algorithm_starta
        #     algorithm_starta(points_x,points_y,M,i,Sig)
        # if i+1==4:
        #     from Algorithm import algorithm_startb
        #     algorithm_startb(points_x,points_y,M,i,Sig)
        # if i+1==5:
        #     from Algorithm import algorithm_startb
        #     algorithm_startb(points_x,points_y,M,i,Sig)
        # if i+1==6:
        #     from Algorithm import algorithm_startb
        #     algorithm_startb(points_x,points_y,M,i,Sig)
    # df = pd.DataFrame({'varnames': varnames, 'solotion': sol})
    # writer = pd.ExcelWriter('computational results[{}].xlsx'.format(i))
    # df.to_excel(writer, index=False)
    # df.to_csv('computational results[{}].csv'.format(i))

# for i in range(len(varnames)):
#     if sol[i]>0:
#         print(varnames[i], '=', sol[i])
# for i in range(len(varnames)):
#     # if 'SC' in varnames[i]:
#     #     print(varnames[i],'=',sol[i])
#     if sol[i]!=0:
#         print(varnames[i],'=',sol[i])
