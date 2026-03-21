from gurobipy import GRB
import gurobipy as gp
import numpy as np
import pandas as pd
from genVARC import genVARC
from readdata import read_DTB, read_Pi,readOD,read_SE_and_SD
import numpy as np
import math
import time
from BasicParameter import saveBP
################### 没有加上调度弧的成本，成本=p_HR * 旅行时间
start_time = time.time()
# 获取时空网络所需的各类参数
S = list(range(5))
T = np.linspace(0,10, 10 + 1).astype(int)
K = list(range(10))
L = [2, 3, 4, 5, 6, 7, 8, 9, 10]
safe = 2
# 运营参数
Z = [1,1,1,1,1]  #每个区域车位容量
p_c = 0.04*15    #电费
p_HR = 0.05*15      #HV调度费
F_max = 0      #最大自动驾驶车队规模
c_FS = 10         #每辆车每日费用
max_cs = [0 for i in S]  # 每个区域车位容量
c_cs = 4                # 车位成本
c_Z = 1000000                #区域成本
B = 10000000
# 计算地理距离与出行时间
trip_time, battery, p_s,P_HSB,P_HRB= read_DTB(S)
# 生成车流与人流的弧
varc = genVARC(trip_time, battery, S, T, L, safe=2, time_interval=15)
OD_max = 100000
#######辅助参数
Pi_lb, Pi_ub = read_Pi(T)
S_E_ub,S_E_lb,S_D_ub,S_D_lb,u_E,u_D = read_SE_and_SD(S,T)
D_max = 0
E_max = 0
M = 1000000

######读取数据
para_A = 0.1
para_B = 0.8
para_H = 0.1
d_A_ub ,d_A_lb ,d_B_ub,d_B_lb ,d_H_ub,d_H_lb = readOD(S, T,para_A,para_B ,para_H )

OD_A = d_A_lb
OD_B = d_B_lb
OD_H = d_H_lb
SD = S_D_ub
SE = S_E_ub

###########################################################原问题
model=gp.Model('non-linear model')
################################定义变量

a_y_SC = model.addVars(varc['A_arc_SOURCE'], lb=0, vtype=GRB.CONTINUOUS, name='a_y_SC')
a_y_SK = model.addVars(varc['A_arc_SINK'], lb=0, vtype=GRB.CONTINUOUS, name='a_y_SK')
h_y_SK = model.addVars(varc['H_arc_SINK'], lb=0, vtype=GRB.CONTINUOUS, name='h_y_SK')
a_y_S = model.addVars(varc['arc_S']['A'], lb=0, vtype=GRB.CONTINUOUS, name='a_y_S')
h_y_S = model.addVars(varc['arc_S']['H'], lb=0, vtype=GRB.CONTINUOUS, name='h_y_S')
a_y_R = model.addVars(varc['arc_R']['A'], lb=0,  vtype=GRB.CONTINUOUS, name='a_y_R')
h_y_R = model.addVars(varc['arc_R']['H'], lb=0,  vtype=GRB.CONTINUOUS, name='h_y_R')
a_y_I = model.addVars(varc['arc_I']['A'],lb = 0,vtype=GRB.CONTINUOUS,name = 'a_y_I')
h_y_I = model.addVars(varc['arc_I']['H'],lb = 0,vtype=GRB.CONTINUOUS,name = 'h_y_I')
a_y_C = model.addVars(varc['A_arc_C'],lb = 0,vtype=GRB.CONTINUOUS,name = 'a_y_C')
h_y_D = model.addVars(varc['H_arc_D'],lb = 0,vtype=GRB.CONTINUOUS,name = 'h_y_D')
h_y_E = model.addVars(varc['H_arc_E'],lb = 0,vtype=GRB.CONTINUOUS,name = 'h_y_E')

#约束
model.addConstr(gp.quicksum(a_y_SC[len(S),0,L[-1],i,1,L[-1]] for i in S) <= F_max)
model.addConstrs(a_y_SC[len(S),0,L[-1],i,1,L[-1]] <= max_cs[i] for i in S)
model.addConstrs(gp.quicksum(a_y_I[i,t,l,i,t+1,l] for l in L) + gp.quicksum(
    a_y_C[i,t,l,i,t+1,min(l+1,L[-1])] for l in L[:-1]) <= max_cs[i] for i in S for t in T[:-1] )

a_y_sss = [a_y_S]
h_y_sss = [h_y_S]
model.addConstrs(gp.quicksum(a_y_ss.sum(i,t,'*',j,'*','*') for a_y_ss in a_y_sss ) <= Z[j]*(
    OD_A[i,j,t] + OD_B[i,j,t]) for i in S for j in S if i != j for t in T)
model.addConstrs(gp.quicksum(
    h_y_ss.sum(i,t,j,'*') for h_y_ss in h_y_sss)  <= (
    OD_H[i,j,t] + OD_B[i,j,t]) for i in S for j in S if i != j for t in T)

model.addConstrs(gp.quicksum(a_y_ss.sum(i,t,'*',j,'*','*') for a_y_ss in a_y_sss ) + gp.quicksum(
    h_y_ss.sum(i,t,j,'*') for h_y_ss in h_y_sss)  <= (
    OD_A[i,j,t] + OD_H[i,j,t] + OD_B[i,j,t]) for i in S for j in S if i != j for t in T)

a_y_rr = [a_y_R]
model.addConstrs(gp.quicksum(a_y_rrr.sum(i,t,'*',j,'*','*') for a_y_rrr in a_y_rr) <= 10000*Z[j] for i in S for j in S if i != j for t in T)

model.addConstrs(h_y_D[i,t,i+len(S),t] == SD[i,t] for i in S for t in T)
model.addConstrs(h_y_E[len(S)+i,t,i,t] == SE[i,t] for i in S for t in T)

a_y_ARC = [a_y_SC,a_y_SK,a_y_S,a_y_C,a_y_R,a_y_I]
model.addConstrs(
    gp.quicksum(y_arc.sum(i, t, l, '*', '*', '*') for y_arc in a_y_ARC) -
    gp.quicksum(y_arc.sum('*', '*', '*', i, t, l) for y_arc in a_y_ARC) == 0
    for i in S for t in T for l in L
    )
h_y_ARC = [h_y_SK,h_y_S,h_y_R,h_y_I,h_y_D,h_y_E]
model.addConstrs(
    gp.quicksum(y_arc.sum(i, t, '*', '*') for y_arc in h_y_ARC) -
    gp.quicksum(y_arc.sum('*', '*', i, t) for y_arc in h_y_ARC) == 0
    for i in S for t in T)

# a_y_sk = [a_y_SK]  %本质一样
# model.addConstrs(gp.quicksum(
#     a_y_sksk.sum(i,len(T)-1,'*',len(S)+1,len(T),'*') for a_y_sksk in a_y_sk) - a_y_SC[len(S),0,L[-1],i,1,L[-1]]
# == 0 for i in S)
model.addConstrs(a_y_SC[len(S),0,L[-1],i,1,L[-1]] - a_y_SK[i,len(T)-1,L[-1],len(S)+1,len(T),L[-1]] == 0 for i in S )

obj = gp.quicksum(a_y_S[i,t,l,j,t_,l_]*p_s['a'][i,j] for i,t,l,j,t_,l_ in varc['arc_S']['A']) + gp.quicksum(
    h_y_S[i,t,j,t_]*p_s['h'][i,j] for i,t,j,t_ in varc['arc_S']['H'] ) - gp.quicksum(
        p_c*a_y_C[i,t,l,j,t_,l_] for i,t,l,j,t_,l_ in varc['A_arc_C'])

model.update()
model.Params.MIPGap = 0.001
model.setParam('OutputFlag', 0)
model.setObjective(obj,GRB.MAXIMIZE)
model.Params.TimeLimit =3600*2
model.update()
model.optimize()

end_time1 = time.time()
print('运行时间：', end_time1 - start_time)
print('原问题目标函数值：',model.ObjVal)
print('约束个数',model.NumConstrs)
print('变量个数：', model.NumVars)

# model.write('model.lp') #将原模型输出.lp文件
# model.write('model.dlp')  #输出原模型的对偶模型，dlp文件
# m2 = gp.read('model.dlp')  #读取.dlp文件
# m2.setParam('OutputFlag', 0)
# m2.update()
# m2.optimize()
# print('m2的目标函数值:',m2.ObjVal)
# solutions=m2.X
# varnames=m2.varname
# objs=m2.obj
# data={'varnames':varnames,'objs':objs,'solutions':solutions}
# df=pd.DataFrame(data)
# df.to_excel('m2.xlsx',index=False)
#################################################################
#################################################################
model1 = gp.Model('dual model')
lambda_ = model1.addVar(lb=0,vtype=GRB.CONTINUOUS,name = 'lambda')
arfa1_xu = {i:0 for i in S}
arfa1 = model1.addVars(arfa1_xu,lb=0,vtype=GRB.CONTINUOUS,name = 'arfa1')
arfa2_xu = {(i,t):0  for i in S for t in T[:-1]}
arfa2 = model1.addVars(arfa2_xu,lb=0,vtype=GRB.CONTINUOUS,name = 'arfa2')
beta1_xu = {(i,j,t):0 for i in S for j in S if i != j for t in T}
beta1 = model1.addVars(beta1_xu,lb=0,vtype=GRB.CONTINUOUS,name = 'beta1')
beta2_xu = {(i,j,t):0 for i in S for j in S if i != j for t in T}
beta2 = model1.addVars(beta2_xu,lb=0,vtype=GRB.CONTINUOUS,name = 'beta2')
beta3_xu = {(i,j,t):0 for i in S for j in S if i != j for t in T}
beta3 = model1.addVars(beta3_xu,lb=0,vtype=GRB.CONTINUOUS,name = 'beta3')
gama1_xu = {(i,t) :0 for i in S for t in T}
gama1 = model1.addVars(gama1_xu ,lb= -GRB.INFINITY, ub = GRB.INFINITY,vtype=GRB.CONTINUOUS,name = 'gama1')
gama2_xu = {(i,t) :0 for i in S for t in T}
gama2 = model1.addVars(gama1_xu,lb= -GRB.INFINITY, ub = GRB.INFINITY,vtype=GRB.CONTINUOUS,name = 'gama2')
pi1_xu = {(i,t,l):0 for i in S for t in T for l in L}
pi1 = model1.addVars(pi1_xu,lb= -GRB.INFINITY,ub = GRB.INFINITY,vtype=GRB.CONTINUOUS,name = 'pi1')
pi2_xu = {(i,t):0 for i in S for t in T}
pi2 = model1.addVars(pi2_xu,lb= -GRB.INFINITY,ub = GRB.INFINITY,vtype=GRB.CONTINUOUS,name = 'pi2')
rou_xu = {i :0 for i in S}
rou = model1.addVars(rou_xu,lb= -GRB.INFINITY,ub = GRB.INFINITY,vtype=GRB.CONTINUOUS,name = 'rou')
delta_xu = {(i,j,t):0 for i in S for j in S if i != j for t in T}
delta = model1.addVars(delta_xu,lb=0,vtype=GRB.CONTINUOUS,name = 'delta')

model1.update()

model1.addConstrs(lambda_ + arfa1[i]+ pi1[i,1,L[-1]] + rou[i] >= 0 for i in S)
# model1.addConstrs(-pi1[i,t,l] - rou[i] >= 0 for i,t,l,j,t_,l_ in varc['A_arc_SINK'])  #写错了
model1.addConstrs(-pi1[i,len(T)-1,L[-1]] - rou[i] >= 0 for i in S )
model1.addConstrs(beta1[i,j,t] + beta2[i,j,t] - pi1[i,t,l] + pi1[j,t_,l_] >= p_s['a'][i,j]
                  for i,t,l,j,t_,l_ in varc['arc_S']['A'])
model1.addConstrs(delta[i,j,t]-pi1[i,t,l] + pi1[j,t_,l_] >= 0 for i,t,l,j,t_,l_ in varc['arc_R']['A'])
model1.addConstrs(arfa2[i,t] - pi1[i,t,l] + pi1[j,t_,l_] >= -p_c for i,t,l,j,t_,l_ in varc['A_arc_C'] )
model1.addConstrs(arfa2[i,t] - pi1[i,t,l] + pi1[j,t_,l_] >= 0 for i,t,l,j,t_,l_ in varc['arc_I']['A'] )

model1.addConstrs(gama1[i,t] - pi2[i,t] >= 0 for i in S for t in T )
model1.addConstrs(gama2[i,t] + pi2[i,t] >= 0 for i in S for t in T)
model1.addConstrs( -pi2[i,len(T)-1] >= 0 for i in S )

model1.addConstrs(beta1[i,j,t] + beta3[i,j,t] - pi2[i,t] + pi2[j,t_] >= p_s['h'][i,j]
                  for i,t,j,t_ in varc['arc_S']['H'] )
model1.addConstrs(-pi2[i,t] + pi2[j,t_] >= 0 for i,t,j,t_ in varc['arc_R']['H'])
model1.addConstrs(-pi2[i,t] + pi2[j,t_] >= 0 for i,t,j,t_ in varc['arc_I']['H'] )

obj = lambda_*F_max + gp.quicksum(arfa1[i]*max_cs[i] for i in S) + gp.quicksum(
    arfa2[i,t]*max_cs[i] for i in S for t in T[:-1]) + gp.quicksum(
    beta1[i,j,t]*OD_A[i,j,t] for i in S for j in S if i != j for t in T) + gp.quicksum(
    beta1[i,j,t]*OD_H[i,j,t] for i in S for j in S if i != j for t in T) + gp.quicksum(
    beta1[i,j,t]*OD_B[i,j,t] for i in S for j in S if i != j for t in T) + gp.quicksum(
    beta2[i,j,t]*OD_A[i,j,t]*Z[j] for i in S for j in S if i != j for t in T) + gp.quicksum(
    beta2[i,j,t]*OD_B[i,j,t]*Z[j] for i in S for j in S if i != j for t in T) + gp.quicksum(
    beta3[i,j,t]*OD_H[i,j,t] for i in S for j in S if i != j for t in T) + gp.quicksum(
    beta3[i,j,t]*OD_B[i,j,t] for i in S for j in S if i != j for t in T) + gp.quicksum(
    gama1[i,t]*SD[i,t] for i in S for t in T) + gp.quicksum(gama2[i,t]*SE[i,t] for i in S for t in T) + gp.quicksum(delta[i,j,t]*1000*Z[j] for i in S for j in S if i != j for t in T)

model1.update()
model1.Params.MIPGap = 0.001
model1.setParam('OutputFlag', 0)
model1.setObjective(obj,GRB.MINIMIZE)
model1.Params.TimeLimit =3600*2
model1.update()
model1.optimize()
solutions= model1.X
varnames=model1.varname
objs=model1.obj
data={'varnames':varnames,'objs':objs,'solutions':solutions}
df=pd.DataFrame(data)
df.to_excel('model1.xlsx',index=False)
end_time2 = time.time()
print('运行时间：', end_time2 - start_time)
print('对偶问题目标函数值：',model1.ObjVal)
print('约束个数',model1.NumConstrs)
print('变量个数：', model1.NumVars)
