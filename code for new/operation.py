import gurobipy as gp
from gurobipy import GRB
import numpy as np

def construct_model():
    from BasicParameter import readBP
    time_interval, T, S, L, bp, distance, time_,battery, OD, varc, normal, charge = readBP()
    model = gp.Model('IP')
    ####################################################################################################################################
    # 配置部分
    K={}
    Q={}
    for i in S:
        for t in T:
            K[i,t]=model.addVar(lb=charge[i,t],ub=charge[i,t],vtype=GRB.INTEGER,name='K[{},{}]'.format(i,t))
            Q[i,t]=model.addVar(lb=normal[i,t],ub=normal[i,t],vtype=GRB.INTEGER,name='Q[{},{}]'.format(i,t))
    # 下面是车辆部分
    # 定义弧
    x_SC_a = model.addVars(varc[0], lb=0, ub=bp['Kmax']+bp['Qmax'],vtype=GRB.INTEGER, name='x_a_SC')
    x_C_a = model.addVars(varc[1], lb=0, ub=bp['Kmax'],vtype=GRB.INTEGER, name='x_a_C')
    new=[]
    for i,t,l,j,t_,l_ in varc[2]:
        new.append(OD[i,j,t])
    x_M_a = model.addVars(varc[2], lb=0, ub=new,vtype=GRB.INTEGER, name='x_a_M')
    x_R_a = model.addVars(varc[3], lb=0, ub=bp['Fmax'],vtype=GRB.INTEGER, name='x_a_R')
    x_SK_a = model.addVars(varc[4], lb=0, ub=bp['Kmax']+bp['Qmax'],vtype=GRB.INTEGER, name='x_a_SK')
    x_W_a = model.addVars(varc[5], lb=0, ub=bp['Qmax'],vtype=GRB.INTEGER, name='x_a_W')
    x_D_a= model.addVars(varc[6],lb=0, ub=bp['Kmax'], vtype=GRB.INTEGER,name='x_a_D')
    for i, t, l, j, t_, l_ in varc[6]:
        if t not in T[4 * 2:4 * 2 + 4 * 3]:
            if len(T) > 60:
                if t not in T[4 * 10:4 * 10 + 4 * 5]:
                    x_D_a[i, t, l, j, t_, l_].ub = 0
            else:
                x_D_a[i, t, l, j, t_, l_].ub = 0
    x_ARC_a = [x_SC_a, x_M_a, x_C_a, x_R_a, x_SK_a,x_W_a,x_D_a]
    # 车辆相关约束条件
    model.addConstrs(
        gp.quicksum(x_D_a[i, t, l, i, t + 1, max(L[[abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L].index(min([abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L]))], bp['safe'])] for l in L[1:])+
         gp.quicksum(x_C_a[i, t, l, i, t + 1, min(L[[abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L].index(min([abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L]))], 1)] for l in L[:-1])
                     <=bp['Klimit']-(bp['Kmax']-charge[i,t]) for i in S for t in T[1:-1])
    model.addConstrs((x_SC_a[len(S), 0, 1, i, 1, 1] <= (K[i,0]+Q[i,0]) for i in S),name='station_capacity')
    model.addConstrs(
        (gp.quicksum(x_D_a[i, t, l, i, t + 1, max(L[[abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L].index(min([abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L]))], bp['safe'])] for l in L[1:])+
         gp.quicksum(x_C_a[i, t, l, i, t + 1, min(L[[abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L].index(min([abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L]))], 1)] for l in L[:-1])<=K[i,t]
         for i in S for t in T[1:-1]), name='charging')
    model.addConstrs(x_W_a.sum(i,t,'*',i,t+1,'*')-Q[i,t]<=0 for i in S for t in T[1:-1])
    model.addConstrs((x_M_a.sum(i, t, '*', j, t_, '*')- OD[i,j,t]<=0 for i, t, l, j, t_, l_ in varc[2]),name='OD_a')
    model.addConstr(gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= bp['Fmax'],
                    name='source_a')
    model.addConstrs((gp.quicksum(x_arc.sum(i, t, l, '*', '*', '*') for x_arc in x_ARC_a) - gp.quicksum(
        x_arc.sum('*', '*', '*', i, t, l) for x_arc in x_ARC_a)==0 for i in S for t in T for l in L),name='autonomous_flow')

    ####################################################################################################################################
    # 定义目标函数
    obj =bp['prmin']*gp.quicksum(
        x_M_a[i, t, l, j, t_, l_] * time_[i, j] * time_interval for i, t, l, j, t_, l_ in
        varc[2])+gp.quicksum(x_D_a[i,t,l,j,t_,l_]*time_interval*(bp['re']) for i,t,l,j,t_,l_ in varc[6]) - gp.quicksum(
        x_R_a[i, t, l, j, t_, l_] * time_[i, j] * time_interval * (bp['ce']) for i, t, l, j, t_, l_ in
        varc[3])-gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] * bp['ca'] for i in S)
    model.setObjective(obj, GRB.MAXIMIZE)
    model.update()
    # model.write('model file\linearized_model.lp')
    model.setParam('OutputFlag', False)

    model.Params.MIPGap=1.0E-06
    model.Params.TimeLimit =3600*2
    model.optimize()
    print('目标函数值：',model.objval)
    print('求解时间：',model.runtime)

    # print(model.objval)
    # print(gp.quicksum(
    #     (gp.quicksum((2**k)*z[k,i,t,l,j,t_,l_].x for k in range(n[i,j,t]))+(OD[i,j,t]-2**n[i,j,t]+1)*z[n[i,j,t],i,t,l,j,t_,l_].x) * time_[i, j] * time_interval for i, t, l, j, t_, l_ in
    #     varc[2]))
    # print(gp.quicksum(
    #     x_R_a[i, t, l, j, t_, l_].x * time_[i, j] * time_interval * (bp['ce']) for i, t, l, j, t_, l_ in
    #     varc[3]))
    # print(gp.quicksum(Q[i,t].x*bp['rou'] for i in S for t in T)*bp['cp']*time_interval)
    # print(gp.quicksum(K[i,t].x*bp['rou'] for i in S for t in T)*bp['cs']*time_interval)
    # return None, None
    return np.array(model.X),model.varname

sol,varnames=construct_model()


