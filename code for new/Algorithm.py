import gurobipy as gp
from gurobipy import GRB
import numpy as np
import time
import pandas as pd
def algorithm_start(points_x,points_y,M,num,sig,PD):
    from BasicParameter import readBP
    time_interval, T, S, L, bp, distance, time_, battery, OD, varc, normal, charge = readBP(PD)
    # OD = 0.75 * OD
    def MILP_model(pricemin,pricemax,xMa_lb,xMa_ub,FS_min_,FS_max_):
        epsilon = 1.0E-03
        model = gp.Model('IP')
        ####################################################################################################################################
        # 配置部分
        K = {}
        Q = {}
        for i in S:
            for t in T:
                K[i, t] = model.addVar(lb=0, ub=charge[i, t] / bp['rou'], vtype=GRB.CONTINUOUS,
                                       name='K[{},{}]'.format(i, t))
                Q[i, t] = model.addVar(lb=0, ub=normal[i, t] / bp['rou'], vtype=GRB.CONTINUOUS,
                                       name='Q[{},{}]'.format(i, t))
        # 下面是车辆部分
        # 定义弧
        x_SC_a = model.addVars(varc[0], lb=0, ub=bp['Kmax'] + bp['Qmax'], vtype=GRB.INTEGER, name='x_a_SC')
        x_C_a = model.addVars(varc[1], lb=0, ub=bp['Kmax'], vtype=GRB.INTEGER, name='x_a_C')
        new = []
        for i, t, l, j, t_, l_ in varc[2]:
            new.append(OD[i, j, t])
        if xMa_lb is None:
            if xMa_ub is None:
                x_M_a = model.addVars(varc[2], lb=0, ub=new, vtype=GRB.INTEGER, name='x_a_M')
        else:
            x_M_a = model.addVars(varc[2], lb=xMa_lb, ub=xMa_ub, vtype=GRB.INTEGER, name='x_a_M')
        x_R_a = model.addVars(varc[3], lb=0, ub=bp['Fmax'], vtype=GRB.INTEGER, name='x_a_R')
        x_SK_a = model.addVars(varc[4], lb=0, ub=bp['Kmax'] + bp['Qmax'], vtype=GRB.INTEGER, name='x_a_SK')
        x_W_a = model.addVars(varc[5], lb=0, ub=bp['Qmax'], vtype=GRB.INTEGER, name='x_a_W')
        x_D_a = model.addVars(varc[6], lb=0, ub=bp['Kmax'], vtype=GRB.INTEGER, name='x_a_D')
        for i, t, l, j, t_, l_ in varc[6]:
            if t not in T[4 * 2:4 * 2 + 4 * 3]:
                if t not in T[4 * 10:4 * 10 + 4 * 5]:
                    x_D_a[i, t, l, j, t_, l_].ub = 0
        x_ARC_a = [x_SC_a, x_M_a, x_C_a, x_R_a, x_SK_a, x_W_a, x_D_a]
        n = np.zeros((len(S), len(S), len(T)), dtype=int)
        for i in S:
            for j in S:
                for t in T:
                    n[i, j, t] = int(np.floor(np.log2(OD[i, j, t] + 1)))
        y = {(k, i, t, l, j, t_, l_): 0 for i, t, l, j, t_, l_ in varc[2] for k in range(n[i, j, t] + 1)}
        # ##############################
        pr = {(i, j, t): 0 for i, t, l, j, t_, l_ in varc[2]}
        sigma = -sig
        prmin = pricemin
        prmax = pricemax
        od={}
        for i, j, t in pr:
            od[i, j, t] = model.addVar(ub=OD[i, j, t], vtype=GRB.CONTINUOUS)
        od_floor = model.addVars(pr, vtype=GRB.INTEGER, name='od_floor')
        pr = model.addVars(pr, lb=prmin, ub=prmax, vtype=GRB.CONTINUOUS, name='pr')
        theta = {(i, j, t, m): (i, j, t) for i, t, l, j, t_, l_ in varc[2] for m in range(M)}
        lamda = {(i, j, t, m): (i, j, t) for i, t, l, j, t_, l_ in varc[2] for m in range(M)}
        theta = model.addVars(theta, vtype=GRB.CONTINUOUS, name='theta')
        lamda = model.addVars(lamda, vtype=GRB.BINARY, name='lamda')
        ####################################################################################################################################
        # 引入效用函数
        TC = {}
        MT = {}
        V = {}
        TC['a'] = {(i, j, t): pr[i, j, t] * time_[i, j]*time_interval for i, t, l, j, t_, l_ in varc[2]}
        MT['a'] = {(i, j, t): time_[i, j]*time_interval for i, t, l, j, t_, l_ in varc[2]}
        V['a'] = {(i, j, t): 0.4 * TC['a'][i, j, t] + 0.6 * MT['a'][i, j, t] for i, t, l, j, t_, l_ in varc[2]}
        model.addConstrs(V['a'][i, j, t] * sigma <= (od[i, j, t] / OD[i, j, t]) * 1 / points_x[m] + points_y[m] - 1 for
                         i, t, l, j, t_, l_ in varc[2] for m in range(M))
        model.addConstrs(
            gp.quicksum(theta[i, j, t, m] * points_y[m] for m in range(M)) <= V['a'][i, j, t] * sigma for i, t, l, j, t_, l_
            in varc[2])
        model.addConstrs(gp.quicksum(theta[i, j, t, m] * points_x[m] for m in range(M)) == (od[i, j, t] / OD[i, j, t]) for
                         i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(gp.quicksum(theta[i, j, t, m] for m in range(M)) == 1 for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs((gp.quicksum(lamda[i, j, t, m] for m in range(M - 1)) == 1 for i, t, l, j, t_, l_ in varc[2]),
                         name='lamdasum')
        model.addConstrs(theta[i, j, t, 0] <= lamda[i, j, t, 0] for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(
            theta[i, j, t, m] <= lamda[i, j, t, m - 1] + lamda[i, j, t, m] for i, t, l, j, t_, l_ in varc[2] for m in
            range(1, M - 1))
        model.addConstrs(theta[i, j, t, M - 1] <= lamda[i, j, t, M - 2] for i, t, l, j, t_, l_ in varc[2])
        z = model.addVars(y, vtype=GRB.CONTINUOUS, name='z')
        y = model.addVars(y, vtype=GRB.BINARY, name='y')
        model.addConstrs(
            (x_M_a[i, t, l, j, t_, l_] == gp.quicksum((2 ** k) * y[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                        OD[i, j, t] - 2 ** n[i, j, t] + 1) * y[n[i, j, t], i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in
            varc[2]),name='ArcDecomposition')
        model.addConstrs(
            (z[k, i, t, l, j, t_, l_] <= pr[i, j, t] for i, t, l, j, t_, l_ in varc[2] for k in range(n[i, j, t] + 1)),name='price1')
        model.addConstrs(
            (z[k, i, t, l, j, t_, l_] <= bp['prmax'] * y[k, i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in varc[2] for k in
            range(n[i, j, t] + 1)),name='price2')
        model.addConstrs(
            (pr[i, j, t] + bp['prmax'] * (y[k, i, t, l, j, t_, l_] - 1) <= z[k, i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in
            varc[2] for k in range(n[i, j, t] + 1)),name='price3')
        ####################################################################################################################################
        # 车辆相关约束条件
        model.addConstrs(
            gp.quicksum(x_D_a[i, t, l, i, t + 1, max(L[[abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L].index(min([abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L]))], bp['safe'])] for l in L[1:])+
             gp.quicksum(x_C_a[i, t, l, i, t + 1, min(L[[abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L].index(min([abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L]))], 1)] for l in L[:-1])
                         <=bp['Klimit']-(bp['Kmax']-charge[i,t]) for i in S for t in T[1:-1])
        model.addConstrs((x_SC_a[len(S), 0, 1, i, 1, 1] <= (K[i, 0] + Q[i, 0]) * bp['rou'] for i in S),
                         name='station_capacity')
        model.addConstrs(
            (gp.quicksum(x_D_a[i, t, l, i, t + 1, max(L[[abs(l - time_interval * bp['normal_charging_rate'] - s) for s in
                                                         L].index(
                min([abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L]))], bp['safe'])] for l in L[1:]) +
             gp.quicksum(x_C_a[i, t, l, i, t + 1, min(L[[abs(l + time_interval * bp['normal_charging_rate'] - s) for s in
                                                         L].index(
                 min([abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L]))], 1)] for l in L[:-1]) <= K[
                 i, t] * bp['rou']
             for i in S for t in T[1:-1]), name='charging')
        model.addConstrs(x_W_a.sum(i, t, '*', i, t + 1, '*') - Q[i, t] * bp['rou'] <= 0 for i in S for t in T[1:-1])
        model.addConstrs(od_floor[i, j, t] <= od[i, j, t] for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(od[i, j, t] <= od_floor[i, j, t] + 1 - epsilon for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs((x_M_a.sum(i, t, '*', j, t_, '*') - od_floor[i, j, t] <= 0 for i, t, l, j, t_, l_ in varc[2]),
                         name='OD_a')
        model.addConstr(gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= bp['Fmax'],
                        name='source_a')
        model.addConstrs((gp.quicksum(x_arc.sum(i, t, l, '*', '*', '*') for x_arc in x_ARC_a) - gp.quicksum(
            x_arc.sum('*', '*', '*', i, t, l) for x_arc in x_ARC_a) == 0 for i in S for t in T for l in L),
                         name='autonomous_flow')
        # model.setParam('OutputFlag', False)
        model.Params.MIPGAP=5.0E-04
        # model.Params.TimeLimit = 2400
        if FS_max_ is not None:
            if FS_min_ is not None:
                model.addConstr(gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= FS_min_,
                                name='source_min')
                model.addConstr(FS_max_-gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= 0,
                                name='source_max')
                model.Params.MIPGap = 1.5E-02
                model.Params.TimeLimit = 7200
        error=0.0089
        gamma=error/np.sum(charge)/2
        ####################################################################################################################################
        # 定义目标函数
        if FS_max_ is not None:
            if FS_min_ is not None:
                obj = gp.quicksum(
                    (gp.quicksum((2 ** k) * z[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                            OD[i, j, t] - 2 ** n[i, j, t] + 1) * z[n[i, j, t], i, t, l, j, t_, l_]) * time_[
                        i, j] * time_interval for i, t, l, j, t_, l_ in
                    varc[2]) + gp.quicksum(
                    x_D_a[i, t, l, j, t_, l_] * time_interval * (bp['re']+l*gamma) for i, t, l, j, t_, l_ in varc[6]) - gp.quicksum(
                    x_R_a[i, t, l, j, t_, l_] * time_[i, j] * time_interval * (bp['ce']) for i, t, l, j, t_, l_ in
                    varc[3]) - gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] * bp['ca'] for i in S) - gp.quicksum(
                    Q[i, t] * bp['rou'] for i in S for t in T) * bp['cp'] * time_interval - gp.quicksum(
                    K[i, t] * bp['rou'] for i in S for t in T) * bp['cs'] * time_interval
        else:
            obj = gp.quicksum(
                (gp.quicksum((2 ** k) * z[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                            OD[i, j, t] - 2 ** n[i, j, t] + 1) * z[n[i, j, t], i, t, l, j, t_, l_]) * time_[
                    i, j] * time_interval for i, t, l, j, t_, l_ in
                varc[2]) + gp.quicksum(
                x_D_a[i, t, l, j, t_, l_] * time_interval * (bp['re']) for i, t, l, j, t_, l_ in varc[6]) - gp.quicksum(
                x_R_a[i, t, l, j, t_, l_] * time_[i, j] * time_interval * (bp['ce']) for i, t, l, j, t_, l_ in
                varc[3]) - gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] * bp['ca'] for i in S) - gp.quicksum(
                Q[i, t] * bp['rou'] for i in S for t in T) * bp['cp'] * time_interval - gp.quicksum(
                K[i, t] * bp['rou'] for i in S for t in T) * bp['cs'] * time_interval
        model.setObjective(obj, GRB.MAXIMIZE)
        model.update()


        # model.Params.MIPGap = 1.0E-03
        # model.Params.TimeLimit = 2400
        # model.Params.TimeLimit = 3600 * 2
        # model.Params.Outputflag = 0

        model.optimize()
        _time_=model.runtime
        FS=0
        x_M_a_ = []
        # Arc_indices=[]
        od_floor_={}
        # price123=[[],[],[]]
        for i,t,l,j,t_,l_ in varc[2]:
            od_floor_[i,j,t]=od_floor[i,j,t].X
            # for k in range(n[i, j, t] + 1):
            #     price123[0].append(model.getConstrByName('price1[{},{},{},{},{},{},{}]'.format(i,t,l,j,t_,l_,k)).index)
            #     price123[1].append(model.getConstrByName('price2[{},{},{},{},{},{},{}]'.format(i, t, l, j, t_, l_,k)).index)
            #     price123[2].append(model.getConstrByName('price3[{},{},{},{},{},{},{}]'.format(i, t, l, j, t_, l_,k)).index)
        for i,t,l,j,t_,l_ in varc[2]:
            if od_floor[i,j,t].X>0:
                x_M_a_.append(x_M_a[i,t,l,j,t_,l_].X)
                # Arc_indices.append(model.getConstrByName('ArcDecomposition[{},{},{},{},{},{}]'.format(i,t,l,j,t_,l_)).index)
            else:
                x_M_a_.append(-1)
        # for i, t, l, j, t_, l_ in varc[2]:
        #     x_M_a_.append(x_M_a[i, t, l, j, t_, l_].X)
        for i, t, l, j, t_, l_ in varc[0]:
            FS+=x_SC_a[i, t, l, j, t_, l_].X
        return np.array(model.X), model.varname, np.array(list(od_floor_.values())), np.array(x_M_a_),new,FS,_time_,model.objval
            # ,price123,Arc_indices
    # print('\nprmin模型\n')
    sol_min,varnames_min,od_floor_min,xMa_min,new,FS_min,time1,_=MILP_model(bp['prmin'],bp['prmin'],None,None,None,None)
    # print('\nprmax模型\n')
    sol_max,varnames_max,od_floor_max,xMa_max,new,FS_max,time2,_=MILP_model(bp['prmax'],bp['prmax'],None,None,None,None)
    start=time.time()
    delta_sigma=1000
    eta=0.9
    # 调整价格变量上下界
    lb=np.zeros_like(od_floor_min)
    ub=np.zeros_like(od_floor_max)
    condition1= od_floor_min>od_floor_max
    condition2= od_floor_min==od_floor_max
    condition3= od_floor_min==0
    condition4= od_floor_min>0
    lb[np.where(condition1)]=bp['prmin']
    ub[np.where(condition1)]=bp['prmax']
    lb[np.where(np.logical_and(condition2,condition3))]=bp['prmin']
    ub[np.where(np.logical_and(condition2,condition3))]=bp['prmin']
    lb[np.where(np.logical_and(condition2,condition4))]=bp['prmax']
    ub[np.where(np.logical_and(condition2,condition4))]=bp['prmax']

    # 调整服务弧上下界
    xMa_lb=np.zeros_like(xMa_min)
    xMa_ub=np.array(new)
    condition5= xMa_min==xMa_max
    condition6= xMa_min!=-1
    xMa_lb[np.where(np.logical_and(condition5,condition6))]=xMa_min[np.where(np.logical_and(condition5,condition6))]
    xMa_ub[np.where(np.logical_and(condition5,condition6))]=xMa_max[np.where(np.logical_and(condition5,condition6))]
    time3=0
    tmp_time=0
    while True:
        FS_min_=FS_min+delta_sigma
        FS_max_=FS_max-delta_sigma
        tmp_time+=time3+time.time()-start
        sol,varnames,_,_,_,FS,time3,objval=MILP_model(lb,ub,xMa_lb,xMa_ub,FS_min_,FS_max_)
        start=time.time()
        condition7= FS==FS_min_
        condition8= FS==FS_max_
        if np.logical_or(condition7,condition8):
            FS_min=FS
            FS_max=FS
            delta_sigma=int(max(1,eta*delta_sigma))
        else:
            break
    print('目标函数值：',objval)
    print('求解时间：',time1+time2+tmp_time+time3+time.time()-start)
    df = pd.DataFrame({'varnames': varnames, 'solotion': sol})
    writer = pd.ExcelWriter('computational results[{}].xlsx'.format(num))
    df.to_excel(writer, index=False)
    writer._save()

def algorithm_start1(points_x,points_y,M,num,sig):
    from BasicParameter import readBP
    time_interval, T, S, L, bp, distance, time_, battery, OD, varc, normal, charge = readBP()
    # OD = 0.75 * OD
    def MILP_model(pricemin,pricemax,xMa_lb,xMa_ub,FS_min_,FS_max_):
        epsilon = 1.0E-03
        model = gp.Model('IP')
        ####################################################################################################################################
        # 配置部分
        K = {}
        Q = {}
        for i in S:
            for t in T:
                K[i, t] = model.addVar(lb=0, ub=charge[i, t] / bp['rou'], vtype=GRB.CONTINUOUS,
                                       name='K[{},{}]'.format(i, t))
                Q[i, t] = model.addVar(lb=0, ub=normal[i, t] / bp['rou'], vtype=GRB.CONTINUOUS,
                                       name='Q[{},{}]'.format(i, t))
        # 下面是车辆部分
        # 定义弧
        x_SC_a = model.addVars(varc[0], lb=0, ub=bp['Kmax'] + bp['Qmax'], vtype=GRB.INTEGER, name='x_a_SC')
        x_C_a = model.addVars(varc[1], lb=0, ub=bp['Kmax'], vtype=GRB.INTEGER, name='x_a_C')
        new = []
        for i, t, l, j, t_, l_ in varc[2]:
            new.append(OD[i, j, t])
        if xMa_lb is None:
            if xMa_ub is None:
                x_M_a = model.addVars(varc[2], lb=0, ub=new, vtype=GRB.INTEGER, name='x_a_M')
        else:
            x_M_a = model.addVars(varc[2], lb=xMa_lb, ub=xMa_ub, vtype=GRB.INTEGER, name='x_a_M')
        x_R_a = model.addVars(varc[3], lb=0, ub=bp['Fmax'], vtype=GRB.INTEGER, name='x_a_R')
        x_SK_a = model.addVars(varc[4], lb=0, ub=bp['Kmax'] + bp['Qmax'], vtype=GRB.INTEGER, name='x_a_SK')
        x_W_a = model.addVars(varc[5], lb=0, ub=bp['Qmax'], vtype=GRB.INTEGER, name='x_a_W')
        x_D_a = model.addVars(varc[6], lb=0, ub=bp['Kmax'], vtype=GRB.INTEGER, name='x_a_D')
        for i, t, l, j, t_, l_ in varc[6]:
            if t not in T[4 * 2:4 * 2 + 4 * 3]:
                    x_D_a[i, t, l, j, t_, l_].ub = 0
        x_ARC_a = [x_SC_a, x_M_a, x_C_a, x_R_a, x_SK_a, x_W_a, x_D_a]
        n = np.zeros((len(S), len(S), len(T)), dtype=int)
        for i in S:
            for j in S:
                for t in T:
                    n[i, j, t] = int(np.floor(np.log2(OD[i, j, t] + 1)))
        y = {(k, i, t, l, j, t_, l_): 0 for i, t, l, j, t_, l_ in varc[2] for k in range(n[i, j, t] + 1)}
        # ##############################
        pr = {(i, j, t): 0 for i, t, l, j, t_, l_ in varc[2]}
        sigma = -sig
        prmin = pricemin
        prmax = pricemax
        od={}
        for i, j, t in pr:
            od[i, j, t] = model.addVar(ub=OD[i, j, t], vtype=GRB.CONTINUOUS)
        od_floor = model.addVars(pr, vtype=GRB.INTEGER, name='od_floor')
        pr = model.addVars(pr, lb=prmin, ub=prmax, vtype=GRB.CONTINUOUS, name='pr')
        theta = {(i, j, t, m): (i, j, t) for i, t, l, j, t_, l_ in varc[2] for m in range(M)}
        lamda = {(i, j, t, m): (i, j, t) for i, t, l, j, t_, l_ in varc[2] for m in range(M)}
        theta = model.addVars(theta, vtype=GRB.CONTINUOUS, name='theta')
        lamda = model.addVars(lamda, vtype=GRB.BINARY, name='lamda')
        ####################################################################################################################################
        # 引入效用函数
        TC = {}
        MT = {}
        V = {}
        TC['a'] = {(i, j, t): pr[i, j, t] * time_[i, j]*time_interval for i, t, l, j, t_, l_ in varc[2]}
        MT['a'] = {(i, j, t): time_[i, j]*time_interval for i, t, l, j, t_, l_ in varc[2]}
        V['a'] = {(i, j, t): 0.4 * TC['a'][i, j, t] + 0.6 * MT['a'][i, j, t] for i, t, l, j, t_, l_ in varc[2]}
        model.addConstrs(V['a'][i, j, t] * sigma <= (od[i, j, t] / OD[i, j, t]) * 1 / points_x[m] + points_y[m] - 1 for
                         i, t, l, j, t_, l_ in varc[2] for m in range(M))
        model.addConstrs(
            gp.quicksum(theta[i, j, t, m] * points_y[m] for m in range(M)) <= V['a'][i, j, t] * sigma for i, t, l, j, t_, l_
            in varc[2])
        model.addConstrs(gp.quicksum(theta[i, j, t, m] * points_x[m] for m in range(M)) == (od[i, j, t] / OD[i, j, t]) for
                         i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(gp.quicksum(theta[i, j, t, m] for m in range(M)) == 1 for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs((gp.quicksum(lamda[i, j, t, m] for m in range(M - 1)) == 1 for i, t, l, j, t_, l_ in varc[2]),
                         name='lamdasum')
        model.addConstrs(theta[i, j, t, 0] <= lamda[i, j, t, 0] for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(
            theta[i, j, t, m] <= lamda[i, j, t, m - 1] + lamda[i, j, t, m] for i, t, l, j, t_, l_ in varc[2] for m in
            range(1, M - 1))
        model.addConstrs(theta[i, j, t, M - 1] <= lamda[i, j, t, M - 2] for i, t, l, j, t_, l_ in varc[2])
        z = model.addVars(y, vtype=GRB.CONTINUOUS, name='z')
        y = model.addVars(y, vtype=GRB.BINARY, name='y')
        model.addConstrs(
            (x_M_a[i, t, l, j, t_, l_] == gp.quicksum((2 ** k) * y[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                        OD[i, j, t] - 2 ** n[i, j, t] + 1) * y[n[i, j, t], i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in
            varc[2]),name='ArcDecomposition')
        model.addConstrs(
            (z[k, i, t, l, j, t_, l_] <= pr[i, j, t] for i, t, l, j, t_, l_ in varc[2] for k in range(n[i, j, t] + 1)),name='price1')
        model.addConstrs(
            (z[k, i, t, l, j, t_, l_] <= bp['prmax'] * y[k, i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in varc[2] for k in
            range(n[i, j, t] + 1)),name='price2')
        model.addConstrs(
            (pr[i, j, t] + bp['prmax'] * (y[k, i, t, l, j, t_, l_] - 1) <= z[k, i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in
            varc[2] for k in range(n[i, j, t] + 1)),name='price3')
        ####################################################################################################################################
        # 车辆相关约束条件
        model.addConstrs(
            gp.quicksum(x_D_a[i, t, l, i, t + 1, max(L[[abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L].index(min([abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L]))], bp['safe'])] for l in L[1:])+
             gp.quicksum(x_C_a[i, t, l, i, t + 1, min(L[[abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L].index(min([abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L]))], 1)] for l in L[:-1])
                         <=bp['Klimit']-(bp['Kmax']-charge[i,t]) for i in S for t in T[1:-1])
        model.addConstrs((x_SC_a[len(S), 0, 1, i, 1, 1] <= (K[i, 0] + Q[i, 0]) * bp['rou'] for i in S),
                         name='station_capacity')
        model.addConstrs(
            (gp.quicksum(x_D_a[i, t, l, i, t + 1, max(L[[abs(l - time_interval * bp['normal_charging_rate'] - s) for s in
                                                         L].index(
                min([abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L]))], bp['safe'])] for l in L[1:]) +
             gp.quicksum(x_C_a[i, t, l, i, t + 1, min(L[[abs(l + time_interval * bp['normal_charging_rate'] - s) for s in
                                                         L].index(
                 min([abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L]))], 1)] for l in L[:-1]) <= K[
                 i, t] * bp['rou']
             for i in S for t in T[1:-1]), name='charging')
        model.addConstrs(x_W_a.sum(i, t, '*', i, t + 1, '*') - Q[i, t] * bp['rou'] <= 0 for i in S for t in T[1:-1])
        model.addConstrs(od_floor[i, j, t] <= od[i, j, t] for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(od[i, j, t] <= od_floor[i, j, t] + 1 - epsilon for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs((x_M_a.sum(i, t, '*', j, t_, '*') - od_floor[i, j, t] <= 0 for i, t, l, j, t_, l_ in varc[2]),
                         name='OD_a')
        model.addConstr(gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= bp['Fmax'],
                        name='source_a')
        model.addConstrs((gp.quicksum(x_arc.sum(i, t, l, '*', '*', '*') for x_arc in x_ARC_a) - gp.quicksum(
            x_arc.sum('*', '*', '*', i, t, l) for x_arc in x_ARC_a) == 0 for i in S for t in T for l in L),
                         name='autonomous_flow')
        model.setParam('OutputFlag', False)
        model.Params.MIPGAP=1.0E-04
        # model.Params.TimeLimit = 2400
        if FS_max_ is not None:
            if FS_min_ is not None:
                model.addConstr(gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= FS_min_,
                                name='source_min')
                model.addConstr(FS_max_-gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= 0,
                                name='source_max')
                model.Params.MIPGap = 1.0E-03
                model.Params.TimeLimit = 7200
        error=0.0089
        gamma=error/np.sum(charge)/2
        ####################################################################################################################################
        # 定义目标函数
        if FS_max_ is not None:
            if FS_min_ is not None:
                obj = gp.quicksum(
                    (gp.quicksum((2 ** k) * z[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                            OD[i, j, t] - 2 ** n[i, j, t] + 1) * z[n[i, j, t], i, t, l, j, t_, l_]) * time_[
                        i, j] * time_interval for i, t, l, j, t_, l_ in
                    varc[2]) + gp.quicksum(
                    x_D_a[i, t, l, j, t_, l_] * time_interval * (bp['re']+l*gamma) for i, t, l, j, t_, l_ in varc[6]) - gp.quicksum(
                    x_R_a[i, t, l, j, t_, l_] * time_[i, j] * time_interval * (bp['ce']) for i, t, l, j, t_, l_ in
                    varc[3]) - gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] * bp['ca'] for i in S) - gp.quicksum(
                    Q[i, t] * bp['rou'] for i in S for t in T) * bp['cp'] * time_interval - gp.quicksum(
                    K[i, t] * bp['rou'] for i in S for t in T) * bp['cs'] * time_interval
        else:
            obj = gp.quicksum(
                (gp.quicksum((2 ** k) * z[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                            OD[i, j, t] - 2 ** n[i, j, t] + 1) * z[n[i, j, t], i, t, l, j, t_, l_]) * time_[
                    i, j] * time_interval for i, t, l, j, t_, l_ in
                varc[2]) + gp.quicksum(
                x_D_a[i, t, l, j, t_, l_] * time_interval * (bp['re']) for i, t, l, j, t_, l_ in varc[6]) - gp.quicksum(
                x_R_a[i, t, l, j, t_, l_] * time_[i, j] * time_interval * (bp['ce']) for i, t, l, j, t_, l_ in
                varc[3]) - gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] * bp['ca'] for i in S) - gp.quicksum(
                Q[i, t] * bp['rou'] for i in S for t in T) * bp['cp'] * time_interval - gp.quicksum(
                K[i, t] * bp['rou'] for i in S for t in T) * bp['cs'] * time_interval
        model.setObjective(obj, GRB.MAXIMIZE)
        model.update()


        # model.Params.MIPGap = 1.0E-03
        # model.Params.TimeLimit = 2400
        # model.Params.TimeLimit = 3600 * 2
        # model.Params.Outputflag = 0

        model.optimize()
        _time_=model.runtime
        FS=0
        x_M_a_ = []
        # Arc_indices=[]
        od_floor_={}
        # price123=[[],[],[]]
        for i,t,l,j,t_,l_ in varc[2]:
            od_floor_[i,j,t]=od_floor[i,j,t].X
            # for k in range(n[i, j, t] + 1):
            #     price123[0].append(model.getConstrByName('price1[{},{},{},{},{},{},{}]'.format(i,t,l,j,t_,l_,k)).index)
            #     price123[1].append(model.getConstrByName('price2[{},{},{},{},{},{},{}]'.format(i, t, l, j, t_, l_,k)).index)
            #     price123[2].append(model.getConstrByName('price3[{},{},{},{},{},{},{}]'.format(i, t, l, j, t_, l_,k)).index)
        for i,t,l,j,t_,l_ in varc[2]:
            if od_floor[i,j,t].X>0:
                x_M_a_.append(x_M_a[i,t,l,j,t_,l_].X)
                # Arc_indices.append(model.getConstrByName('ArcDecomposition[{},{},{},{},{},{}]'.format(i,t,l,j,t_,l_)).index)
            else:
                x_M_a_.append(-1)
        # for i, t, l, j, t_, l_ in varc[2]:
        #     x_M_a_.append(x_M_a[i, t, l, j, t_, l_].X)
        for i, t, l, j, t_, l_ in varc[0]:
            FS+=x_SC_a[i, t, l, j, t_, l_].X
        return np.array(model.X), model.varname, np.array(list(od_floor_.values())), np.array(x_M_a_),new,FS,_time_,model.objval
            # ,price123,Arc_indices
    # print('\nprmin模型\n')
    sol_min,varnames_min,od_floor_min,xMa_min,new,FS_min,time1,_=MILP_model(bp['prmin'],bp['prmin'],None,None,None,None)
    # print('\nprmax模型\n')
    sol_max,varnames_max,od_floor_max,xMa_max,new,FS_max,time2,_=MILP_model(bp['prmax'],bp['prmax'],None,None,None,None)
    start=time.time()
    delta_sigma=100
    eta=0.9
    # 调整价格变量上下界
    lb=np.zeros_like(od_floor_min)
    ub=np.zeros_like(od_floor_max)
    condition1= od_floor_min>od_floor_max
    condition2= od_floor_min==od_floor_max
    condition3= od_floor_min==0
    condition4= od_floor_min>0
    lb[np.where(condition1)]=bp['prmin']
    ub[np.where(condition1)]=bp['prmax']
    lb[np.where(np.logical_and(condition2,condition3))]=bp['prmin']
    ub[np.where(np.logical_and(condition2,condition3))]=bp['prmin']
    lb[np.where(np.logical_and(condition2,condition4))]=bp['prmax']
    ub[np.where(np.logical_and(condition2,condition4))]=bp['prmax']

    # 调整服务弧上下界
    xMa_lb=np.zeros_like(xMa_min)
    xMa_ub=np.array(new)
    condition5= xMa_min==xMa_max
    condition6= xMa_min!=-1
    xMa_lb[np.where(np.logical_and(condition5,condition6))]=xMa_min[np.where(np.logical_and(condition5,condition6))]
    xMa_ub[np.where(np.logical_and(condition5,condition6))]=xMa_max[np.where(np.logical_and(condition5,condition6))]
    time3=0
    tmp_time=0
    while True:
        FS_min_=FS_min+delta_sigma
        FS_max_=FS_max-delta_sigma
        tmp_time+=time3+time.time()-start
        sol,varnames,_,_,_,FS,time3,objval=MILP_model(lb,ub,xMa_lb,xMa_ub,FS_min_,FS_max_)
        start=time.time()
        condition7= FS==FS_min_
        condition8= FS==FS_max_
        if np.logical_or(condition7,condition8):
            FS_min=FS
            FS_max=FS
            delta_sigma=int(max(1,eta*delta_sigma))
        else:
            break
    print('目标函数值：',objval)
    print('求解时间：',time1+time2+tmp_time+time3+time.time()-start)
    df = pd.DataFrame({'varnames': varnames, 'solotion': sol})
    # writer = pd.ExcelWriter('computational results[{}].xlsx'.format(num))
    # df.to_excel(writer, index=False)
    # writer._save()
    df.to_csv('computational results[{}].csv'.format(num))

def algorithm_start2(points_x,points_y,M,num,sig):
    from BasicParameter import readBP
    time_interval, T, S, L, bp, distance, time_, battery, OD, varc, normal, charge = readBP()
    # OD = 0.75 * OD
    def MILP_model(pricemin,pricemax,xMa_lb,xMa_ub,FS_min_,FS_max_):
        epsilon = 1.0E-03
        model = gp.Model('IP')
        ####################################################################################################################################
        # 配置部分
        K = {}
        Q = {}
        for i in S:
            for t in T:
                K[i, t] = model.addVar(lb=0, ub=charge[i, t] / bp['rou'], vtype=GRB.CONTINUOUS,
                                       name='K[{},{}]'.format(i, t))
                Q[i, t] = model.addVar(lb=0, ub=normal[i, t] / bp['rou'], vtype=GRB.CONTINUOUS,
                                       name='Q[{},{}]'.format(i, t))
        # 下面是车辆部分
        # 定义弧
        x_SC_a = model.addVars(varc[0], lb=0, ub=bp['Kmax'] + bp['Qmax'], vtype=GRB.INTEGER, name='x_a_SC')
        x_C_a = model.addVars(varc[1], lb=0, ub=bp['Kmax'], vtype=GRB.INTEGER, name='x_a_C')
        new = []
        for i, t, l, j, t_, l_ in varc[2]:
            new.append(OD[i, j, t])
        if xMa_lb is None:
            if xMa_ub is None:
                x_M_a = model.addVars(varc[2], lb=0, ub=new, vtype=GRB.INTEGER, name='x_a_M')
        else:
            x_M_a = model.addVars(varc[2], lb=xMa_lb, ub=xMa_ub, vtype=GRB.INTEGER, name='x_a_M')
        x_R_a = model.addVars(varc[3], lb=0, ub=bp['Fmax'], vtype=GRB.INTEGER, name='x_a_R')
        x_SK_a = model.addVars(varc[4], lb=0, ub=bp['Kmax'] + bp['Qmax'], vtype=GRB.INTEGER, name='x_a_SK')
        x_W_a = model.addVars(varc[5], lb=0, ub=bp['Qmax'], vtype=GRB.INTEGER, name='x_a_W')
        x_D_a = model.addVars(varc[6], lb=0, ub=bp['Kmax'], vtype=GRB.INTEGER, name='x_a_D')
        for i, t, l, j, t_, l_ in varc[6]:
            if t not in T[4 * 2:4 * 2 + 4 * 3]:
                    x_D_a[i, t, l, j, t_, l_].ub = 0
        x_ARC_a = [x_SC_a, x_M_a, x_C_a, x_R_a, x_SK_a, x_W_a, x_D_a]
        n = np.zeros((len(S), len(S), len(T)), dtype=int)
        for i in S:
            for j in S:
                for t in T:
                    n[i, j, t] = int(np.floor(np.log2(OD[i, j, t] + 1)))
        y = {(k, i, t, l, j, t_, l_): 0 for i, t, l, j, t_, l_ in varc[2] for k in range(n[i, j, t] + 1)}
        # ##############################
        pr = {(i, j, t): 0 for i, t, l, j, t_, l_ in varc[2]}
        sigma = -sig
        prmin = pricemin
        prmax = pricemax
        od={}
        for i, j, t in pr:
            od[i, j, t] = model.addVar(ub=OD[i, j, t], vtype=GRB.CONTINUOUS)
        od_floor = model.addVars(pr, vtype=GRB.INTEGER, name='od_floor')
        pr = model.addVars(pr, lb=prmin, ub=prmax, vtype=GRB.CONTINUOUS, name='pr')
        theta = {(i, j, t, m): (i, j, t) for i, t, l, j, t_, l_ in varc[2] for m in range(M)}
        lamda = {(i, j, t, m): (i, j, t) for i, t, l, j, t_, l_ in varc[2] for m in range(M)}
        theta = model.addVars(theta, vtype=GRB.CONTINUOUS, name='theta')
        lamda = model.addVars(lamda, vtype=GRB.BINARY, name='lamda')
        ####################################################################################################################################
        # 引入效用函数
        TC = {}
        MT = {}
        V = {}
        TC['a'] = {(i, j, t): pr[i, j, t] * time_[i, j]*time_interval for i, t, l, j, t_, l_ in varc[2]}
        MT['a'] = {(i, j, t): time_[i, j]*time_interval for i, t, l, j, t_, l_ in varc[2]}
        V['a'] = {(i, j, t): 0.4 * TC['a'][i, j, t] + 0.6 * MT['a'][i, j, t] for i, t, l, j, t_, l_ in varc[2]}
        model.addConstrs(V['a'][i, j, t] * sigma <= (od[i, j, t] / OD[i, j, t]) * 1 / points_x[m] + points_y[m] - 1 for
                         i, t, l, j, t_, l_ in varc[2] for m in range(M))
        model.addConstrs(
            gp.quicksum(theta[i, j, t, m] * points_y[m] for m in range(M)) <= V['a'][i, j, t] * sigma for i, t, l, j, t_, l_
            in varc[2])
        model.addConstrs(gp.quicksum(theta[i, j, t, m] * points_x[m] for m in range(M)) == (od[i, j, t] / OD[i, j, t]) for
                         i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(gp.quicksum(theta[i, j, t, m] for m in range(M)) == 1 for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs((gp.quicksum(lamda[i, j, t, m] for m in range(M - 1)) == 1 for i, t, l, j, t_, l_ in varc[2]),
                         name='lamdasum')
        model.addConstrs(theta[i, j, t, 0] <= lamda[i, j, t, 0] for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(
            theta[i, j, t, m] <= lamda[i, j, t, m - 1] + lamda[i, j, t, m] for i, t, l, j, t_, l_ in varc[2] for m in
            range(1, M - 1))
        model.addConstrs(theta[i, j, t, M - 1] <= lamda[i, j, t, M - 2] for i, t, l, j, t_, l_ in varc[2])
        z = model.addVars(y, vtype=GRB.CONTINUOUS, name='z')
        y = model.addVars(y, vtype=GRB.BINARY, name='y')
        model.addConstrs(
            (x_M_a[i, t, l, j, t_, l_] == gp.quicksum((2 ** k) * y[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                        OD[i, j, t] - 2 ** n[i, j, t] + 1) * y[n[i, j, t], i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in
            varc[2]),name='ArcDecomposition')
        model.addConstrs(
            (z[k, i, t, l, j, t_, l_] <= pr[i, j, t] for i, t, l, j, t_, l_ in varc[2] for k in range(n[i, j, t] + 1)),name='price1')
        model.addConstrs(
            (z[k, i, t, l, j, t_, l_] <= bp['prmax'] * y[k, i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in varc[2] for k in
            range(n[i, j, t] + 1)),name='price2')
        model.addConstrs(
            (pr[i, j, t] + bp['prmax'] * (y[k, i, t, l, j, t_, l_] - 1) <= z[k, i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in
            varc[2] for k in range(n[i, j, t] + 1)),name='price3')
        ####################################################################################################################################
        # 车辆相关约束条件
        model.addConstrs(
            gp.quicksum(x_D_a[i, t, l, i, t + 1, max(L[[abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L].index(min([abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L]))], bp['safe'])] for l in L[1:])+
             gp.quicksum(x_C_a[i, t, l, i, t + 1, min(L[[abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L].index(min([abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L]))], 1)] for l in L[:-1])
                         <=bp['Klimit']-(bp['Kmax']-charge[i,t]) for i in S for t in T[1:-1])
        model.addConstrs((x_SC_a[len(S), 0, 1, i, 1, 1] <= (K[i, 0] + Q[i, 0]) * bp['rou'] for i in S),
                         name='station_capacity')
        model.addConstrs(
            (gp.quicksum(x_D_a[i, t, l, i, t + 1, max(L[[abs(l - time_interval * bp['normal_charging_rate'] - s) for s in
                                                         L].index(
                min([abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L]))], bp['safe'])] for l in L[1:]) +
             gp.quicksum(x_C_a[i, t, l, i, t + 1, min(L[[abs(l + time_interval * bp['normal_charging_rate'] - s) for s in
                                                         L].index(
                 min([abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L]))], 1)] for l in L[:-1]) <= K[
                 i, t] * bp['rou']
             for i in S for t in T[1:-1]), name='charging')
        model.addConstrs(x_W_a.sum(i, t, '*', i, t + 1, '*') - Q[i, t] * bp['rou'] <= 0 for i in S for t in T[1:-1])
        model.addConstrs(od_floor[i, j, t] <= od[i, j, t] for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(od[i, j, t] <= od_floor[i, j, t] + 1 - epsilon for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs((x_M_a.sum(i, t, '*', j, t_, '*') - od_floor[i, j, t] <= 0 for i, t, l, j, t_, l_ in varc[2]),
                         name='OD_a')
        model.addConstr(gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= bp['Fmax'],
                        name='source_a')
        model.addConstrs((gp.quicksum(x_arc.sum(i, t, l, '*', '*', '*') for x_arc in x_ARC_a) - gp.quicksum(
            x_arc.sum('*', '*', '*', i, t, l) for x_arc in x_ARC_a) == 0 for i in S for t in T for l in L),
                         name='autonomous_flow')
        model.setParam('OutputFlag', False)
        model.Params.MIPGAP=1.0E-04
        # model.Params.TimeLimit = 2400
        if FS_max_ is not None:
            if FS_min_ is not None:
                model.addConstr(gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= FS_min_,
                                name='source_min')
                model.addConstr(FS_max_-gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= 0,
                                name='source_max')
                model.Params.MIPGap = 1.0E-03
                model.Params.TimeLimit = 7200
        error=0.0089
        gamma=error/np.sum(charge)/2
        ####################################################################################################################################
        # 定义目标函数
        if FS_max_ is not None:
            if FS_min_ is not None:
                obj = gp.quicksum(
                    (gp.quicksum((2 ** k) * z[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                            OD[i, j, t] - 2 ** n[i, j, t] + 1) * z[n[i, j, t], i, t, l, j, t_, l_]) * time_[
                        i, j] * time_interval for i, t, l, j, t_, l_ in
                    varc[2]) + gp.quicksum(
                    x_D_a[i, t, l, j, t_, l_] * time_interval * (bp['re']+l*gamma) for i, t, l, j, t_, l_ in varc[6]) - gp.quicksum(
                    x_R_a[i, t, l, j, t_, l_] * time_[i, j] * time_interval * (bp['ce']) for i, t, l, j, t_, l_ in
                    varc[3]) - gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] * bp['ca'] for i in S) - gp.quicksum(
                    Q[i, t] * bp['rou'] for i in S for t in T) * bp['cp'] * time_interval - gp.quicksum(
                    K[i, t] * bp['rou'] for i in S for t in T) * bp['cs'] * time_interval
        else:
            obj = gp.quicksum(
                (gp.quicksum((2 ** k) * z[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                            OD[i, j, t] - 2 ** n[i, j, t] + 1) * z[n[i, j, t], i, t, l, j, t_, l_]) * time_[
                    i, j] * time_interval for i, t, l, j, t_, l_ in
                varc[2]) + gp.quicksum(
                x_D_a[i, t, l, j, t_, l_] * time_interval * (bp['re']) for i, t, l, j, t_, l_ in varc[6]) - gp.quicksum(
                x_R_a[i, t, l, j, t_, l_] * time_[i, j] * time_interval * (bp['ce']) for i, t, l, j, t_, l_ in
                varc[3]) - gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] * bp['ca'] for i in S) - gp.quicksum(
                Q[i, t] * bp['rou'] for i in S for t in T) * bp['cp'] * time_interval - gp.quicksum(
                K[i, t] * bp['rou'] for i in S for t in T) * bp['cs'] * time_interval
        model.setObjective(obj, GRB.MAXIMIZE)
        model.update()


        # model.Params.MIPGap = 1.0E-03
        # model.Params.TimeLimit = 2400
        # model.Params.TimeLimit = 3600 * 2
        # model.Params.Outputflag = 0

        model.optimize()
        _time_=model.runtime
        FS=0
        x_M_a_ = []
        # Arc_indices=[]
        od_floor_={}
        # price123=[[],[],[]]
        for i,t,l,j,t_,l_ in varc[2]:
            od_floor_[i,j,t]=od_floor[i,j,t].X
            # for k in range(n[i, j, t] + 1):
            #     price123[0].append(model.getConstrByName('price1[{},{},{},{},{},{},{}]'.format(i,t,l,j,t_,l_,k)).index)
            #     price123[1].append(model.getConstrByName('price2[{},{},{},{},{},{},{}]'.format(i, t, l, j, t_, l_,k)).index)
            #     price123[2].append(model.getConstrByName('price3[{},{},{},{},{},{},{}]'.format(i, t, l, j, t_, l_,k)).index)
        for i,t,l,j,t_,l_ in varc[2]:
            if od_floor[i,j,t].X>0:
                x_M_a_.append(x_M_a[i,t,l,j,t_,l_].X)
                # Arc_indices.append(model.getConstrByName('ArcDecomposition[{},{},{},{},{},{}]'.format(i,t,l,j,t_,l_)).index)
            else:
                x_M_a_.append(-1)
        # for i, t, l, j, t_, l_ in varc[2]:
        #     x_M_a_.append(x_M_a[i, t, l, j, t_, l_].X)
        for i, t, l, j, t_, l_ in varc[0]:
            FS+=x_SC_a[i, t, l, j, t_, l_].X
        return np.array(model.X), model.varname, np.array(list(od_floor_.values())), np.array(x_M_a_),new,FS,_time_,model.objval
            # ,price123,Arc_indices
    # print('\nprmin模型\n')
    sol_min,varnames_min,od_floor_min,xMa_min,new,FS_min,time1,_=MILP_model(bp['prmin'],bp['prmin'],None,None,None,None)
    # print('\nprmax模型\n')
    sol_max,varnames_max,od_floor_max,xMa_max,new,FS_max,time2,_=MILP_model(bp['prmax'],bp['prmax'],None,None,None,None)
    start=time.time()
    delta_sigma=100
    eta=0.9
    # 调整价格变量上下界
    lb=np.zeros_like(od_floor_min)
    ub=np.zeros_like(od_floor_max)
    condition1= od_floor_min>od_floor_max
    condition2= od_floor_min==od_floor_max
    condition3= od_floor_min==0
    condition4= od_floor_min>0
    lb[np.where(condition1)]=bp['prmin']
    ub[np.where(condition1)]=bp['prmax']
    lb[np.where(np.logical_and(condition2,condition3))]=bp['prmin']
    ub[np.where(np.logical_and(condition2,condition3))]=bp['prmin']
    lb[np.where(np.logical_and(condition2,condition4))]=bp['prmax']
    ub[np.where(np.logical_and(condition2,condition4))]=bp['prmax']

    # 调整服务弧上下界
    xMa_lb=np.zeros_like(xMa_min)
    xMa_ub=np.array(new)
    condition5= xMa_min==xMa_max
    condition6= xMa_min!=-1
    xMa_lb[np.where(np.logical_and(condition5,condition6))]=xMa_min[np.where(np.logical_and(condition5,condition6))]
    xMa_ub[np.where(np.logical_and(condition5,condition6))]=xMa_max[np.where(np.logical_and(condition5,condition6))]
    time3=0
    tmp_time=0
    while True:
        FS_min_=FS_min+delta_sigma
        FS_max_=FS_max-delta_sigma
        tmp_time+=time3+time.time()-start
        sol,varnames,_,_,_,FS,time3,objval=MILP_model(lb,ub,xMa_lb,xMa_ub,FS_min_,FS_max_)
        start=time.time()
        condition7= FS==FS_min_
        condition8= FS==FS_max_
        if np.logical_or(condition7,condition8):
            FS_min=FS
            FS_max=FS
            delta_sigma=int(max(1,eta*delta_sigma))
        else:
            break
    print('目标函数值：',objval)
    print('求解时间：',time1+time2+tmp_time+time3+time.time()-start)
    df = pd.DataFrame({'varnames': varnames, 'solotion': sol})
    # writer = pd.ExcelWriter('computational results[{}].xlsx'.format(num))
    # df.to_excel(writer, index=False)
    # writer._save()
    df.to_csv('computational results[{}].csv'.format(num))

def algorithm_start3(points_x,points_y,M,num,sig):
    from BasicParameter import readBP
    time_interval, T, S, L, bp, distance, time_, battery, OD, varc, normal, charge = readBP()
    # OD = 0.75 * OD
    def MILP_model(pricemin,pricemax,xMa_lb,xMa_ub,FS_min_,FS_max_):
        epsilon = 1.0E-03
        model = gp.Model('IP')
        ####################################################################################################################################
        # 配置部分
        K = {}
        Q = {}
        for i in S:
            for t in T:
                K[i, t] = model.addVar(lb=0, ub=charge[i, t] / bp['rou'], vtype=GRB.CONTINUOUS,
                                       name='K[{},{}]'.format(i, t))
                Q[i, t] = model.addVar(lb=0, ub=normal[i, t] / bp['rou'], vtype=GRB.CONTINUOUS,
                                       name='Q[{},{}]'.format(i, t))
        # 下面是车辆部分
        # 定义弧
        x_SC_a = model.addVars(varc[0], lb=0, ub=bp['Kmax'] + bp['Qmax'], vtype=GRB.INTEGER, name='x_a_SC')
        x_C_a = model.addVars(varc[1], lb=0, ub=bp['Kmax'], vtype=GRB.INTEGER, name='x_a_C')
        new = []
        for i, t, l, j, t_, l_ in varc[2]:
            new.append(OD[i, j, t])
        if xMa_lb is None:
            if xMa_ub is None:
                x_M_a = model.addVars(varc[2], lb=0, ub=new, vtype=GRB.INTEGER, name='x_a_M')
        else:
            x_M_a = model.addVars(varc[2], lb=xMa_lb, ub=xMa_ub, vtype=GRB.INTEGER, name='x_a_M')
        x_R_a = model.addVars(varc[3], lb=0, ub=bp['Fmax'], vtype=GRB.INTEGER, name='x_a_R')
        x_SK_a = model.addVars(varc[4], lb=0, ub=bp['Kmax'] + bp['Qmax'], vtype=GRB.INTEGER, name='x_a_SK')
        x_W_a = model.addVars(varc[5], lb=0, ub=bp['Qmax'], vtype=GRB.INTEGER, name='x_a_W')
        x_D_a = model.addVars(varc[6], lb=0, ub=bp['Kmax'], vtype=GRB.INTEGER, name='x_a_D')
        for i, t, l, j, t_, l_ in varc[6]:
                if t not in T[4 * 10:4 * 10 + 4 * 5]:
                    x_D_a[i, t, l, j, t_, l_].ub = 0
        x_ARC_a = [x_SC_a, x_M_a, x_C_a, x_R_a, x_SK_a, x_W_a, x_D_a]
        n = np.zeros((len(S), len(S), len(T)), dtype=int)
        for i in S:
            for j in S:
                for t in T:
                    n[i, j, t] = int(np.floor(np.log2(OD[i, j, t] + 1)))
        y = {(k, i, t, l, j, t_, l_): 0 for i, t, l, j, t_, l_ in varc[2] for k in range(n[i, j, t] + 1)}
        # ##############################
        pr = {(i, j, t): 0 for i, t, l, j, t_, l_ in varc[2]}
        sigma = -sig
        prmin = pricemin
        prmax = pricemax
        od={}
        for i, j, t in pr:
            od[i, j, t] = model.addVar(ub=OD[i, j, t], vtype=GRB.CONTINUOUS)
        od_floor = model.addVars(pr, vtype=GRB.INTEGER, name='od_floor')
        pr = model.addVars(pr, lb=prmin, ub=prmax, vtype=GRB.CONTINUOUS, name='pr')
        theta = {(i, j, t, m): (i, j, t) for i, t, l, j, t_, l_ in varc[2] for m in range(M)}
        lamda = {(i, j, t, m): (i, j, t) for i, t, l, j, t_, l_ in varc[2] for m in range(M)}
        theta = model.addVars(theta, vtype=GRB.CONTINUOUS, name='theta')
        lamda = model.addVars(lamda, vtype=GRB.BINARY, name='lamda')
        ####################################################################################################################################
        # 引入效用函数
        TC = {}
        MT = {}
        V = {}
        TC['a'] = {(i, j, t): pr[i, j, t] * time_[i, j]*time_interval for i, t, l, j, t_, l_ in varc[2]}
        MT['a'] = {(i, j, t): time_[i, j]*time_interval for i, t, l, j, t_, l_ in varc[2]}
        V['a'] = {(i, j, t): 0.4 * TC['a'][i, j, t] + 0.6 * MT['a'][i, j, t] for i, t, l, j, t_, l_ in varc[2]}
        model.addConstrs(V['a'][i, j, t] * sigma <= (od[i, j, t] / OD[i, j, t]) * 1 / points_x[m] + points_y[m] - 1 for
                         i, t, l, j, t_, l_ in varc[2] for m in range(M))
        model.addConstrs(
            gp.quicksum(theta[i, j, t, m] * points_y[m] for m in range(M)) <= V['a'][i, j, t] * sigma for i, t, l, j, t_, l_
            in varc[2])
        model.addConstrs(gp.quicksum(theta[i, j, t, m] * points_x[m] for m in range(M)) == (od[i, j, t] / OD[i, j, t]) for
                         i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(gp.quicksum(theta[i, j, t, m] for m in range(M)) == 1 for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs((gp.quicksum(lamda[i, j, t, m] for m in range(M - 1)) == 1 for i, t, l, j, t_, l_ in varc[2]),
                         name='lamdasum')
        model.addConstrs(theta[i, j, t, 0] <= lamda[i, j, t, 0] for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(
            theta[i, j, t, m] <= lamda[i, j, t, m - 1] + lamda[i, j, t, m] for i, t, l, j, t_, l_ in varc[2] for m in
            range(1, M - 1))
        model.addConstrs(theta[i, j, t, M - 1] <= lamda[i, j, t, M - 2] for i, t, l, j, t_, l_ in varc[2])
        z = model.addVars(y, vtype=GRB.CONTINUOUS, name='z')
        y = model.addVars(y, vtype=GRB.BINARY, name='y')
        model.addConstrs(
            (x_M_a[i, t, l, j, t_, l_] == gp.quicksum((2 ** k) * y[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                        OD[i, j, t] - 2 ** n[i, j, t] + 1) * y[n[i, j, t], i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in
            varc[2]),name='ArcDecomposition')
        model.addConstrs(
            (z[k, i, t, l, j, t_, l_] <= pr[i, j, t] for i, t, l, j, t_, l_ in varc[2] for k in range(n[i, j, t] + 1)),name='price1')
        model.addConstrs(
            (z[k, i, t, l, j, t_, l_] <= bp['prmax'] * y[k, i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in varc[2] for k in
            range(n[i, j, t] + 1)),name='price2')
        model.addConstrs(
            (pr[i, j, t] + bp['prmax'] * (y[k, i, t, l, j, t_, l_] - 1) <= z[k, i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in
            varc[2] for k in range(n[i, j, t] + 1)),name='price3')
        ####################################################################################################################################
        # 车辆相关约束条件
        model.addConstrs(
            gp.quicksum(x_D_a[i, t, l, i, t + 1, max(L[[abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L].index(min([abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L]))], bp['safe'])] for l in L[1:])+
             gp.quicksum(x_C_a[i, t, l, i, t + 1, min(L[[abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L].index(min([abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L]))], 1)] for l in L[:-1])
                         <=bp['Klimit']-(bp['Kmax']-charge[i,t]) for i in S for t in T[1:-1])
        model.addConstrs((x_SC_a[len(S), 0, 1, i, 1, 1] <= (K[i, 0] + Q[i, 0]) * bp['rou'] for i in S),
                         name='station_capacity')
        model.addConstrs(
            (gp.quicksum(x_D_a[i, t, l, i, t + 1, max(L[[abs(l - time_interval * bp['normal_charging_rate'] - s) for s in
                                                         L].index(
                min([abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L]))], bp['safe'])] for l in L[1:]) +
             gp.quicksum(x_C_a[i, t, l, i, t + 1, min(L[[abs(l + time_interval * bp['normal_charging_rate'] - s) for s in
                                                         L].index(
                 min([abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L]))], 1)] for l in L[:-1]) <= K[
                 i, t] * bp['rou']
             for i in S for t in T[1:-1]), name='charging')
        model.addConstrs(x_W_a.sum(i, t, '*', i, t + 1, '*') - Q[i, t] * bp['rou'] <= 0 for i in S for t in T[1:-1])
        model.addConstrs(od_floor[i, j, t] <= od[i, j, t] for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(od[i, j, t] <= od_floor[i, j, t] + 1 - epsilon for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs((x_M_a.sum(i, t, '*', j, t_, '*') - od_floor[i, j, t] <= 0 for i, t, l, j, t_, l_ in varc[2]),
                         name='OD_a')
        model.addConstr(gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= bp['Fmax'],
                        name='source_a')
        model.addConstrs((gp.quicksum(x_arc.sum(i, t, l, '*', '*', '*') for x_arc in x_ARC_a) - gp.quicksum(
            x_arc.sum('*', '*', '*', i, t, l) for x_arc in x_ARC_a) == 0 for i in S for t in T for l in L),
                         name='autonomous_flow')
        model.setParam('OutputFlag', False)
        model.Params.MIPGAP=1.0E-04
        # model.Params.TimeLimit = 2400
        if FS_max_ is not None:
            if FS_min_ is not None:
                model.addConstr(gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= FS_min_,
                                name='source_min')
                model.addConstr(FS_max_-gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= 0,
                                name='source_max')
                model.Params.MIPGap = 1.0E-03
                model.Params.TimeLimit = 7200
        error=0.0089
        gamma=error/np.sum(charge)/2
        ####################################################################################################################################
        # 定义目标函数
        if FS_max_ is not None:
            if FS_min_ is not None:
                obj = gp.quicksum(
                    (gp.quicksum((2 ** k) * z[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                            OD[i, j, t] - 2 ** n[i, j, t] + 1) * z[n[i, j, t], i, t, l, j, t_, l_]) * time_[
                        i, j] * time_interval for i, t, l, j, t_, l_ in
                    varc[2]) + gp.quicksum(
                    x_D_a[i, t, l, j, t_, l_] * time_interval * (bp['re']+l*gamma) for i, t, l, j, t_, l_ in varc[6]) - gp.quicksum(
                    x_R_a[i, t, l, j, t_, l_] * time_[i, j] * time_interval * (bp['ce']) for i, t, l, j, t_, l_ in
                    varc[3]) - gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] * bp['ca'] for i in S) - gp.quicksum(
                    Q[i, t] * bp['rou'] for i in S for t in T) * bp['cp'] * time_interval - gp.quicksum(
                    K[i, t] * bp['rou'] for i in S for t in T) * bp['cs'] * time_interval
        else:
            obj = gp.quicksum(
                (gp.quicksum((2 ** k) * z[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                            OD[i, j, t] - 2 ** n[i, j, t] + 1) * z[n[i, j, t], i, t, l, j, t_, l_]) * time_[
                    i, j] * time_interval for i, t, l, j, t_, l_ in
                varc[2]) + gp.quicksum(
                x_D_a[i, t, l, j, t_, l_] * time_interval * (bp['re']) for i, t, l, j, t_, l_ in varc[6]) - gp.quicksum(
                x_R_a[i, t, l, j, t_, l_] * time_[i, j] * time_interval * (bp['ce']) for i, t, l, j, t_, l_ in
                varc[3]) - gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] * bp['ca'] for i in S) - gp.quicksum(
                Q[i, t] * bp['rou'] for i in S for t in T) * bp['cp'] * time_interval - gp.quicksum(
                K[i, t] * bp['rou'] for i in S for t in T) * bp['cs'] * time_interval
        model.setObjective(obj, GRB.MAXIMIZE)
        model.update()


        # model.Params.MIPGap = 1.0E-03
        # model.Params.TimeLimit = 2400
        # model.Params.TimeLimit = 3600 * 2
        # model.Params.Outputflag = 0

        model.optimize()
        _time_=model.runtime
        FS=0
        x_M_a_ = []
        # Arc_indices=[]
        od_floor_={}
        # price123=[[],[],[]]
        for i,t,l,j,t_,l_ in varc[2]:
            od_floor_[i,j,t]=od_floor[i,j,t].X
            # for k in range(n[i, j, t] + 1):
            #     price123[0].append(model.getConstrByName('price1[{},{},{},{},{},{},{}]'.format(i,t,l,j,t_,l_,k)).index)
            #     price123[1].append(model.getConstrByName('price2[{},{},{},{},{},{},{}]'.format(i, t, l, j, t_, l_,k)).index)
            #     price123[2].append(model.getConstrByName('price3[{},{},{},{},{},{},{}]'.format(i, t, l, j, t_, l_,k)).index)
        for i,t,l,j,t_,l_ in varc[2]:
            if od_floor[i,j,t].X>0:
                x_M_a_.append(x_M_a[i,t,l,j,t_,l_].X)
                # Arc_indices.append(model.getConstrByName('ArcDecomposition[{},{},{},{},{},{}]'.format(i,t,l,j,t_,l_)).index)
            else:
                x_M_a_.append(-1)
        # for i, t, l, j, t_, l_ in varc[2]:
        #     x_M_a_.append(x_M_a[i, t, l, j, t_, l_].X)
        for i, t, l, j, t_, l_ in varc[0]:
            FS+=x_SC_a[i, t, l, j, t_, l_].X
        return np.array(model.X), model.varname, np.array(list(od_floor_.values())), np.array(x_M_a_),new,FS,_time_,model.objval
            # ,price123,Arc_indices
    # print('\nprmin模型\n')
    sol_min,varnames_min,od_floor_min,xMa_min,new,FS_min,time1,_=MILP_model(bp['prmin'],bp['prmin'],None,None,None,None)
    # print('\nprmax模型\n')
    sol_max,varnames_max,od_floor_max,xMa_max,new,FS_max,time2,_=MILP_model(bp['prmax'],bp['prmax'],None,None,None,None)
    start=time.time()
    delta_sigma=100
    eta=0.9
    # 调整价格变量上下界
    lb=np.zeros_like(od_floor_min)
    ub=np.zeros_like(od_floor_max)
    condition1= od_floor_min>od_floor_max
    condition2= od_floor_min==od_floor_max
    condition3= od_floor_min==0
    condition4= od_floor_min>0
    lb[np.where(condition1)]=bp['prmin']
    ub[np.where(condition1)]=bp['prmax']
    lb[np.where(np.logical_and(condition2,condition3))]=bp['prmin']
    ub[np.where(np.logical_and(condition2,condition3))]=bp['prmin']
    lb[np.where(np.logical_and(condition2,condition4))]=bp['prmax']
    ub[np.where(np.logical_and(condition2,condition4))]=bp['prmax']

    # 调整服务弧上下界
    xMa_lb=np.zeros_like(xMa_min)
    xMa_ub=np.array(new)
    condition5= xMa_min==xMa_max
    condition6= xMa_min!=-1
    xMa_lb[np.where(np.logical_and(condition5,condition6))]=xMa_min[np.where(np.logical_and(condition5,condition6))]
    xMa_ub[np.where(np.logical_and(condition5,condition6))]=xMa_max[np.where(np.logical_and(condition5,condition6))]
    time3=0
    tmp_time=0
    while True:
        FS_min_=FS_min+delta_sigma
        FS_max_=FS_max-delta_sigma
        tmp_time+=time3+time.time()-start
        sol,varnames,_,_,_,FS,time3,objval=MILP_model(lb,ub,xMa_lb,xMa_ub,FS_min_,FS_max_)
        start=time.time()
        condition7= FS==FS_min_
        condition8= FS==FS_max_
        if np.logical_or(condition7,condition8):
            FS_min=FS
            FS_max=FS
            delta_sigma=int(max(1,eta*delta_sigma))
        else:
            break
    print('目标函数值：',objval)
    print('求解时间：',time1+time2+tmp_time+time3+time.time()-start)
    df = pd.DataFrame({'varnames': varnames, 'solotion': sol})
    # writer = pd.ExcelWriter('computational results[{}].xlsx'.format(num))
    # df.to_excel(writer, index=False)
    # writer._save()
    df.to_csv('computational results[{}].csv'.format(num))

def algorithm_start4(points_x,points_y,M,num,sig):
    from BasicParameter import readBP
    time_interval, T, S, L, bp, distance, time_, battery, OD, varc, normal, charge = readBP()
    # OD = 0.75 * OD
    def MILP_model(pricemin,pricemax,xMa_lb,xMa_ub,FS_min_,FS_max_):
        epsilon = 1.0E-03
        model = gp.Model('IP')
        ####################################################################################################################################
        # 配置部分
        K = {}
        Q = {}
        for i in S:
            for t in T:
                K[i, t] = model.addVar(lb=0, ub=charge[i, t] / bp['rou'], vtype=GRB.CONTINUOUS,
                                       name='K[{},{}]'.format(i, t))
                Q[i, t] = model.addVar(lb=0, ub=normal[i, t] / bp['rou'], vtype=GRB.CONTINUOUS,
                                       name='Q[{},{}]'.format(i, t))
        # 下面是车辆部分
        # 定义弧
        x_SC_a = model.addVars(varc[0], lb=0, ub=bp['Kmax'] + bp['Qmax'], vtype=GRB.INTEGER, name='x_a_SC')
        x_C_a = model.addVars(varc[1], lb=0, ub=bp['Kmax'], vtype=GRB.INTEGER, name='x_a_C')
        new = []
        for i, t, l, j, t_, l_ in varc[2]:
            new.append(OD[i, j, t])
        if xMa_lb is None:
            if xMa_ub is None:
                x_M_a = model.addVars(varc[2], lb=0, ub=new, vtype=GRB.INTEGER, name='x_a_M')
        else:
            x_M_a = model.addVars(varc[2], lb=xMa_lb, ub=xMa_ub, vtype=GRB.INTEGER, name='x_a_M')
        x_R_a = model.addVars(varc[3], lb=0, ub=bp['Fmax'], vtype=GRB.INTEGER, name='x_a_R')
        x_SK_a = model.addVars(varc[4], lb=0, ub=bp['Kmax'] + bp['Qmax'], vtype=GRB.INTEGER, name='x_a_SK')
        x_W_a = model.addVars(varc[5], lb=0, ub=bp['Qmax'], vtype=GRB.INTEGER, name='x_a_W')
        x_D_a = model.addVars(varc[6], lb=0, ub=bp['Kmax'], vtype=GRB.INTEGER, name='x_a_D')
        for i, t, l, j, t_, l_ in varc[6]:
                if t not in T[4 * 10:4 * 10 + 4 * 5]:
                    x_D_a[i, t, l, j, t_, l_].ub = 0
        x_ARC_a = [x_SC_a, x_M_a, x_C_a, x_R_a, x_SK_a, x_W_a, x_D_a]
        n = np.zeros((len(S), len(S), len(T)), dtype=int)
        for i in S:
            for j in S:
                for t in T:
                    n[i, j, t] = int(np.floor(np.log2(OD[i, j, t] + 1)))
        y = {(k, i, t, l, j, t_, l_): 0 for i, t, l, j, t_, l_ in varc[2] for k in range(n[i, j, t] + 1)}
        # ##############################
        pr = {(i, j, t): 0 for i, t, l, j, t_, l_ in varc[2]}
        sigma = -sig
        prmin = pricemin
        prmax = pricemax
        od={}
        for i, j, t in pr:
            od[i, j, t] = model.addVar(ub=OD[i, j, t], vtype=GRB.CONTINUOUS)
        od_floor = model.addVars(pr, vtype=GRB.INTEGER, name='od_floor')
        pr = model.addVars(pr, lb=prmin, ub=prmax, vtype=GRB.CONTINUOUS, name='pr')
        theta = {(i, j, t, m): (i, j, t) for i, t, l, j, t_, l_ in varc[2] for m in range(M)}
        lamda = {(i, j, t, m): (i, j, t) for i, t, l, j, t_, l_ in varc[2] for m in range(M)}
        theta = model.addVars(theta, vtype=GRB.CONTINUOUS, name='theta')
        lamda = model.addVars(lamda, vtype=GRB.BINARY, name='lamda')
        ####################################################################################################################################
        # 引入效用函数
        TC = {}
        MT = {}
        V = {}
        TC['a'] = {(i, j, t): pr[i, j, t] * time_[i, j]*time_interval for i, t, l, j, t_, l_ in varc[2]}
        MT['a'] = {(i, j, t): time_[i, j]*time_interval for i, t, l, j, t_, l_ in varc[2]}
        V['a'] = {(i, j, t): 0.4 * TC['a'][i, j, t] + 0.6 * MT['a'][i, j, t] for i, t, l, j, t_, l_ in varc[2]}
        model.addConstrs(V['a'][i, j, t] * sigma <= (od[i, j, t] / OD[i, j, t]) * 1 / points_x[m] + points_y[m] - 1 for
                         i, t, l, j, t_, l_ in varc[2] for m in range(M))
        model.addConstrs(
            gp.quicksum(theta[i, j, t, m] * points_y[m] for m in range(M)) <= V['a'][i, j, t] * sigma for i, t, l, j, t_, l_
            in varc[2])
        model.addConstrs(gp.quicksum(theta[i, j, t, m] * points_x[m] for m in range(M)) == (od[i, j, t] / OD[i, j, t]) for
                         i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(gp.quicksum(theta[i, j, t, m] for m in range(M)) == 1 for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs((gp.quicksum(lamda[i, j, t, m] for m in range(M - 1)) == 1 for i, t, l, j, t_, l_ in varc[2]),
                         name='lamdasum')
        model.addConstrs(theta[i, j, t, 0] <= lamda[i, j, t, 0] for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(
            theta[i, j, t, m] <= lamda[i, j, t, m - 1] + lamda[i, j, t, m] for i, t, l, j, t_, l_ in varc[2] for m in
            range(1, M - 1))
        model.addConstrs(theta[i, j, t, M - 1] <= lamda[i, j, t, M - 2] for i, t, l, j, t_, l_ in varc[2])
        z = model.addVars(y, vtype=GRB.CONTINUOUS, name='z')
        y = model.addVars(y, vtype=GRB.BINARY, name='y')
        model.addConstrs(
            (x_M_a[i, t, l, j, t_, l_] == gp.quicksum((2 ** k) * y[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                        OD[i, j, t] - 2 ** n[i, j, t] + 1) * y[n[i, j, t], i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in
            varc[2]),name='ArcDecomposition')
        model.addConstrs(
            (z[k, i, t, l, j, t_, l_] <= pr[i, j, t] for i, t, l, j, t_, l_ in varc[2] for k in range(n[i, j, t] + 1)),name='price1')
        model.addConstrs(
            (z[k, i, t, l, j, t_, l_] <= bp['prmax'] * y[k, i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in varc[2] for k in
            range(n[i, j, t] + 1)),name='price2')
        model.addConstrs(
            (pr[i, j, t] + bp['prmax'] * (y[k, i, t, l, j, t_, l_] - 1) <= z[k, i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in
            varc[2] for k in range(n[i, j, t] + 1)),name='price3')
        ####################################################################################################################################
        # 车辆相关约束条件
        model.addConstrs(
            gp.quicksum(x_D_a[i, t, l, i, t + 1, max(L[[abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L].index(min([abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L]))], bp['safe'])] for l in L[1:])+
             gp.quicksum(x_C_a[i, t, l, i, t + 1, min(L[[abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L].index(min([abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L]))], 1)] for l in L[:-1])
                         <=bp['Klimit']-(bp['Kmax']-charge[i,t]) for i in S for t in T[1:-1])
        model.addConstrs((x_SC_a[len(S), 0, 1, i, 1, 1] <= (K[i, 0] + Q[i, 0]) * bp['rou'] for i in S),
                         name='station_capacity')
        model.addConstrs(
            (gp.quicksum(x_D_a[i, t, l, i, t + 1, max(L[[abs(l - time_interval * bp['normal_charging_rate'] - s) for s in
                                                         L].index(
                min([abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L]))], bp['safe'])] for l in L[1:]) +
             gp.quicksum(x_C_a[i, t, l, i, t + 1, min(L[[abs(l + time_interval * bp['normal_charging_rate'] - s) for s in
                                                         L].index(
                 min([abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L]))], 1)] for l in L[:-1]) <= K[
                 i, t] * bp['rou']
             for i in S for t in T[1:-1]), name='charging')
        model.addConstrs(x_W_a.sum(i, t, '*', i, t + 1, '*') - Q[i, t] * bp['rou'] <= 0 for i in S for t in T[1:-1])
        model.addConstrs(od_floor[i, j, t] <= od[i, j, t] for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(od[i, j, t] <= od_floor[i, j, t] + 1 - epsilon for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs((x_M_a.sum(i, t, '*', j, t_, '*') - od_floor[i, j, t] <= 0 for i, t, l, j, t_, l_ in varc[2]),
                         name='OD_a')
        model.addConstr(gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= bp['Fmax'],
                        name='source_a')
        model.addConstrs((gp.quicksum(x_arc.sum(i, t, l, '*', '*', '*') for x_arc in x_ARC_a) - gp.quicksum(
            x_arc.sum('*', '*', '*', i, t, l) for x_arc in x_ARC_a) == 0 for i in S for t in T for l in L),
                         name='autonomous_flow')
        model.setParam('OutputFlag', False)
        model.Params.MIPGAP=1.0E-04
        # model.Params.TimeLimit = 2400
        if FS_max_ is not None:
            if FS_min_ is not None:
                model.addConstr(gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= FS_min_,
                                name='source_min')
                model.addConstr(FS_max_-gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= 0,
                                name='source_max')
                model.Params.MIPGap = 1.0E-03
                model.Params.TimeLimit = 7200
        error=0.0089
        gamma=error/np.sum(charge)/2
        ####################################################################################################################################
        # 定义目标函数
        if FS_max_ is not None:
            if FS_min_ is not None:
                obj = gp.quicksum(
                    (gp.quicksum((2 ** k) * z[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                            OD[i, j, t] - 2 ** n[i, j, t] + 1) * z[n[i, j, t], i, t, l, j, t_, l_]) * time_[
                        i, j] * time_interval for i, t, l, j, t_, l_ in
                    varc[2]) + gp.quicksum(
                    x_D_a[i, t, l, j, t_, l_] * time_interval * (bp['re']+l*gamma) for i, t, l, j, t_, l_ in varc[6]) - gp.quicksum(
                    x_R_a[i, t, l, j, t_, l_] * time_[i, j] * time_interval * (bp['ce']) for i, t, l, j, t_, l_ in
                    varc[3]) - gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] * bp['ca'] for i in S) - gp.quicksum(
                    Q[i, t] * bp['rou'] for i in S for t in T) * bp['cp'] * time_interval - gp.quicksum(
                    K[i, t] * bp['rou'] for i in S for t in T) * bp['cs'] * time_interval
        else:
            obj = gp.quicksum(
                (gp.quicksum((2 ** k) * z[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                            OD[i, j, t] - 2 ** n[i, j, t] + 1) * z[n[i, j, t], i, t, l, j, t_, l_]) * time_[
                    i, j] * time_interval for i, t, l, j, t_, l_ in
                varc[2]) + gp.quicksum(
                x_D_a[i, t, l, j, t_, l_] * time_interval * (bp['re']) for i, t, l, j, t_, l_ in varc[6]) - gp.quicksum(
                x_R_a[i, t, l, j, t_, l_] * time_[i, j] * time_interval * (bp['ce']) for i, t, l, j, t_, l_ in
                varc[3]) - gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] * bp['ca'] for i in S) - gp.quicksum(
                Q[i, t] * bp['rou'] for i in S for t in T) * bp['cp'] * time_interval - gp.quicksum(
                K[i, t] * bp['rou'] for i in S for t in T) * bp['cs'] * time_interval
        model.setObjective(obj, GRB.MAXIMIZE)
        model.update()


        # model.Params.MIPGap = 1.0E-03
        # model.Params.TimeLimit = 2400
        # model.Params.TimeLimit = 3600 * 2
        # model.Params.Outputflag = 0

        model.optimize()
        _time_=model.runtime
        FS=0
        x_M_a_ = []
        # Arc_indices=[]
        od_floor_={}
        # price123=[[],[],[]]
        for i,t,l,j,t_,l_ in varc[2]:
            od_floor_[i,j,t]=od_floor[i,j,t].X
            # for k in range(n[i, j, t] + 1):
            #     price123[0].append(model.getConstrByName('price1[{},{},{},{},{},{},{}]'.format(i,t,l,j,t_,l_,k)).index)
            #     price123[1].append(model.getConstrByName('price2[{},{},{},{},{},{},{}]'.format(i, t, l, j, t_, l_,k)).index)
            #     price123[2].append(model.getConstrByName('price3[{},{},{},{},{},{},{}]'.format(i, t, l, j, t_, l_,k)).index)
        for i,t,l,j,t_,l_ in varc[2]:
            if od_floor[i,j,t].X>0:
                x_M_a_.append(x_M_a[i,t,l,j,t_,l_].X)
                # Arc_indices.append(model.getConstrByName('ArcDecomposition[{},{},{},{},{},{}]'.format(i,t,l,j,t_,l_)).index)
            else:
                x_M_a_.append(-1)
        # for i, t, l, j, t_, l_ in varc[2]:
        #     x_M_a_.append(x_M_a[i, t, l, j, t_, l_].X)
        for i, t, l, j, t_, l_ in varc[0]:
            FS+=x_SC_a[i, t, l, j, t_, l_].X
        return np.array(model.X), model.varname, np.array(list(od_floor_.values())), np.array(x_M_a_),new,FS,_time_,model.objval
            # ,price123,Arc_indices
    # print('\nprmin模型\n')
    sol_min,varnames_min,od_floor_min,xMa_min,new,FS_min,time1,_=MILP_model(bp['prmin'],bp['prmin'],None,None,None,None)
    # print('\nprmax模型\n')
    sol_max,varnames_max,od_floor_max,xMa_max,new,FS_max,time2,_=MILP_model(bp['prmax'],bp['prmax'],None,None,None,None)
    start=time.time()
    delta_sigma=100
    eta=0.9
    # 调整价格变量上下界
    lb=np.zeros_like(od_floor_min)
    ub=np.zeros_like(od_floor_max)
    condition1= od_floor_min>od_floor_max
    condition2= od_floor_min==od_floor_max
    condition3= od_floor_min==0
    condition4= od_floor_min>0
    lb[np.where(condition1)]=bp['prmin']
    ub[np.where(condition1)]=bp['prmax']
    lb[np.where(np.logical_and(condition2,condition3))]=bp['prmin']
    ub[np.where(np.logical_and(condition2,condition3))]=bp['prmin']
    lb[np.where(np.logical_and(condition2,condition4))]=bp['prmax']
    ub[np.where(np.logical_and(condition2,condition4))]=bp['prmax']

    # 调整服务弧上下界
    xMa_lb=np.zeros_like(xMa_min)
    xMa_ub=np.array(new)
    condition5= xMa_min==xMa_max
    condition6= xMa_min!=-1
    xMa_lb[np.where(np.logical_and(condition5,condition6))]=xMa_min[np.where(np.logical_and(condition5,condition6))]
    xMa_ub[np.where(np.logical_and(condition5,condition6))]=xMa_max[np.where(np.logical_and(condition5,condition6))]
    time3=0
    tmp_time=0
    while True:
        FS_min_=FS_min+delta_sigma
        FS_max_=FS_max-delta_sigma
        tmp_time+=time3+time.time()-start
        sol,varnames,_,_,_,FS,time3,objval=MILP_model(lb,ub,xMa_lb,xMa_ub,FS_min_,FS_max_)
        start=time.time()
        condition7= FS==FS_min_
        condition8= FS==FS_max_
        if np.logical_or(condition7,condition8):
            FS_min=FS
            FS_max=FS
            delta_sigma=int(max(1,eta*delta_sigma))
        else:
            break
    print('目标函数值：',objval)
    print('求解时间：',time1+time2+tmp_time+time3+time.time()-start)
    df = pd.DataFrame({'varnames': varnames, 'solotion': sol})
    # writer = pd.ExcelWriter('computational results[{}].xlsx'.format(num))
    # df.to_excel(writer, index=False)
    # writer._save()
    df.to_csv('computational results[{}].csv'.format(num))

def algorithm_start5(points_x,points_y,M,num,sig):
    from BasicParameter import readBP
    time_interval, T, S, L, bp, distance, time_, battery, OD, varc, normal, charge = readBP()
    # OD = 0.75 * OD
    def MILP_model(pricemin,pricemax,xMa_lb,xMa_ub,FS_min_,FS_max_):
        epsilon = 1.0E-03
        model = gp.Model('IP')
        ####################################################################################################################################
        # 配置部分
        K = {}
        Q = {}
        for i in S:
            for t in T:
                K[i, t] = model.addVar(lb=0, ub=charge[i, t] / bp['rou'], vtype=GRB.CONTINUOUS,
                                       name='K[{},{}]'.format(i, t))
                Q[i, t] = model.addVar(lb=0, ub=normal[i, t] / bp['rou'], vtype=GRB.CONTINUOUS,
                                       name='Q[{},{}]'.format(i, t))
        # 下面是车辆部分
        # 定义弧
        x_SC_a = model.addVars(varc[0], lb=0, ub=bp['Kmax'] + bp['Qmax'], vtype=GRB.INTEGER, name='x_a_SC')
        x_C_a = model.addVars(varc[1], lb=0, ub=bp['Kmax'], vtype=GRB.INTEGER, name='x_a_C')
        new = []
        for i, t, l, j, t_, l_ in varc[2]:
            new.append(OD[i, j, t])
        if xMa_lb is None:
            if xMa_ub is None:
                x_M_a = model.addVars(varc[2], lb=0, ub=new, vtype=GRB.INTEGER, name='x_a_M')
        else:
            x_M_a = model.addVars(varc[2], lb=xMa_lb, ub=xMa_ub, vtype=GRB.INTEGER, name='x_a_M')
        x_R_a = model.addVars(varc[3], lb=0, ub=bp['Fmax'], vtype=GRB.INTEGER, name='x_a_R')
        x_SK_a = model.addVars(varc[4], lb=0, ub=bp['Kmax'] + bp['Qmax'], vtype=GRB.INTEGER, name='x_a_SK')
        x_W_a = model.addVars(varc[5], lb=0, ub=bp['Qmax'], vtype=GRB.INTEGER, name='x_a_W')
        x_D_a = model.addVars(varc[6], lb=0, ub=bp['Kmax'], vtype=GRB.INTEGER, name='x_a_D')
        for i, t, l, j, t_, l_ in varc[6]:
            if t not in T[4 * 2:4 * 2 + 4 * 3]:
                if t not in T[4 * 10:4 * 10 + 4 * 5]:
                    x_D_a[i, t, l, j, t_, l_].ub = 0
        x_ARC_a = [x_SC_a, x_M_a, x_C_a, x_R_a, x_SK_a, x_W_a, x_D_a]
        n = np.zeros((len(S), len(S), len(T)), dtype=int)
        for i in S:
            for j in S:
                for t in T:
                    n[i, j, t] = int(np.floor(np.log2(OD[i, j, t] + 1)))
        y = {(k, i, t, l, j, t_, l_): 0 for i, t, l, j, t_, l_ in varc[2] for k in range(n[i, j, t] + 1)}
        # ##############################
        pr = {(i, j, t): 0 for i, t, l, j, t_, l_ in varc[2]}
        sigma = -sig
        prmin = pricemin
        prmax = pricemax
        od={}
        for i, j, t in pr:
            od[i, j, t] = model.addVar(ub=OD[i, j, t], vtype=GRB.CONTINUOUS)
        od_floor = model.addVars(pr, vtype=GRB.INTEGER, name='od_floor')
        pr = model.addVars(pr, lb=prmin, ub=prmax, vtype=GRB.CONTINUOUS, name='pr')
        theta = {(i, j, t, m): (i, j, t) for i, t, l, j, t_, l_ in varc[2] for m in range(M)}
        lamda = {(i, j, t, m): (i, j, t) for i, t, l, j, t_, l_ in varc[2] for m in range(M)}
        theta = model.addVars(theta, vtype=GRB.CONTINUOUS, name='theta')
        lamda = model.addVars(lamda, vtype=GRB.BINARY, name='lamda')
        ####################################################################################################################################
        # 引入效用函数
        TC = {}
        MT = {}
        V = {}
        TC['a'] = {(i, j, t): pr[i, j, t] * time_[i, j]*time_interval for i, t, l, j, t_, l_ in varc[2]}
        MT['a'] = {(i, j, t): time_[i, j]*time_interval for i, t, l, j, t_, l_ in varc[2]}
        V['a'] = {(i, j, t): 0.4 * TC['a'][i, j, t] + 0.6 * MT['a'][i, j, t] for i, t, l, j, t_, l_ in varc[2]}
        model.addConstrs(V['a'][i, j, t] * sigma <= (od[i, j, t] / OD[i, j, t]) * 1 / points_x[m] + points_y[m] - 1 for
                         i, t, l, j, t_, l_ in varc[2] for m in range(M))
        model.addConstrs(
            gp.quicksum(theta[i, j, t, m] * points_y[m] for m in range(M)) <= V['a'][i, j, t] * sigma for i, t, l, j, t_, l_
            in varc[2])
        model.addConstrs(gp.quicksum(theta[i, j, t, m] * points_x[m] for m in range(M)) == (od[i, j, t] / OD[i, j, t]) for
                         i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(gp.quicksum(theta[i, j, t, m] for m in range(M)) == 1 for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs((gp.quicksum(lamda[i, j, t, m] for m in range(M - 1)) == 1 for i, t, l, j, t_, l_ in varc[2]),
                         name='lamdasum')
        model.addConstrs(theta[i, j, t, 0] <= lamda[i, j, t, 0] for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(
            theta[i, j, t, m] <= lamda[i, j, t, m - 1] + lamda[i, j, t, m] for i, t, l, j, t_, l_ in varc[2] for m in
            range(1, M - 1))
        model.addConstrs(theta[i, j, t, M - 1] <= lamda[i, j, t, M - 2] for i, t, l, j, t_, l_ in varc[2])
        z = model.addVars(y, vtype=GRB.CONTINUOUS, name='z')
        y = model.addVars(y, vtype=GRB.BINARY, name='y')
        model.addConstrs(
            (x_M_a[i, t, l, j, t_, l_] == gp.quicksum((2 ** k) * y[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                        OD[i, j, t] - 2 ** n[i, j, t] + 1) * y[n[i, j, t], i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in
            varc[2]),name='ArcDecomposition')
        model.addConstrs(
            (z[k, i, t, l, j, t_, l_] <= pr[i, j, t] for i, t, l, j, t_, l_ in varc[2] for k in range(n[i, j, t] + 1)),name='price1')
        model.addConstrs(
            (z[k, i, t, l, j, t_, l_] <= bp['prmax'] * y[k, i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in varc[2] for k in
            range(n[i, j, t] + 1)),name='price2')
        model.addConstrs(
            (pr[i, j, t] + bp['prmax'] * (y[k, i, t, l, j, t_, l_] - 1) <= z[k, i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in
            varc[2] for k in range(n[i, j, t] + 1)),name='price3')
        ####################################################################################################################################
        # 车辆相关约束条件
        model.addConstrs(
            gp.quicksum(x_D_a[i, t, l, i, t + 1, max(L[[abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L].index(min([abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L]))], bp['safe'])] for l in L[1:])+
             gp.quicksum(x_C_a[i, t, l, i, t + 1, min(L[[abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L].index(min([abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L]))], 1)] for l in L[:-1])
                         <=bp['Klimit']-(bp['Kmax']-charge[i,t]) for i in S for t in T[1:-1])
        model.addConstrs((x_SC_a[len(S), 0, 1, i, 1, 1] <= (K[i, 0] + Q[i, 0]) * bp['rou'] for i in S),
                         name='station_capacity')
        model.addConstrs(
            (gp.quicksum(x_D_a[i, t, l, i, t + 1, max(L[[abs(l - time_interval * bp['normal_charging_rate'] - s) for s in
                                                         L].index(
                min([abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L]))], bp['safe'])] for l in L[1:]) +
             gp.quicksum(x_C_a[i, t, l, i, t + 1, min(L[[abs(l + time_interval * bp['normal_charging_rate'] - s) for s in
                                                         L].index(
                 min([abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L]))], 1)] for l in L[:-1]) <= K[
                 i, t] * bp['rou']
             for i in S for t in T[1:-1]), name='charging')
        model.addConstrs(x_W_a.sum(i, t, '*', i, t + 1, '*') - Q[i, t] * bp['rou'] <= 0 for i in S for t in T[1:-1])
        model.addConstrs(od_floor[i, j, t] <= od[i, j, t] for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(od[i, j, t] <= od_floor[i, j, t] + 1 - epsilon for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs((x_M_a.sum(i, t, '*', j, t_, '*') - od_floor[i, j, t] <= 0 for i, t, l, j, t_, l_ in varc[2]),
                         name='OD_a')
        model.addConstr(gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= bp['Fmax'],
                        name='source_a')
        model.addConstrs((gp.quicksum(x_arc.sum(i, t, l, '*', '*', '*') for x_arc in x_ARC_a) - gp.quicksum(
            x_arc.sum('*', '*', '*', i, t, l) for x_arc in x_ARC_a) == 0 for i in S for t in T for l in L),
                         name='autonomous_flow')
        model.setParam('OutputFlag', False)
        model.Params.MIPGAP=1.0E-04
        # model.Params.TimeLimit = 2400
        if FS_max_ is not None:
            if FS_min_ is not None:
                model.addConstr(gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= FS_min_,
                                name='source_min')
                model.addConstr(FS_max_-gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= 0,
                                name='source_max')
                model.Params.MIPGap = 1.0E-03
                model.Params.TimeLimit = 7200*2
        error=0.0089
        gamma=error/np.sum(charge)/2
        ####################################################################################################################################
        # 定义目标函数
        if FS_max_ is not None:
            if FS_min_ is not None:
                obj = gp.quicksum(
                    (gp.quicksum((2 ** k) * z[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                            OD[i, j, t] - 2 ** n[i, j, t] + 1) * z[n[i, j, t], i, t, l, j, t_, l_]) * time_[
                        i, j] * time_interval for i, t, l, j, t_, l_ in
                    varc[2]) + gp.quicksum(
                    x_D_a[i, t, l, j, t_, l_] * time_interval * (bp['re']+l*gamma) for i, t, l, j, t_, l_ in varc[6]) - gp.quicksum(
                    x_R_a[i, t, l, j, t_, l_] * time_[i, j] * time_interval * (bp['ce']) for i, t, l, j, t_, l_ in
                    varc[3]) - gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] * bp['ca'] for i in S) - gp.quicksum(
                    Q[i, t] * bp['rou'] for i in S for t in T) * bp['cp'] * time_interval - gp.quicksum(
                    K[i, t] * bp['rou'] for i in S for t in T) * bp['cs'] * time_interval
        else:
            obj = gp.quicksum(
                (gp.quicksum((2 ** k) * z[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                            OD[i, j, t] - 2 ** n[i, j, t] + 1) * z[n[i, j, t], i, t, l, j, t_, l_]) * time_[
                    i, j] * time_interval for i, t, l, j, t_, l_ in
                varc[2]) + gp.quicksum(
                x_D_a[i, t, l, j, t_, l_] * time_interval * (bp['re']) for i, t, l, j, t_, l_ in varc[6]) - gp.quicksum(
                x_R_a[i, t, l, j, t_, l_] * time_[i, j] * time_interval * (bp['ce']) for i, t, l, j, t_, l_ in
                varc[3]) - gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] * bp['ca'] for i in S) - gp.quicksum(
                Q[i, t] * bp['rou'] for i in S for t in T) * bp['cp'] * time_interval - gp.quicksum(
                K[i, t] * bp['rou'] for i in S for t in T) * bp['cs'] * time_interval
        model.setObjective(obj, GRB.MAXIMIZE)
        model.update()


        # model.Params.MIPGap = 1.0E-03
        # model.Params.TimeLimit = 2400
        # model.Params.TimeLimit = 3600 * 2
        # model.Params.Outputflag = 0

        model.optimize()
        _time_=model.runtime
        FS=0
        x_M_a_ = []
        # Arc_indices=[]
        od_floor_={}
        # price123=[[],[],[]]
        for i,t,l,j,t_,l_ in varc[2]:
            od_floor_[i,j,t]=od_floor[i,j,t].X
            # for k in range(n[i, j, t] + 1):
            #     price123[0].append(model.getConstrByName('price1[{},{},{},{},{},{},{}]'.format(i,t,l,j,t_,l_,k)).index)
            #     price123[1].append(model.getConstrByName('price2[{},{},{},{},{},{},{}]'.format(i, t, l, j, t_, l_,k)).index)
            #     price123[2].append(model.getConstrByName('price3[{},{},{},{},{},{},{}]'.format(i, t, l, j, t_, l_,k)).index)
        for i,t,l,j,t_,l_ in varc[2]:
            if od_floor[i,j,t].X>0:
                x_M_a_.append(x_M_a[i,t,l,j,t_,l_].X)
                # Arc_indices.append(model.getConstrByName('ArcDecomposition[{},{},{},{},{},{}]'.format(i,t,l,j,t_,l_)).index)
            else:
                x_M_a_.append(-1)
        # for i, t, l, j, t_, l_ in varc[2]:
        #     x_M_a_.append(x_M_a[i, t, l, j, t_, l_].X)
        for i, t, l, j, t_, l_ in varc[0]:
            FS+=x_SC_a[i, t, l, j, t_, l_].X
        return np.array(model.X), model.varname, np.array(list(od_floor_.values())), np.array(x_M_a_),new,FS,_time_,model.objval
            # ,price123,Arc_indices
    # print('\nprmin模型\n')
    sol_min,varnames_min,od_floor_min,xMa_min,new,FS_min,time1,_=MILP_model(bp['prmin'],bp['prmin'],None,None,None,None)
    # print('\nprmax模型\n')
    sol_max,varnames_max,od_floor_max,xMa_max,new,FS_max,time2,_=MILP_model(bp['prmax'],bp['prmax'],None,None,None,None)
    start=time.time()
    delta_sigma=100
    eta=0.9
    # 调整价格变量上下界
    lb=np.zeros_like(od_floor_min)
    ub=np.zeros_like(od_floor_max)
    condition1= od_floor_min>od_floor_max
    condition2= od_floor_min==od_floor_max
    condition3= od_floor_min==0
    condition4= od_floor_min>0
    lb[np.where(condition1)]=bp['prmin']
    ub[np.where(condition1)]=bp['prmax']
    lb[np.where(np.logical_and(condition2,condition3))]=bp['prmin']
    ub[np.where(np.logical_and(condition2,condition3))]=bp['prmin']
    lb[np.where(np.logical_and(condition2,condition4))]=bp['prmax']
    ub[np.where(np.logical_and(condition2,condition4))]=bp['prmax']

    # 调整服务弧上下界
    xMa_lb=np.zeros_like(xMa_min)
    xMa_ub=np.array(new)
    condition5= xMa_min==xMa_max
    condition6= xMa_min!=-1
    xMa_lb[np.where(np.logical_and(condition5,condition6))]=xMa_min[np.where(np.logical_and(condition5,condition6))]
    xMa_ub[np.where(np.logical_and(condition5,condition6))]=xMa_max[np.where(np.logical_and(condition5,condition6))]
    time3=0
    tmp_time=0
    while True:
        FS_min_=FS_min+delta_sigma
        FS_max_=FS_max-delta_sigma
        tmp_time+=time3+time.time()-start
        sol,varnames,_,_,_,FS,time3,objval=MILP_model(lb,ub,xMa_lb,xMa_ub,FS_min_,FS_max_)
        start=time.time()
        condition7= FS==FS_min_
        condition8= FS==FS_max_
        if np.logical_or(condition7,condition8):
            FS_min=FS
            FS_max=FS
            delta_sigma=int(max(1,eta*delta_sigma))
        else:
            break
    print('目标函数值：',objval)
    print('求解时间：',time1+time2+tmp_time+time3+time.time()-start)
    df = pd.DataFrame({'varnames': varnames, 'solotion': sol})
    # writer = pd.ExcelWriter('computational results[{}].xlsx'.format(num))
    # df.to_excel(writer, index=False)
    # writer._save()
    df.to_csv('computational results[{}].csv'.format(num))

def algorithm_start6(points_x,points_y,M,num,sig):
    from BasicParameter import readBP
    time_interval, T, S, L, bp, distance, time_, battery, OD, varc, normal, charge = readBP()
    # OD = 0.75 * OD
    def MILP_model(pricemin,pricemax,xMa_lb,xMa_ub,FS_min_,FS_max_):
        epsilon = 1.0E-03
        model = gp.Model('IP')
        ####################################################################################################################################
        # 配置部分
        K = {}
        Q = {}
        for i in S:
            for t in T:
                K[i, t] = model.addVar(lb=0, ub=charge[i, t] / bp['rou'], vtype=GRB.CONTINUOUS,
                                       name='K[{},{}]'.format(i, t))
                Q[i, t] = model.addVar(lb=0, ub=normal[i, t] / bp['rou'], vtype=GRB.CONTINUOUS,
                                       name='Q[{},{}]'.format(i, t))
        # 下面是车辆部分
        # 定义弧
        x_SC_a = model.addVars(varc[0], lb=0, ub=bp['Kmax'] + bp['Qmax'], vtype=GRB.INTEGER, name='x_a_SC')
        x_C_a = model.addVars(varc[1], lb=0, ub=bp['Kmax'], vtype=GRB.INTEGER, name='x_a_C')
        new = []
        for i, t, l, j, t_, l_ in varc[2]:
            new.append(OD[i, j, t])
        if xMa_lb is None:
            if xMa_ub is None:
                x_M_a = model.addVars(varc[2], lb=0, ub=new, vtype=GRB.INTEGER, name='x_a_M')
        else:
            x_M_a = model.addVars(varc[2], lb=xMa_lb, ub=xMa_ub, vtype=GRB.INTEGER, name='x_a_M')
        x_R_a = model.addVars(varc[3], lb=0, ub=bp['Fmax'], vtype=GRB.INTEGER, name='x_a_R')
        x_SK_a = model.addVars(varc[4], lb=0, ub=bp['Kmax'] + bp['Qmax'], vtype=GRB.INTEGER, name='x_a_SK')
        x_W_a = model.addVars(varc[5], lb=0, ub=bp['Qmax'], vtype=GRB.INTEGER, name='x_a_W')
        x_D_a = model.addVars(varc[6], lb=0, ub=bp['Kmax'], vtype=GRB.INTEGER, name='x_a_D')
        for i, t, l, j, t_, l_ in varc[6]:
            if t not in T[4 * 2:4 * 2 + 4 * 3]:
                if t not in T[4 * 10:4 * 10 + 4 * 5]:
                    x_D_a[i, t, l, j, t_, l_].ub = 0
        x_ARC_a = [x_SC_a, x_M_a, x_C_a, x_R_a, x_SK_a, x_W_a, x_D_a]
        n = np.zeros((len(S), len(S), len(T)), dtype=int)
        for i in S:
            for j in S:
                for t in T:
                    n[i, j, t] = int(np.floor(np.log2(OD[i, j, t] + 1)))
        y = {(k, i, t, l, j, t_, l_): 0 for i, t, l, j, t_, l_ in varc[2] for k in range(n[i, j, t] + 1)}
        # ##############################
        pr = {(i, j, t): 0 for i, t, l, j, t_, l_ in varc[2]}
        sigma = -sig
        prmin = pricemin
        prmax = pricemax
        od={}
        for i, j, t in pr:
            od[i, j, t] = model.addVar(ub=OD[i, j, t], vtype=GRB.CONTINUOUS)
        od_floor = model.addVars(pr, vtype=GRB.INTEGER, name='od_floor')
        pr = model.addVars(pr, lb=prmin, ub=prmax, vtype=GRB.CONTINUOUS, name='pr')
        theta = {(i, j, t, m): (i, j, t) for i, t, l, j, t_, l_ in varc[2] for m in range(M)}
        lamda = {(i, j, t, m): (i, j, t) for i, t, l, j, t_, l_ in varc[2] for m in range(M)}
        theta = model.addVars(theta, vtype=GRB.CONTINUOUS, name='theta')
        lamda = model.addVars(lamda, vtype=GRB.BINARY, name='lamda')
        ####################################################################################################################################
        # 引入效用函数
        TC = {}
        MT = {}
        V = {}
        TC['a'] = {(i, j, t): pr[i, j, t] * time_[i, j]*time_interval for i, t, l, j, t_, l_ in varc[2]}
        MT['a'] = {(i, j, t): time_[i, j]*time_interval for i, t, l, j, t_, l_ in varc[2]}
        V['a'] = {(i, j, t): 0.4 * TC['a'][i, j, t] + 0.6 * MT['a'][i, j, t] for i, t, l, j, t_, l_ in varc[2]}
        model.addConstrs(V['a'][i, j, t] * sigma <= (od[i, j, t] / OD[i, j, t]) * 1 / points_x[m] + points_y[m] - 1 for
                         i, t, l, j, t_, l_ in varc[2] for m in range(M))
        model.addConstrs(
            gp.quicksum(theta[i, j, t, m] * points_y[m] for m in range(M)) <= V['a'][i, j, t] * sigma for i, t, l, j, t_, l_
            in varc[2])
        model.addConstrs(gp.quicksum(theta[i, j, t, m] * points_x[m] for m in range(M)) == (od[i, j, t] / OD[i, j, t]) for
                         i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(gp.quicksum(theta[i, j, t, m] for m in range(M)) == 1 for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs((gp.quicksum(lamda[i, j, t, m] for m in range(M - 1)) == 1 for i, t, l, j, t_, l_ in varc[2]),
                         name='lamdasum')
        model.addConstrs(theta[i, j, t, 0] <= lamda[i, j, t, 0] for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(
            theta[i, j, t, m] <= lamda[i, j, t, m - 1] + lamda[i, j, t, m] for i, t, l, j, t_, l_ in varc[2] for m in
            range(1, M - 1))
        model.addConstrs(theta[i, j, t, M - 1] <= lamda[i, j, t, M - 2] for i, t, l, j, t_, l_ in varc[2])
        z = model.addVars(y, vtype=GRB.CONTINUOUS, name='z')
        y = model.addVars(y, vtype=GRB.BINARY, name='y')
        model.addConstrs(
            (x_M_a[i, t, l, j, t_, l_] == gp.quicksum((2 ** k) * y[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                        OD[i, j, t] - 2 ** n[i, j, t] + 1) * y[n[i, j, t], i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in
            varc[2]),name='ArcDecomposition')
        model.addConstrs(
            (z[k, i, t, l, j, t_, l_] <= pr[i, j, t] for i, t, l, j, t_, l_ in varc[2] for k in range(n[i, j, t] + 1)),name='price1')
        model.addConstrs(
            (z[k, i, t, l, j, t_, l_] <= bp['prmax'] * y[k, i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in varc[2] for k in
            range(n[i, j, t] + 1)),name='price2')
        model.addConstrs(
            (pr[i, j, t] + bp['prmax'] * (y[k, i, t, l, j, t_, l_] - 1) <= z[k, i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in
            varc[2] for k in range(n[i, j, t] + 1)),name='price3')
        ####################################################################################################################################
        # 车辆相关约束条件
        model.addConstrs(
            gp.quicksum(x_D_a[i, t, l, i, t + 1, max(L[[abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L].index(min([abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L]))], bp['safe'])] for l in L[1:])+
             gp.quicksum(x_C_a[i, t, l, i, t + 1, min(L[[abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L].index(min([abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L]))], 1)] for l in L[:-1])
                         <=bp['Klimit']-(bp['Kmax']-charge[i,t]) for i in S for t in T[1:-1])
        model.addConstrs((x_SC_a[len(S), 0, 1, i, 1, 1] <= (K[i, 0] + Q[i, 0]) * bp['rou'] for i in S),
                         name='station_capacity')
        model.addConstrs(
            (gp.quicksum(x_D_a[i, t, l, i, t + 1, max(L[[abs(l - time_interval * bp['normal_charging_rate'] - s) for s in
                                                         L].index(
                min([abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L]))], bp['safe'])] for l in L[1:]) +
             gp.quicksum(x_C_a[i, t, l, i, t + 1, min(L[[abs(l + time_interval * bp['normal_charging_rate'] - s) for s in
                                                         L].index(
                 min([abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L]))], 1)] for l in L[:-1]) <= K[
                 i, t] * bp['rou']
             for i in S for t in T[1:-1]), name='charging')
        model.addConstrs(x_W_a.sum(i, t, '*', i, t + 1, '*') - Q[i, t] * bp['rou'] <= 0 for i in S for t in T[1:-1])
        model.addConstrs(od_floor[i, j, t] <= od[i, j, t] for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(od[i, j, t] <= od_floor[i, j, t] + 1 - epsilon for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs((x_M_a.sum(i, t, '*', j, t_, '*') - od_floor[i, j, t] <= 0 for i, t, l, j, t_, l_ in varc[2]),
                         name='OD_a')
        model.addConstr(gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= bp['Fmax'],
                        name='source_a')
        model.addConstrs((gp.quicksum(x_arc.sum(i, t, l, '*', '*', '*') for x_arc in x_ARC_a) - gp.quicksum(
            x_arc.sum('*', '*', '*', i, t, l) for x_arc in x_ARC_a) == 0 for i in S for t in T for l in L),
                         name='autonomous_flow')
        model.setParam('OutputFlag', False)
        model.Params.MIPGAP=1.0E-04
        # model.Params.TimeLimit = 2400
        if FS_max_ is not None:
            if FS_min_ is not None:
                model.addConstr(gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= FS_min_,
                                name='source_min')
                model.addConstr(FS_max_-gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= 0,
                                name='source_max')
                model.Params.MIPGap = 1.0E-03
                model.Params.TimeLimit = 7200*2
        error=0.0089
        gamma=error/np.sum(charge)/2
        ####################################################################################################################################
        # 定义目标函数
        if FS_max_ is not None:
            if FS_min_ is not None:
                obj = gp.quicksum(
                    (gp.quicksum((2 ** k) * z[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                            OD[i, j, t] - 2 ** n[i, j, t] + 1) * z[n[i, j, t], i, t, l, j, t_, l_]) * time_[
                        i, j] * time_interval for i, t, l, j, t_, l_ in
                    varc[2]) + gp.quicksum(
                    x_D_a[i, t, l, j, t_, l_] * time_interval * (bp['re']+l*gamma) for i, t, l, j, t_, l_ in varc[6]) - gp.quicksum(
                    x_R_a[i, t, l, j, t_, l_] * time_[i, j] * time_interval * (bp['ce']) for i, t, l, j, t_, l_ in
                    varc[3]) - gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] * bp['ca'] for i in S) - gp.quicksum(
                    Q[i, t] * bp['rou'] for i in S for t in T) * bp['cp'] * time_interval - gp.quicksum(
                    K[i, t] * bp['rou'] for i in S for t in T) * bp['cs'] * time_interval
        else:
            obj = gp.quicksum(
                (gp.quicksum((2 ** k) * z[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                            OD[i, j, t] - 2 ** n[i, j, t] + 1) * z[n[i, j, t], i, t, l, j, t_, l_]) * time_[
                    i, j] * time_interval for i, t, l, j, t_, l_ in
                varc[2]) + gp.quicksum(
                x_D_a[i, t, l, j, t_, l_] * time_interval * (bp['re']) for i, t, l, j, t_, l_ in varc[6]) - gp.quicksum(
                x_R_a[i, t, l, j, t_, l_] * time_[i, j] * time_interval * (bp['ce']) for i, t, l, j, t_, l_ in
                varc[3]) - gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] * bp['ca'] for i in S) - gp.quicksum(
                Q[i, t] * bp['rou'] for i in S for t in T) * bp['cp'] * time_interval - gp.quicksum(
                K[i, t] * bp['rou'] for i in S for t in T) * bp['cs'] * time_interval
        model.setObjective(obj, GRB.MAXIMIZE)
        model.update()


        # model.Params.MIPGap = 1.0E-03
        # model.Params.TimeLimit = 2400
        # model.Params.TimeLimit = 3600 * 2
        # model.Params.Outputflag = 0

        model.optimize()
        _time_=model.runtime
        FS=0
        x_M_a_ = []
        # Arc_indices=[]
        od_floor_={}
        # price123=[[],[],[]]
        for i,t,l,j,t_,l_ in varc[2]:
            od_floor_[i,j,t]=od_floor[i,j,t].X
            # for k in range(n[i, j, t] + 1):
            #     price123[0].append(model.getConstrByName('price1[{},{},{},{},{},{},{}]'.format(i,t,l,j,t_,l_,k)).index)
            #     price123[1].append(model.getConstrByName('price2[{},{},{},{},{},{},{}]'.format(i, t, l, j, t_, l_,k)).index)
            #     price123[2].append(model.getConstrByName('price3[{},{},{},{},{},{},{}]'.format(i, t, l, j, t_, l_,k)).index)
        for i,t,l,j,t_,l_ in varc[2]:
            if od_floor[i,j,t].X>0:
                x_M_a_.append(x_M_a[i,t,l,j,t_,l_].X)
                # Arc_indices.append(model.getConstrByName('ArcDecomposition[{},{},{},{},{},{}]'.format(i,t,l,j,t_,l_)).index)
            else:
                x_M_a_.append(-1)
        # for i, t, l, j, t_, l_ in varc[2]:
        #     x_M_a_.append(x_M_a[i, t, l, j, t_, l_].X)
        for i, t, l, j, t_, l_ in varc[0]:
            FS+=x_SC_a[i, t, l, j, t_, l_].X
        return np.array(model.X), model.varname, np.array(list(od_floor_.values())), np.array(x_M_a_),new,FS,_time_,model.objval
            # ,price123,Arc_indices
    # print('\nprmin模型\n')
    sol_min,varnames_min,od_floor_min,xMa_min,new,FS_min,time1,_=MILP_model(bp['prmin'],bp['prmin'],None,None,None,None)
    # print('\nprmax模型\n')
    sol_max,varnames_max,od_floor_max,xMa_max,new,FS_max,time2,_=MILP_model(bp['prmax'],bp['prmax'],None,None,None,None)
    start=time.time()
    delta_sigma=100
    eta=0.9
    # 调整价格变量上下界
    lb=np.zeros_like(od_floor_min)
    ub=np.zeros_like(od_floor_max)
    condition1= od_floor_min>od_floor_max
    condition2= od_floor_min==od_floor_max
    condition3= od_floor_min==0
    condition4= od_floor_min>0
    lb[np.where(condition1)]=bp['prmin']
    ub[np.where(condition1)]=bp['prmax']
    lb[np.where(np.logical_and(condition2,condition3))]=bp['prmin']
    ub[np.where(np.logical_and(condition2,condition3))]=bp['prmin']
    lb[np.where(np.logical_and(condition2,condition4))]=bp['prmax']
    ub[np.where(np.logical_and(condition2,condition4))]=bp['prmax']

    # 调整服务弧上下界
    xMa_lb=np.zeros_like(xMa_min)
    xMa_ub=np.array(new)
    condition5= xMa_min==xMa_max
    condition6= xMa_min!=-1
    xMa_lb[np.where(np.logical_and(condition5,condition6))]=xMa_min[np.where(np.logical_and(condition5,condition6))]
    xMa_ub[np.where(np.logical_and(condition5,condition6))]=xMa_max[np.where(np.logical_and(condition5,condition6))]
    time3=0
    tmp_time=0
    while True:
        FS_min_=FS_min+delta_sigma
        FS_max_=FS_max-delta_sigma
        tmp_time+=time3+time.time()-start
        sol,varnames,_,_,_,FS,time3,objval=MILP_model(lb,ub,xMa_lb,xMa_ub,FS_min_,FS_max_)
        start=time.time()
        condition7= FS==FS_min_
        condition8= FS==FS_max_
        if np.logical_or(condition7,condition8):
            FS_min=FS
            FS_max=FS
            delta_sigma=int(max(1,eta*delta_sigma))
        else:
            break
    print('目标函数值：',objval)
    print('求解时间：',time1+time2+tmp_time+time3+time.time()-start)
    df = pd.DataFrame({'varnames': varnames, 'solotion': sol})
    # writer = pd.ExcelWriter('computational results[{}].xlsx'.format(num))
    # df.to_excel(writer, index=False)
    # writer._save()
    df.to_csv('computational results[{}].csv'.format(num))



def algorithm_starta(points_x,points_y,M,num,sig,PD):
    from BasicParameter import readBP
    time_interval, T, S, L, bp, distance, time_, battery, OD, varc, normal, charge = readBP(PD)
    # OD = 0.4 * OD
    def MILP_model(pricemin,pricemax,xMa_lb,xMa_ub,FS_min_,FS_max_):
        epsilon = 1.0E-03
        model = gp.Model('IP')
        ####################################################################################################################################
        # 配置部分
        K = {}
        Q = {}
        for i in S:
            for t in T:
                K[i, t] = model.addVar(lb=0, ub=charge[i, t] / bp['rou'], vtype=GRB.CONTINUOUS,
                                       name='K[{},{}]'.format(i, t))
                Q[i, t] = model.addVar(lb=0, ub=normal[i, t] / bp['rou'], vtype=GRB.CONTINUOUS,
                                       name='Q[{},{}]'.format(i, t))
        # 下面是车辆部分
        # 定义弧
        x_SC_a = model.addVars(varc[0], lb=0, ub=bp['Kmax'] + bp['Qmax'], vtype=GRB.INTEGER, name='x_a_SC')
        x_C_a = model.addVars(varc[1], lb=0, ub=bp['Kmax'], vtype=GRB.INTEGER, name='x_a_C')
        new = []
        for i, t, l, j, t_, l_ in varc[2]:
            new.append(OD[i, j, t])
        if xMa_lb is None:
            if xMa_ub is None:
                x_M_a = model.addVars(varc[2], lb=0, ub=new, vtype=GRB.INTEGER, name='x_a_M')
        else:
            x_M_a = model.addVars(varc[2], lb=xMa_lb, ub=xMa_ub, vtype=GRB.INTEGER, name='x_a_M')
        x_R_a = model.addVars(varc[3], lb=0, ub=bp['Fmax'], vtype=GRB.INTEGER, name='x_a_R')
        x_SK_a = model.addVars(varc[4], lb=0, ub=bp['Kmax'] + bp['Qmax'], vtype=GRB.INTEGER, name='x_a_SK')
        x_W_a = model.addVars(varc[5], lb=0, ub=bp['Qmax'], vtype=GRB.INTEGER, name='x_a_W')
        x_D_a = model.addVars(varc[6], lb=0, ub=bp['Kmax'], vtype=GRB.INTEGER, name='x_a_D')
        for i, t, l, j, t_, l_ in varc[6]:
            if t not in T[4 * 2:4 * 2 + 4 * 3]:
                if t not in T[4 * 10:4 * 10 + 4 * 5]:
                    x_D_a[i, t, l, j, t_, l_].ub = 0
        x_ARC_a = [x_SC_a, x_M_a, x_C_a, x_R_a, x_SK_a, x_W_a, x_D_a]
        n = np.zeros((len(S), len(S), len(T)), dtype=int)
        for i in S:
            for j in S:
                for t in T:
                    n[i, j, t] = int(np.floor(np.log2(OD[i, j, t] + 1)))
        y = {(k, i, t, l, j, t_, l_): 0 for i, t, l, j, t_, l_ in varc[2] for k in range(n[i, j, t] + 1)}
        # ##############################
        pr = {(i, j, t): 0 for i, t, l, j, t_, l_ in varc[2]}
        sigma = -sig
        prmin = pricemin
        prmax = pricemax
        od={}
        for i, j, t in pr:
            od[i, j, t] = model.addVar(ub=OD[i, j, t], vtype=GRB.CONTINUOUS)
        od_floor = model.addVars(pr, vtype=GRB.INTEGER, name='od_floor')
        pr = model.addVars(pr, lb=prmin, ub=prmax, vtype=GRB.CONTINUOUS, name='pr')
        theta = {(i, j, t, m): (i, j, t) for i, t, l, j, t_, l_ in varc[2] for m in range(M)}
        lamda = {(i, j, t, m): (i, j, t) for i, t, l, j, t_, l_ in varc[2] for m in range(M)}
        theta = model.addVars(theta, vtype=GRB.CONTINUOUS, name='theta')
        lamda = model.addVars(lamda, vtype=GRB.BINARY, name='lamda')
        ####################################################################################################################################
        # 引入效用函数
        TC = {}
        MT = {}
        V = {}
        TC['a'] = {(i, j, t): pr[i, j, t] * time_[i, j]*time_interval for i, t, l, j, t_, l_ in varc[2]}
        MT['a'] = {(i, j, t): time_[i, j]*time_interval for i, t, l, j, t_, l_ in varc[2]}
        V['a'] = {(i, j, t): 0.4 * TC['a'][i, j, t] + 0.6 * MT['a'][i, j, t] for i, t, l, j, t_, l_ in varc[2]}
        model.addConstrs(V['a'][i, j, t] * sigma <= (od[i, j, t] / OD[i, j, t]) * 1 / points_x[m] + points_y[m] - 1 for
                         i, t, l, j, t_, l_ in varc[2] for m in range(M))
        model.addConstrs(
            gp.quicksum(theta[i, j, t, m] * points_y[m] for m in range(M)) <= V['a'][i, j, t] * sigma for i, t, l, j, t_, l_
            in varc[2])
        model.addConstrs(gp.quicksum(theta[i, j, t, m] * points_x[m] for m in range(M)) == (od[i, j, t] / OD[i, j, t]) for
                         i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(gp.quicksum(theta[i, j, t, m] for m in range(M)) == 1 for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs((gp.quicksum(lamda[i, j, t, m] for m in range(M - 1)) == 1 for i, t, l, j, t_, l_ in varc[2]),
                         name='lamdasum')
        model.addConstrs(theta[i, j, t, 0] <= lamda[i, j, t, 0] for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(
            theta[i, j, t, m] <= lamda[i, j, t, m - 1] + lamda[i, j, t, m] for i, t, l, j, t_, l_ in varc[2] for m in
            range(1, M - 1))
        model.addConstrs(theta[i, j, t, M - 1] <= lamda[i, j, t, M - 2] for i, t, l, j, t_, l_ in varc[2])
        z = model.addVars(y, vtype=GRB.CONTINUOUS, name='z')
        y = model.addVars(y, vtype=GRB.BINARY, name='y')
        model.addConstrs(
            (x_M_a[i, t, l, j, t_, l_] == gp.quicksum((2 ** k) * y[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                        OD[i, j, t] - 2 ** n[i, j, t] + 1) * y[n[i, j, t], i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in
            varc[2]),name='ArcDecomposition')
        model.addConstrs(
            (z[k, i, t, l, j, t_, l_] <= pr[i, j, t] for i, t, l, j, t_, l_ in varc[2] for k in range(n[i, j, t] + 1)),name='price1')
        model.addConstrs(
            (z[k, i, t, l, j, t_, l_] <= bp['prmax'] * y[k, i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in varc[2] for k in
            range(n[i, j, t] + 1)),name='price2')
        model.addConstrs(
            (pr[i, j, t] + bp['prmax'] * (y[k, i, t, l, j, t_, l_] - 1) <= z[k, i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in
            varc[2] for k in range(n[i, j, t] + 1)),name='price3')
        ####################################################################################################################################
        # 车辆相关约束条件
        model.addConstrs(
            gp.quicksum(x_D_a[i, t, l, i, t + 1, max(L[[abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L].index(min([abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L]))], bp['safe'])] for l in L[1:])+
             gp.quicksum(x_C_a[i, t, l, i, t + 1, min(L[[abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L].index(min([abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L]))], 1)] for l in L[:-1])
                         <=bp['Klimit']-(bp['Kmax']-charge[i,t]) for i in S for t in T[1:-1])
        model.addConstrs((x_SC_a[len(S), 0, 1, i, 1, 1] <= (K[i, 0] + Q[i, 0]) * bp['rou'] for i in S),
                         name='station_capacity')
        model.addConstrs(
            (gp.quicksum(x_D_a[i, t, l, i, t + 1, max(L[[abs(l - time_interval * bp['normal_charging_rate'] - s) for s in
                                                         L].index(
                min([abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L]))], bp['safe'])] for l in L[1:]) +
             gp.quicksum(x_C_a[i, t, l, i, t + 1, min(L[[abs(l + time_interval * bp['normal_charging_rate'] - s) for s in
                                                         L].index(
                 min([abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L]))], 1)] for l in L[:-1]) <= K[
                 i, t] * bp['rou']
             for i in S for t in T[1:-1]), name='charging')
        model.addConstrs(x_W_a.sum(i, t, '*', i, t + 1, '*') - Q[i, t] * bp['rou'] <= 0 for i in S for t in T[1:-1])
        model.addConstrs(od_floor[i, j, t] <= od[i, j, t] for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(od[i, j, t] <= od_floor[i, j, t] + 1 - epsilon for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs((x_M_a.sum(i, t, '*', j, t_, '*') - od_floor[i, j, t] <= 0 for i, t, l, j, t_, l_ in varc[2]),
                         name='OD_a')
        model.addConstr(gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= bp['Fmax'],
                        name='source_a')
        model.addConstrs((gp.quicksum(x_arc.sum(i, t, l, '*', '*', '*') for x_arc in x_ARC_a) - gp.quicksum(
            x_arc.sum('*', '*', '*', i, t, l) for x_arc in x_ARC_a) == 0 for i in S for t in T for l in L),
                         name='autonomous_flow')
        model.setParam('OutputFlag', False)
        model.Params.MIPGAP=1.0E-04
        # model.Params.TimeLimit = 2400
        if FS_max_ is not None:
            if FS_min_ is not None:
                model.addConstr(gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= FS_min_,
                                name='source_min')
                model.addConstr(FS_max_-gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= 0,
                                name='source_max')
                model.Params.MIPGap = 1.0E-03
                model.Params.TimeLimit = 7200
        error=0.0089
        gamma=error/np.sum(charge)/2
        ####################################################################################################################################
        # 定义目标函数
        if FS_max_ is not None:
            if FS_min_ is not None:
                obj = gp.quicksum(
                    (gp.quicksum((2 ** k) * z[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                            OD[i, j, t] - 2 ** n[i, j, t] + 1) * z[n[i, j, t], i, t, l, j, t_, l_]) * time_[
                        i, j] * time_interval for i, t, l, j, t_, l_ in
                    varc[2]) + gp.quicksum(
                    x_D_a[i, t, l, j, t_, l_] * time_interval * (bp['re']+l*gamma) for i, t, l, j, t_, l_ in varc[6]) - gp.quicksum(
                    x_R_a[i, t, l, j, t_, l_] * time_[i, j] * time_interval * (bp['ce']) for i, t, l, j, t_, l_ in
                    varc[3]) - gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] * bp['ca'] for i in S) - gp.quicksum(
                    Q[i, t] * bp['rou'] for i in S for t in T) * bp['cp'] * time_interval - gp.quicksum(
                    K[i, t] * bp['rou'] for i in S for t in T) * bp['cs'] * time_interval
        else:
            obj = gp.quicksum(
                (gp.quicksum((2 ** k) * z[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                            OD[i, j, t] - 2 ** n[i, j, t] + 1) * z[n[i, j, t], i, t, l, j, t_, l_]) * time_[
                    i, j] * time_interval for i, t, l, j, t_, l_ in
                varc[2]) + gp.quicksum(
                x_D_a[i, t, l, j, t_, l_] * time_interval * (bp['re']) for i, t, l, j, t_, l_ in varc[6]) - gp.quicksum(
                x_R_a[i, t, l, j, t_, l_] * time_[i, j] * time_interval * (bp['ce']) for i, t, l, j, t_, l_ in
                varc[3]) - gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] * bp['ca'] for i in S) - gp.quicksum(
                Q[i, t] * bp['rou'] for i in S for t in T) * bp['cp'] * time_interval - gp.quicksum(
                K[i, t] * bp['rou'] for i in S for t in T) * bp['cs'] * time_interval
        model.setObjective(obj, GRB.MAXIMIZE)
        model.update()


        # model.Params.MIPGap = 1.0E-03
        # model.Params.TimeLimit = 2400
        # model.Params.TimeLimit = 3600 * 2
        # model.Params.Outputflag = 0

        model.optimize()
        _time_=model.runtime
        FS=0
        x_M_a_ = []
        # Arc_indices=[]
        od_floor_={}
        # price123=[[],[],[]]
        for i,t,l,j,t_,l_ in varc[2]:
            od_floor_[i,j,t]=od_floor[i,j,t].X
            # for k in range(n[i, j, t] + 1):
            #     price123[0].append(model.getConstrByName('price1[{},{},{},{},{},{},{}]'.format(i,t,l,j,t_,l_,k)).index)
            #     price123[1].append(model.getConstrByName('price2[{},{},{},{},{},{},{}]'.format(i, t, l, j, t_, l_,k)).index)
            #     price123[2].append(model.getConstrByName('price3[{},{},{},{},{},{},{}]'.format(i, t, l, j, t_, l_,k)).index)
        for i,t,l,j,t_,l_ in varc[2]:
            if od_floor[i,j,t].X>0:
                x_M_a_.append(x_M_a[i,t,l,j,t_,l_].X)
                # Arc_indices.append(model.getConstrByName('ArcDecomposition[{},{},{},{},{},{}]'.format(i,t,l,j,t_,l_)).index)
            else:
                x_M_a_.append(-1)
        # for i, t, l, j, t_, l_ in varc[2]:
        #     x_M_a_.append(x_M_a[i, t, l, j, t_, l_].X)
        for i, t, l, j, t_, l_ in varc[0]:
            FS+=x_SC_a[i, t, l, j, t_, l_].X
        return np.array(model.X), model.varname, np.array(list(od_floor_.values())), np.array(x_M_a_),new,FS,_time_,model.objval
            # ,price123,Arc_indices
    # print('\nprmin模型\n')
    sol_min,varnames_min,od_floor_min,xMa_min,new,FS_min,time1,_=MILP_model(bp['prmin'],bp['prmin'],None,None,None,None)
    # print('\nprmax模型\n')
    sol_max,varnames_max,od_floor_max,xMa_max,new,FS_max,time2,_=MILP_model(bp['prmax'],bp['prmax'],None,None,None,None)
    start=time.time()
    delta_sigma=100
    eta=0.9
    # 调整价格变量上下界
    lb=np.zeros_like(od_floor_min)
    ub=np.zeros_like(od_floor_max)
    condition1= od_floor_min>od_floor_max
    condition2= od_floor_min==od_floor_max
    condition3= od_floor_min==0
    condition4= od_floor_min>0
    lb[np.where(condition1)]=bp['prmin']
    ub[np.where(condition1)]=bp['prmax']
    lb[np.where(np.logical_and(condition2,condition3))]=bp['prmin']
    ub[np.where(np.logical_and(condition2,condition3))]=bp['prmin']
    lb[np.where(np.logical_and(condition2,condition4))]=bp['prmax']
    ub[np.where(np.logical_and(condition2,condition4))]=bp['prmax']

    # 调整服务弧上下界
    xMa_lb=np.zeros_like(xMa_min)
    xMa_ub=np.array(new)
    condition5= xMa_min==xMa_max
    condition6= xMa_min!=-1
    xMa_lb[np.where(np.logical_and(condition5,condition6))]=xMa_min[np.where(np.logical_and(condition5,condition6))]
    xMa_ub[np.where(np.logical_and(condition5,condition6))]=xMa_max[np.where(np.logical_and(condition5,condition6))]
    time3=0
    tmp_time=0
    while True:
        FS_min_=FS_min+delta_sigma
        FS_max_=FS_max-delta_sigma
        tmp_time+=time3+time.time()-start
        sol,varnames,_,_,_,FS,time3,objval=MILP_model(lb,ub,xMa_lb,xMa_ub,FS_min_,FS_max_)
        start=time.time()
        condition7= FS==FS_min_
        condition8= FS==FS_max_
        if np.logical_or(condition7,condition8):
            FS_min=FS
            FS_max=FS
            delta_sigma=int(max(1,eta*delta_sigma))
        else:
            break
    print('目标函数值：',objval)
    print('求解时间：',time1+time2+tmp_time+time3+time.time()-start)
    df = pd.DataFrame({'varnames': varnames, 'solution': sol})
    # writer = pd.ExcelWriter('computational results[{}].xlsx'.format(num))
    # df.to_excel(writer, index=False)
    # writer._save()
    df.to_csv('computational results[{}].csv'.format(num))


def algorithm_startb(points_x,points_y,M,num,sig):
    from BasicParameter import readBP
    time_interval, T, S, L, bp, distance, time_, battery, OD, varc, normal, charge = readBP()
    OD = 0.7 * OD
    def MILP_model(pricemin,pricemax,xMa_lb,xMa_ub,FS_min_,FS_max_):
        epsilon = 1.0E-03
        model = gp.Model('IP')
        ####################################################################################################################################
        # 配置部分
        K = {}
        Q = {}
        for i in S:
            for t in T:
                K[i, t] = model.addVar(lb=0, ub=charge[i, t] / bp['rou'], vtype=GRB.CONTINUOUS,
                                       name='K[{},{}]'.format(i, t))
                Q[i, t] = model.addVar(lb=0, ub=normal[i, t] / bp['rou'], vtype=GRB.CONTINUOUS,
                                       name='Q[{},{}]'.format(i, t))
        # 下面是车辆部分
        # 定义弧
        x_SC_a = model.addVars(varc[0], lb=0, ub=bp['Kmax'] + bp['Qmax'], vtype=GRB.INTEGER, name='x_a_SC')
        x_C_a = model.addVars(varc[1], lb=0, ub=bp['Kmax'], vtype=GRB.INTEGER, name='x_a_C')
        new = []
        for i, t, l, j, t_, l_ in varc[2]:
            new.append(OD[i, j, t])
        if xMa_lb is None:
            if xMa_ub is None:
                x_M_a = model.addVars(varc[2], lb=0, ub=new, vtype=GRB.INTEGER, name='x_a_M')
        else:
            x_M_a = model.addVars(varc[2], lb=xMa_lb, ub=xMa_ub, vtype=GRB.INTEGER, name='x_a_M')
        x_R_a = model.addVars(varc[3], lb=0, ub=bp['Fmax'], vtype=GRB.INTEGER, name='x_a_R')
        x_SK_a = model.addVars(varc[4], lb=0, ub=bp['Kmax'] + bp['Qmax'], vtype=GRB.INTEGER, name='x_a_SK')
        x_W_a = model.addVars(varc[5], lb=0, ub=bp['Qmax'], vtype=GRB.INTEGER, name='x_a_W')
        x_D_a = model.addVars(varc[6], lb=0, ub=bp['Kmax'], vtype=GRB.INTEGER, name='x_a_D')
        for i, t, l, j, t_, l_ in varc[6]:
            if t not in T[4 * 2:4 * 2 + 4 * 3]:
                if t not in T[4 * 10:4 * 10 + 4 * 5]:
                    x_D_a[i, t, l, j, t_, l_].ub = 0
        x_ARC_a = [x_SC_a, x_M_a, x_C_a, x_R_a, x_SK_a, x_W_a, x_D_a]
        n = np.zeros((len(S), len(S), len(T)), dtype=int)
        for i in S:
            for j in S:
                for t in T:
                    n[i, j, t] = int(np.floor(np.log2(OD[i, j, t] + 1)))
        y = {(k, i, t, l, j, t_, l_): 0 for i, t, l, j, t_, l_ in varc[2] for k in range(n[i, j, t] + 1)}
        # ##############################
        pr = {(i, j, t): 0 for i, t, l, j, t_, l_ in varc[2]}
        sigma = -sig
        prmin = pricemin
        prmax = pricemax
        od={}
        for i, j, t in pr:
            od[i, j, t] = model.addVar(ub=OD[i, j, t], vtype=GRB.CONTINUOUS)
        od_floor = model.addVars(pr, vtype=GRB.INTEGER, name='od_floor')
        pr = model.addVars(pr, lb=prmin, ub=prmax, vtype=GRB.CONTINUOUS, name='pr')
        theta = {(i, j, t, m): (i, j, t) for i, t, l, j, t_, l_ in varc[2] for m in range(M)}
        lamda = {(i, j, t, m): (i, j, t) for i, t, l, j, t_, l_ in varc[2] for m in range(M)}
        theta = model.addVars(theta, vtype=GRB.CONTINUOUS, name='theta')
        lamda = model.addVars(lamda, vtype=GRB.BINARY, name='lamda')
        ####################################################################################################################################
        # 引入效用函数
        TC = {}
        MT = {}
        V = {}
        TC['a'] = {(i, j, t): pr[i, j, t] * time_[i, j]*time_interval for i, t, l, j, t_, l_ in varc[2]}
        MT['a'] = {(i, j, t): time_[i, j]*time_interval for i, t, l, j, t_, l_ in varc[2]}
        V['a'] = {(i, j, t): 0.4 * TC['a'][i, j, t] + 0.6 * MT['a'][i, j, t] for i, t, l, j, t_, l_ in varc[2]}
        model.addConstrs(V['a'][i, j, t] * sigma <= (od[i, j, t] / OD[i, j, t]) * 1 / points_x[m] + points_y[m] - 1 for
                         i, t, l, j, t_, l_ in varc[2] for m in range(M))
        model.addConstrs(
            gp.quicksum(theta[i, j, t, m] * points_y[m] for m in range(M)) <= V['a'][i, j, t] * sigma for i, t, l, j, t_, l_
            in varc[2])
        model.addConstrs(gp.quicksum(theta[i, j, t, m] * points_x[m] for m in range(M)) == (od[i, j, t] / OD[i, j, t]) for
                         i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(gp.quicksum(theta[i, j, t, m] for m in range(M)) == 1 for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs((gp.quicksum(lamda[i, j, t, m] for m in range(M - 1)) == 1 for i, t, l, j, t_, l_ in varc[2]),
                         name='lamdasum')
        model.addConstrs(theta[i, j, t, 0] <= lamda[i, j, t, 0] for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(
            theta[i, j, t, m] <= lamda[i, j, t, m - 1] + lamda[i, j, t, m] for i, t, l, j, t_, l_ in varc[2] for m in
            range(1, M - 1))
        model.addConstrs(theta[i, j, t, M - 1] <= lamda[i, j, t, M - 2] for i, t, l, j, t_, l_ in varc[2])
        z = model.addVars(y, vtype=GRB.CONTINUOUS, name='z')
        y = model.addVars(y, vtype=GRB.BINARY, name='y')
        model.addConstrs(
            (x_M_a[i, t, l, j, t_, l_] == gp.quicksum((2 ** k) * y[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                        OD[i, j, t] - 2 ** n[i, j, t] + 1) * y[n[i, j, t], i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in
            varc[2]),name='ArcDecomposition')
        model.addConstrs(
            (z[k, i, t, l, j, t_, l_] <= pr[i, j, t] for i, t, l, j, t_, l_ in varc[2] for k in range(n[i, j, t] + 1)),name='price1')
        model.addConstrs(
            (z[k, i, t, l, j, t_, l_] <= bp['prmax'] * y[k, i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in varc[2] for k in
            range(n[i, j, t] + 1)),name='price2')
        model.addConstrs(
            (pr[i, j, t] + bp['prmax'] * (y[k, i, t, l, j, t_, l_] - 1) <= z[k, i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in
            varc[2] for k in range(n[i, j, t] + 1)),name='price3')
        ####################################################################################################################################
        # 车辆相关约束条件
        model.addConstrs(
            gp.quicksum(x_D_a[i, t, l, i, t + 1, max(L[[abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L].index(min([abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L]))], bp['safe'])] for l in L[1:])+
             gp.quicksum(x_C_a[i, t, l, i, t + 1, min(L[[abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L].index(min([abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L]))], 1)] for l in L[:-1])
                         <=bp['Klimit']-(bp['Kmax']-charge[i,t]) for i in S for t in T[1:-1])
        model.addConstrs((x_SC_a[len(S), 0, 1, i, 1, 1] <= (K[i, 0] + Q[i, 0]) * bp['rou'] for i in S),
                         name='station_capacity')
        model.addConstrs(
            (gp.quicksum(x_D_a[i, t, l, i, t + 1, max(L[[abs(l - time_interval * bp['normal_charging_rate'] - s) for s in
                                                         L].index(
                min([abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L]))], bp['safe'])] for l in L[1:]) +
             gp.quicksum(x_C_a[i, t, l, i, t + 1, min(L[[abs(l + time_interval * bp['normal_charging_rate'] - s) for s in
                                                         L].index(
                 min([abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L]))], 1)] for l in L[:-1]) <= K[
                 i, t] * bp['rou']
             for i in S for t in T[1:-1]), name='charging')
        model.addConstrs(x_W_a.sum(i, t, '*', i, t + 1, '*') - Q[i, t] * bp['rou'] <= 0 for i in S for t in T[1:-1])
        model.addConstrs(od_floor[i, j, t] <= od[i, j, t] for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(od[i, j, t] <= od_floor[i, j, t] + 1 - epsilon for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs((x_M_a.sum(i, t, '*', j, t_, '*') - od_floor[i, j, t] <= 0 for i, t, l, j, t_, l_ in varc[2]),
                         name='OD_a')
        model.addConstr(gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= bp['Fmax'],
                        name='source_a')
        model.addConstrs((gp.quicksum(x_arc.sum(i, t, l, '*', '*', '*') for x_arc in x_ARC_a) - gp.quicksum(
            x_arc.sum('*', '*', '*', i, t, l) for x_arc in x_ARC_a) == 0 for i in S for t in T for l in L),
                         name='autonomous_flow')
        model.setParam('OutputFlag', False)
        model.Params.MIPGAP=1.0E-04
        # model.Params.TimeLimit = 2400
        if FS_max_ is not None:
            if FS_min_ is not None:
                model.addConstr(gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= FS_min_,
                                name='source_min')
                model.addConstr(FS_max_-gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= 0,
                                name='source_max')
                model.Params.MIPGap = 1.0E-03
                model.Params.TimeLimit = 7200
        error=0.0089
        gamma=error/np.sum(charge)/2
        ####################################################################################################################################
        # 定义目标函数
        if FS_max_ is not None:
            if FS_min_ is not None:
                obj = gp.quicksum(
                    (gp.quicksum((2 ** k) * z[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                            OD[i, j, t] - 2 ** n[i, j, t] + 1) * z[n[i, j, t], i, t, l, j, t_, l_]) * time_[
                        i, j] * time_interval for i, t, l, j, t_, l_ in
                    varc[2]) + gp.quicksum(
                    x_D_a[i, t, l, j, t_, l_] * time_interval * (bp['re']+l*gamma) for i, t, l, j, t_, l_ in varc[6]) - gp.quicksum(
                    x_R_a[i, t, l, j, t_, l_] * time_[i, j] * time_interval * (bp['ce']) for i, t, l, j, t_, l_ in
                    varc[3]) - gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] * bp['ca'] for i in S) - gp.quicksum(
                    Q[i, t] * bp['rou'] for i in S for t in T) * bp['cp'] * time_interval - gp.quicksum(
                    K[i, t] * bp['rou'] for i in S for t in T) * bp['cs'] * time_interval
        else:
            obj = gp.quicksum(
                (gp.quicksum((2 ** k) * z[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                            OD[i, j, t] - 2 ** n[i, j, t] + 1) * z[n[i, j, t], i, t, l, j, t_, l_]) * time_[
                    i, j] * time_interval for i, t, l, j, t_, l_ in
                varc[2]) + gp.quicksum(
                x_D_a[i, t, l, j, t_, l_] * time_interval * (bp['re']) for i, t, l, j, t_, l_ in varc[6]) - gp.quicksum(
                x_R_a[i, t, l, j, t_, l_] * time_[i, j] * time_interval * (bp['ce']) for i, t, l, j, t_, l_ in
                varc[3]) - gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] * bp['ca'] for i in S) - gp.quicksum(
                Q[i, t] * bp['rou'] for i in S for t in T) * bp['cp'] * time_interval - gp.quicksum(
                K[i, t] * bp['rou'] for i in S for t in T) * bp['cs'] * time_interval
        model.setObjective(obj, GRB.MAXIMIZE)
        model.update()


        # model.Params.MIPGap = 1.0E-03
        # model.Params.TimeLimit = 2400
        # model.Params.TimeLimit = 3600 * 2
        # model.Params.Outputflag = 0

        model.optimize()
        _time_=model.runtime
        FS=0
        x_M_a_ = []
        # Arc_indices=[]
        od_floor_={}
        # price123=[[],[],[]]
        for i,t,l,j,t_,l_ in varc[2]:
            od_floor_[i,j,t]=od_floor[i,j,t].X
            # for k in range(n[i, j, t] + 1):
            #     price123[0].append(model.getConstrByName('price1[{},{},{},{},{},{},{}]'.format(i,t,l,j,t_,l_,k)).index)
            #     price123[1].append(model.getConstrByName('price2[{},{},{},{},{},{},{}]'.format(i, t, l, j, t_, l_,k)).index)
            #     price123[2].append(model.getConstrByName('price3[{},{},{},{},{},{},{}]'.format(i, t, l, j, t_, l_,k)).index)
        for i,t,l,j,t_,l_ in varc[2]:
            if od_floor[i,j,t].X>0:
                x_M_a_.append(x_M_a[i,t,l,j,t_,l_].X)
                # Arc_indices.append(model.getConstrByName('ArcDecomposition[{},{},{},{},{},{}]'.format(i,t,l,j,t_,l_)).index)
            else:
                x_M_a_.append(-1)
        # for i, t, l, j, t_, l_ in varc[2]:
        #     x_M_a_.append(x_M_a[i, t, l, j, t_, l_].X)
        for i, t, l, j, t_, l_ in varc[0]:
            FS+=x_SC_a[i, t, l, j, t_, l_].X
        return np.array(model.X), model.varname, np.array(list(od_floor_.values())), np.array(x_M_a_),new,FS,_time_,model.objval
            # ,price123,Arc_indices
    # print('\nprmin模型\n')
    sol_min,varnames_min,od_floor_min,xMa_min,new,FS_min,time1,_=MILP_model(bp['prmin'],bp['prmin'],None,None,None,None)
    # print('\nprmax模型\n')
    sol_max,varnames_max,od_floor_max,xMa_max,new,FS_max,time2,_=MILP_model(bp['prmax'],bp['prmax'],None,None,None,None)
    start=time.time()
    delta_sigma=100
    eta=0.9
    # 调整价格变量上下界
    lb=np.zeros_like(od_floor_min)
    ub=np.zeros_like(od_floor_max)
    condition1= od_floor_min>od_floor_max
    condition2= od_floor_min==od_floor_max
    condition3= od_floor_min==0
    condition4= od_floor_min>0
    lb[np.where(condition1)]=bp['prmin']
    ub[np.where(condition1)]=bp['prmax']
    lb[np.where(np.logical_and(condition2,condition3))]=bp['prmin']
    ub[np.where(np.logical_and(condition2,condition3))]=bp['prmin']
    lb[np.where(np.logical_and(condition2,condition4))]=bp['prmax']
    ub[np.where(np.logical_and(condition2,condition4))]=bp['prmax']

    # 调整服务弧上下界
    xMa_lb=np.zeros_like(xMa_min)
    xMa_ub=np.array(new)
    condition5= xMa_min==xMa_max
    condition6= xMa_min!=-1
    xMa_lb[np.where(np.logical_and(condition5,condition6))]=xMa_min[np.where(np.logical_and(condition5,condition6))]
    xMa_ub[np.where(np.logical_and(condition5,condition6))]=xMa_max[np.where(np.logical_and(condition5,condition6))]
    time3=0
    tmp_time=0
    while True:
        FS_min_=FS_min+delta_sigma
        FS_max_=FS_max-delta_sigma
        tmp_time+=time3+time.time()-start
        sol,varnames,_,_,_,FS,time3,objval=MILP_model(lb,ub,xMa_lb,xMa_ub,FS_min_,FS_max_)
        start=time.time()
        condition7= FS==FS_min_
        condition8= FS==FS_max_
        if np.logical_or(condition7,condition8):
            FS_min=FS
            FS_max=FS
            delta_sigma=int(max(1,eta*delta_sigma))
        else:
            break
    print('目标函数值：',objval)
    print('求解时间：',time1+time2+tmp_time+time3+time.time()-start)
    df = pd.DataFrame({'varnames': varnames, 'solotion': sol})
    # writer = pd.ExcelWriter('computational results[{}].xlsx'.format(num))
    # df.to_excel(writer, index=False)
    # writer._save()
    df.to_csv('computational results[{}].csv'.format(num))



def algorithm_starts1(points_x,points_y,M,num,sig,PD):
    from BasicParameter import readBP
    time_interval, T, S, L, bp, distance, time_, battery, OD, varc, normal, charge = readBP(PD)
    # OD = 0.75 * OD
    def MILP_model(pricemin,pricemax,xMa_lb,xMa_ub,FS_min_,FS_max_):
        epsilon = 1.0E-03
        model = gp.Model('IP')
        ####################################################################################################################################
        # 配置部分
        K = {}
        for i in S:
            K[i] = model.addVar(lb=0, ub=np.min(charge[i, :]+normal[i,:]) / bp['rou'], vtype=GRB.CONTINUOUS,
                                       name='K[{}]'.format(i))
        # 下面是车辆部分
        # 定义弧
        x_SC_a = model.addVars(varc[0], lb=0, ub=bp['Kmax'], vtype=GRB.INTEGER, name='x_a_SC')
        x_C_a = model.addVars(varc[1], lb=0, ub=bp['Kmax'], vtype=GRB.INTEGER, name='x_a_C')
        new = []
        for i, t, l, j, t_, l_ in varc[2]:
            new.append(OD[i, j, t])
        if xMa_lb is None:
            if xMa_ub is None:
                x_M_a = model.addVars(varc[2], lb=0, ub=new, vtype=GRB.INTEGER, name='x_a_M')
        else:
            x_M_a = model.addVars(varc[2], lb=xMa_lb, ub=xMa_ub, vtype=GRB.INTEGER, name='x_a_M')
        x_R_a = model.addVars(varc[3], lb=0, ub=bp['Fmax'], vtype=GRB.INTEGER, name='x_a_R')
        x_SK_a = model.addVars(varc[4], lb=0, ub=bp['Kmax'], vtype=GRB.INTEGER, name='x_a_SK')
        x_D_a = model.addVars(varc[6], lb=0, ub=bp['Kmax'], vtype=GRB.INTEGER, name='x_a_D')
        for i, t, l, j, t_, l_ in varc[6]:
            if t not in T[4 * 2:4 * 2 + 4 * 3]:
                if t not in T[4*10:4*10+4*5]:
                        x_D_a[i, t, l, j, t_, l_].ub = 0
        x_ARC_a = [x_SC_a, x_M_a, x_C_a, x_R_a, x_SK_a, x_D_a]
        n = np.zeros((len(S), len(S), len(T)), dtype=int)
        for i in S:
            for j in S:
                for t in T:
                    n[i, j, t] = int(np.floor(np.log2(OD[i, j, t] + 1)))
        y = {(k, i, t, l, j, t_, l_): 0 for i, t, l, j, t_, l_ in varc[2] for k in range(n[i, j, t] + 1)}
        # ##############################
        pr = {(i, j, t): 0 for i, t, l, j, t_, l_ in varc[2]}
        sigma = -sig
        prmin = pricemin
        prmax = pricemax
        od={}
        for i, j, t in pr:
            od[i, j, t] = model.addVar(ub=OD[i, j, t], vtype=GRB.CONTINUOUS)
        od_floor = model.addVars(pr, vtype=GRB.INTEGER, name='od_floor')
        pr = model.addVars(pr, lb=prmin, ub=prmax, vtype=GRB.CONTINUOUS, name='pr')
        theta = {(i, j, t, m): (i, j, t) for i, t, l, j, t_, l_ in varc[2] for m in range(M)}
        lamda = {(i, j, t, m): (i, j, t) for i, t, l, j, t_, l_ in varc[2] for m in range(M)}
        theta = model.addVars(theta, vtype=GRB.CONTINUOUS, name='theta')
        lamda = model.addVars(lamda, vtype=GRB.BINARY, name='lamda')
        ####################################################################################################################################
        # 引入效用函数
        TC = {}
        MT = {}
        V = {}
        TC['a'] = {(i, j, t): pr[i, j, t] * time_[i, j]*time_interval for i, t, l, j, t_, l_ in varc[2]}
        MT['a'] = {(i, j, t): time_[i, j]*time_interval for i, t, l, j, t_, l_ in varc[2]}
        V['a'] = {(i, j, t): 0.4 * TC['a'][i, j, t] + 0.6 * MT['a'][i, j, t] for i, t, l, j, t_, l_ in varc[2]}
        model.addConstrs(V['a'][i, j, t] * sigma <= (od[i, j, t] / OD[i, j, t]) * 1 / points_x[m] + points_y[m] - 1 for
                         i, t, l, j, t_, l_ in varc[2] for m in range(M))
        model.addConstrs(
            gp.quicksum(theta[i, j, t, m] * points_y[m] for m in range(M)) <= V['a'][i, j, t] * sigma for i, t, l, j, t_, l_
            in varc[2])
        model.addConstrs(gp.quicksum(theta[i, j, t, m] * points_x[m] for m in range(M)) == (od[i, j, t] / OD[i, j, t]) for
                         i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(gp.quicksum(theta[i, j, t, m] for m in range(M)) == 1 for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs((gp.quicksum(lamda[i, j, t, m] for m in range(M - 1)) == 1 for i, t, l, j, t_, l_ in varc[2]),
                         name='lamdasum')
        model.addConstrs(theta[i, j, t, 0] <= lamda[i, j, t, 0] for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(
            theta[i, j, t, m] <= lamda[i, j, t, m - 1] + lamda[i, j, t, m] for i, t, l, j, t_, l_ in varc[2] for m in
            range(1, M - 1))
        model.addConstrs(theta[i, j, t, M - 1] <= lamda[i, j, t, M - 2] for i, t, l, j, t_, l_ in varc[2])
        z = model.addVars(y, vtype=GRB.CONTINUOUS, name='z')
        y = model.addVars(y, vtype=GRB.BINARY, name='y')
        model.addConstrs(
            (x_M_a[i, t, l, j, t_, l_] == gp.quicksum((2 ** k) * y[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                        OD[i, j, t] - 2 ** n[i, j, t] + 1) * y[n[i, j, t], i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in
            varc[2]),name='ArcDecomposition')
        model.addConstrs(
            (z[k, i, t, l, j, t_, l_] <= pr[i, j, t] for i, t, l, j, t_, l_ in varc[2] for k in range(n[i, j, t] + 1)),name='price1')
        model.addConstrs(
            (z[k, i, t, l, j, t_, l_] <= bp['prmax'] * y[k, i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in varc[2] for k in
            range(n[i, j, t] + 1)),name='price2')
        model.addConstrs(
            (pr[i, j, t] + bp['prmax'] * (y[k, i, t, l, j, t_, l_] - 1) <= z[k, i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in
            varc[2] for k in range(n[i, j, t] + 1)),name='price3')
        ####################################################################################################################################
        # 车辆相关约束条件
        model.addConstrs(
            gp.quicksum(x_D_a[i, t, l, i, t + 1, max(L[[abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L].index(min([abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L]))], bp['safe'])] for l in L[1:])+
             gp.quicksum(x_C_a[i, t, l, i, t + 1, min(L[[abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L].index(min([abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L]))], 1)] for l in L[:-1])
                         <=bp['Klimit']-(bp['Kmax']-charge[i,t]) for i in S for t in T[1:-1])
        model.addConstrs((x_SC_a[len(S), 0, 1, i, 1, 1] <= K[i] * bp['rou'] for i in S),
                         name='station_capacity')
        model.addConstrs(
            (gp.quicksum(x_D_a[i, t, l, i, t + 1, max(L[[abs(l - time_interval * bp['normal_charging_rate'] - s) for s in
                                                         L].index(
                min([abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L]))], bp['safe'])] for l in L[1:]) +
             gp.quicksum(x_C_a[i, t, l, i, t + 1, min(L[[abs(l + time_interval * bp['normal_charging_rate'] - s) for s in
                                                         L].index(
                 min([abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L]))], 1)] for l in L[:-1]) <= K[
                 i] * bp['rou']
             for i in S for t in T[1:-1]), name='charging')
        model.addConstrs(od_floor[i, j, t] <= od[i, j, t] for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(od[i, j, t] <= od_floor[i, j, t] + 1 - epsilon for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs((x_M_a.sum(i, t, '*', j, t_, '*') - od_floor[i, j, t] <= 0 for i, t, l, j, t_, l_ in varc[2]),
                         name='OD_a')
        model.addConstr(gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= bp['Fmax'],
                        name='source_a')
        model.addConstrs((gp.quicksum(x_arc.sum(i, t, l, '*', '*', '*') for x_arc in x_ARC_a) - gp.quicksum(
            x_arc.sum('*', '*', '*', i, t, l) for x_arc in x_ARC_a) == 0 for i in S for t in T for l in L),
                         name='autonomous_flow')
        # model.setParam('OutputFlag', False)
        model.Params.MIPGAP=5.0E-04
        # model.Params.TimeLimit = 2400
        if FS_max_ is not None:
            if FS_min_ is not None:
                model.addConstr(gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= FS_min_,
                                name='source_min')
                model.addConstr(FS_max_-gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= 0,
                                name='source_max')
                model.Params.MIPGap = 1.0E-02
                model.Params.TimeLimit = 7200
        error=0.0089
        gamma=error/np.sum(charge)/2
        ####################################################################################################################################
        # 定义目标函数
        if FS_max_ is not None:
            if FS_min_ is not None:
                obj = gp.quicksum(
                    (gp.quicksum((2 ** k) * z[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                            OD[i, j, t] - 2 ** n[i, j, t] + 1) * z[n[i, j, t], i, t, l, j, t_, l_]) * time_[
                        i, j] * time_interval for i, t, l, j, t_, l_ in
                    varc[2]) + gp.quicksum(
                    x_D_a[i, t, l, j, t_, l_] * time_interval * (bp['re']+l*gamma) for i, t, l, j, t_, l_ in varc[6]) - gp.quicksum(
                    x_R_a[i, t, l, j, t_, l_] * time_[i, j] * time_interval * (bp['ce']) for i, t, l, j, t_, l_ in
                    varc[3]) - gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] * bp['ca'] for i in S) - gp.quicksum(
                    K[i] * bp['rou'] for i in S) * bp['cs'] * time_interval
        else:
            obj = gp.quicksum(
                (gp.quicksum((2 ** k) * z[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                            OD[i, j, t] - 2 ** n[i, j, t] + 1) * z[n[i, j, t], i, t, l, j, t_, l_]) * time_[
                    i, j] * time_interval for i, t, l, j, t_, l_ in
                varc[2]) + gp.quicksum(
                x_D_a[i, t, l, j, t_, l_] * time_interval * (bp['re']) for i, t, l, j, t_, l_ in varc[6]) - gp.quicksum(
                x_R_a[i, t, l, j, t_, l_] * time_[i, j] * time_interval * (bp['ce']) for i, t, l, j, t_, l_ in
                varc[3]) - gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] * bp['ca'] for i in S) -gp.quicksum(
                K[i] * bp['rou'] for i in S) * bp['cs'] * time_interval
        model.setObjective(obj, GRB.MAXIMIZE)
        model.update()


        # model.Params.MIPGap = 1.0E-03
        # model.Params.TimeLimit = 2400
        # model.Params.TimeLimit = 3600 * 2
        # model.Params.Outputflag = 0

        model.optimize()
        _time_=model.runtime
        FS=0
        x_M_a_ = []
        # Arc_indices=[]
        od_floor_={}
        # price123=[[],[],[]]
        for i,t,l,j,t_,l_ in varc[2]:
            od_floor_[i,j,t]=od_floor[i,j,t].X
            # for k in range(n[i, j, t] + 1):
            #     price123[0].append(model.getConstrByName('price1[{},{},{},{},{},{},{}]'.format(i,t,l,j,t_,l_,k)).index)
            #     price123[1].append(model.getConstrByName('price2[{},{},{},{},{},{},{}]'.format(i, t, l, j, t_, l_,k)).index)
            #     price123[2].append(model.getConstrByName('price3[{},{},{},{},{},{},{}]'.format(i, t, l, j, t_, l_,k)).index)
        for i,t,l,j,t_,l_ in varc[2]:
            if od_floor[i,j,t].X>0:
                x_M_a_.append(x_M_a[i,t,l,j,t_,l_].X)
                # Arc_indices.append(model.getConstrByName('ArcDecomposition[{},{},{},{},{},{}]'.format(i,t,l,j,t_,l_)).index)
            else:
                x_M_a_.append(-1)
        # for i, t, l, j, t_, l_ in varc[2]:
        #     x_M_a_.append(x_M_a[i, t, l, j, t_, l_].X)
        for i, t, l, j, t_, l_ in varc[0]:
            FS+=x_SC_a[i, t, l, j, t_, l_].X
        return np.array(model.X), model.varname, np.array(list(od_floor_.values())), np.array(x_M_a_),new,FS,_time_,model.objval
            # ,price123,Arc_indices
    # print('\nprmin模型\n')
    sol_min,varnames_min,od_floor_min,xMa_min,new,FS_min,time1,_=MILP_model(bp['prmin'],bp['prmin'],None,None,None,None)
    # print('\nprmax模型\n')
    sol_max,varnames_max,od_floor_max,xMa_max,new,FS_max,time2,_=MILP_model(bp['prmax'],bp['prmax'],None,None,None,None)
    start=time.time()
    delta_sigma=100
    eta=0.9
    # 调整价格变量上下界
    lb=np.zeros_like(od_floor_min)
    ub=np.zeros_like(od_floor_max)
    condition1= od_floor_min>od_floor_max
    condition2= od_floor_min==od_floor_max
    condition3= od_floor_min==0
    condition4= od_floor_min>0
    lb[np.where(condition1)]=bp['prmin']
    ub[np.where(condition1)]=bp['prmax']
    lb[np.where(np.logical_and(condition2,condition3))]=bp['prmin']
    ub[np.where(np.logical_and(condition2,condition3))]=bp['prmin']
    lb[np.where(np.logical_and(condition2,condition4))]=bp['prmax']
    ub[np.where(np.logical_and(condition2,condition4))]=bp['prmax']

    # 调整服务弧上下界
    xMa_lb=np.zeros_like(xMa_min)
    xMa_ub=np.array(new)
    condition5= xMa_min==xMa_max
    condition6= xMa_min!=-1
    xMa_lb[np.where(np.logical_and(condition5,condition6))]=xMa_min[np.where(np.logical_and(condition5,condition6))]
    xMa_ub[np.where(np.logical_and(condition5,condition6))]=xMa_max[np.where(np.logical_and(condition5,condition6))]
    time3=0
    tmp_time=0
    while True:
        FS_min_=FS_min+delta_sigma
        FS_max_=FS_max-delta_sigma
        tmp_time+=time3+time.time()-start
        sol,varnames,_,_,_,FS,time3,objval=MILP_model(lb,ub,xMa_lb,xMa_ub,FS_min_,FS_max_)
        start=time.time()
        condition7= FS==FS_min_
        condition8= FS==FS_max_
        if np.logical_or(condition7,condition8):
            FS_min=FS
            FS_max=FS
            delta_sigma=int(max(1,eta*delta_sigma))
        else:
            break
    print('目标函数值：',objval)
    print('求解时间：',time1+time2+tmp_time+time3+time.time()-start)
    df = pd.DataFrame({'varnames': varnames, 'solotion': sol})
    writer = pd.ExcelWriter('computational results[{}].xlsx'.format(num))
    df.to_excel(writer, index=False)
    writer.save()

def algorithm_starts2(points_x,points_y,M,num,sig,PD):
    from BasicParameter import readBP
    time_interval, T, S, L, bp, distance, time_, battery, OD, varc, normal, charge = readBP(PD)
    # OD = 0.75 * OD
    def MILP_model(pricemin,pricemax,xMa_lb,xMa_ub,FS_min_,FS_max_):
        epsilon = 1.0E-03
        model = gp.Model('IP')
        ####################################################################################################################################
        # 配置部分
        K = {}
        for i in S:
            for t in T:
                K[i, t] = model.addVar(lb=0, ub=(charge[i, t]+normal[i,t]) / bp['rou'], vtype=GRB.CONTINUOUS,
                                       name='K[{},{}]'.format(i, t))
        # 下面是车辆部分
        # 定义弧
        x_SC_a = model.addVars(varc[0], lb=0, ub=bp['Kmax'] + bp['Qmax'], vtype=GRB.INTEGER, name='x_a_SC')
        x_C_a = model.addVars(varc[1], lb=0, ub=bp['Kmax'], vtype=GRB.INTEGER, name='x_a_C')
        new = []
        for i, t, l, j, t_, l_ in varc[2]:
            new.append(OD[i, j, t])
        if xMa_lb is None:
            if xMa_ub is None:
                x_M_a = model.addVars(varc[2], lb=0, ub=new, vtype=GRB.INTEGER, name='x_a_M')
        else:
            x_M_a = model.addVars(varc[2], lb=xMa_lb, ub=xMa_ub, vtype=GRB.INTEGER, name='x_a_M')
        x_R_a = model.addVars(varc[3], lb=0, ub=bp['Fmax'], vtype=GRB.INTEGER, name='x_a_R')
        x_SK_a = model.addVars(varc[4], lb=0, ub=bp['Kmax'], vtype=GRB.INTEGER, name='x_a_SK')
        x_D_a = model.addVars(varc[6], lb=0, ub=bp['Kmax'], vtype=GRB.INTEGER, name='x_a_D')
        for i, t, l, j, t_, l_ in varc[6]:
            if t not in T[4 * 2:4 * 2 + 4 * 3]:
                if t not in T[4*10:4*10+4*5]:
                        x_D_a[i, t, l, j, t_, l_].ub = 0
        x_ARC_a = [x_SC_a, x_M_a, x_C_a, x_R_a, x_SK_a, x_D_a]
        n = np.zeros((len(S), len(S), len(T)), dtype=int)
        for i in S:
            for j in S:
                for t in T:
                    n[i, j, t] = int(np.floor(np.log2(OD[i, j, t] + 1)))
        y = {(k, i, t, l, j, t_, l_): 0 for i, t, l, j, t_, l_ in varc[2] for k in range(n[i, j, t] + 1)}
        # ##############################
        pr = {(i, j, t): 0 for i, t, l, j, t_, l_ in varc[2]}
        sigma = -sig
        prmin = pricemin
        prmax = pricemax
        od={}
        for i, j, t in pr:
            od[i, j, t] = model.addVar(ub=OD[i, j, t], vtype=GRB.CONTINUOUS)
        od_floor = model.addVars(pr, vtype=GRB.INTEGER, name='od_floor')
        pr = model.addVars(pr, lb=prmin, ub=prmax, vtype=GRB.CONTINUOUS, name='pr')
        theta = {(i, j, t, m): (i, j, t) for i, t, l, j, t_, l_ in varc[2] for m in range(M)}
        lamda = {(i, j, t, m): (i, j, t) for i, t, l, j, t_, l_ in varc[2] for m in range(M)}
        theta = model.addVars(theta, vtype=GRB.CONTINUOUS, name='theta')
        lamda = model.addVars(lamda, vtype=GRB.BINARY, name='lamda')
        ####################################################################################################################################
        # 引入效用函数
        TC = {}
        MT = {}
        V = {}
        TC['a'] = {(i, j, t): pr[i, j, t] * time_[i, j]*time_interval for i, t, l, j, t_, l_ in varc[2]}
        MT['a'] = {(i, j, t): time_[i, j]*time_interval for i, t, l, j, t_, l_ in varc[2]}
        V['a'] = {(i, j, t): 0.4 * TC['a'][i, j, t] + 0.6 * MT['a'][i, j, t] for i, t, l, j, t_, l_ in varc[2]}
        model.addConstrs(V['a'][i, j, t] * sigma <= (od[i, j, t] / OD[i, j, t]) * 1 / points_x[m] + points_y[m] - 1 for
                         i, t, l, j, t_, l_ in varc[2] for m in range(M))
        model.addConstrs(
            gp.quicksum(theta[i, j, t, m] * points_y[m] for m in range(M)) <= V['a'][i, j, t] * sigma for i, t, l, j, t_, l_
            in varc[2])
        model.addConstrs(gp.quicksum(theta[i, j, t, m] * points_x[m] for m in range(M)) == (od[i, j, t] / OD[i, j, t]) for
                         i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(gp.quicksum(theta[i, j, t, m] for m in range(M)) == 1 for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs((gp.quicksum(lamda[i, j, t, m] for m in range(M - 1)) == 1 for i, t, l, j, t_, l_ in varc[2]),
                         name='lamdasum')
        model.addConstrs(theta[i, j, t, 0] <= lamda[i, j, t, 0] for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(
            theta[i, j, t, m] <= lamda[i, j, t, m - 1] + lamda[i, j, t, m] for i, t, l, j, t_, l_ in varc[2] for m in
            range(1, M - 1))
        model.addConstrs(theta[i, j, t, M - 1] <= lamda[i, j, t, M - 2] for i, t, l, j, t_, l_ in varc[2])
        z = model.addVars(y, vtype=GRB.CONTINUOUS, name='z')
        y = model.addVars(y, vtype=GRB.BINARY, name='y')
        model.addConstrs(
            (x_M_a[i, t, l, j, t_, l_] == gp.quicksum((2 ** k) * y[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                        OD[i, j, t] - 2 ** n[i, j, t] + 1) * y[n[i, j, t], i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in
            varc[2]),name='ArcDecomposition')
        model.addConstrs(
            (z[k, i, t, l, j, t_, l_] <= pr[i, j, t] for i, t, l, j, t_, l_ in varc[2] for k in range(n[i, j, t] + 1)),name='price1')
        model.addConstrs(
            (z[k, i, t, l, j, t_, l_] <= bp['prmax'] * y[k, i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in varc[2] for k in
            range(n[i, j, t] + 1)),name='price2')
        model.addConstrs(
            (pr[i, j, t] + bp['prmax'] * (y[k, i, t, l, j, t_, l_] - 1) <= z[k, i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in
            varc[2] for k in range(n[i, j, t] + 1)),name='price3')
        ####################################################################################################################################
        # 车辆相关约束条件
        model.addConstrs(
            gp.quicksum(x_D_a[i, t, l, i, t + 1, max(L[[abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L].index(min([abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L]))], bp['safe'])] for l in L[1:])+
             gp.quicksum(x_C_a[i, t, l, i, t + 1, min(L[[abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L].index(min([abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L]))], 1)] for l in L[:-1])
                         <=bp['Klimit']-(bp['Kmax']-charge[i,t]) for i in S for t in T[1:-1])
        model.addConstrs((x_SC_a[len(S), 0, 1, i, 1, 1] <= (K[i, 0]) * bp['rou'] for i in S),
                         name='station_capacity')
        model.addConstrs(
            (gp.quicksum(x_D_a[i, t, l, i, t + 1, max(L[[abs(l - time_interval * bp['normal_charging_rate'] - s) for s in
                                                         L].index(
                min([abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L]))], bp['safe'])] for l in L[1:]) +
             gp.quicksum(x_C_a[i, t, l, i, t + 1, min(L[[abs(l + time_interval * bp['normal_charging_rate'] - s) for s in
                                                         L].index(
                 min([abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L]))], 1)] for l in L[:-1]) <= K[
                 i, t] * bp['rou']
             for i in S for t in T[1:-1]), name='charging')
        model.addConstrs(od_floor[i, j, t] <= od[i, j, t] for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(od[i, j, t] <= od_floor[i, j, t] + 1 - epsilon for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs((x_M_a.sum(i, t, '*', j, t_, '*') - od_floor[i, j, t] <= 0 for i, t, l, j, t_, l_ in varc[2]),
                         name='OD_a')
        model.addConstr(gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= bp['Fmax'],
                        name='source_a')
        model.addConstrs((gp.quicksum(x_arc.sum(i, t, l, '*', '*', '*') for x_arc in x_ARC_a) - gp.quicksum(
            x_arc.sum('*', '*', '*', i, t, l) for x_arc in x_ARC_a) == 0 for i in S for t in T for l in L),
                         name='autonomous_flow')
        model.setParam('OutputFlag', False)
        model.Params.MIPGAP=1.0E-04
        # model.Params.TimeLimit = 2400
        if FS_max_ is not None:
            if FS_min_ is not None:
                model.addConstr(gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= FS_min_,
                                name='source_min')
                model.addConstr(FS_max_-gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= 0,
                                name='source_max')
                model.Params.MIPGap = 1.0E-03
                model.Params.TimeLimit = 7200
        error=0.0089
        gamma=error/np.sum(charge)/2
        ####################################################################################################################################
        # 定义目标函数
        if FS_max_ is not None:
            if FS_min_ is not None:
                obj = gp.quicksum(
                    (gp.quicksum((2 ** k) * z[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                            OD[i, j, t] - 2 ** n[i, j, t] + 1) * z[n[i, j, t], i, t, l, j, t_, l_]) * time_[
                        i, j] * time_interval for i, t, l, j, t_, l_ in
                    varc[2]) + gp.quicksum(
                    x_D_a[i, t, l, j, t_, l_] * time_interval * (bp['re']+l*gamma) for i, t, l, j, t_, l_ in varc[6]) - gp.quicksum(
                    x_R_a[i, t, l, j, t_, l_] * time_[i, j] * time_interval * (bp['ce']) for i, t, l, j, t_, l_ in
                    varc[3]) - gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] * bp['ca'] for i in S) - gp.quicksum(
                    K[i, t] * bp['rou'] for i in S for t in T) * bp['cs'] * time_interval
        else:
            obj = gp.quicksum(
                (gp.quicksum((2 ** k) * z[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                            OD[i, j, t] - 2 ** n[i, j, t] + 1) * z[n[i, j, t], i, t, l, j, t_, l_]) * time_[
                    i, j] * time_interval for i, t, l, j, t_, l_ in
                varc[2]) + gp.quicksum(
                x_D_a[i, t, l, j, t_, l_] * time_interval * (bp['re']) for i, t, l, j, t_, l_ in varc[6]) - gp.quicksum(
                x_R_a[i, t, l, j, t_, l_] * time_[i, j] * time_interval * (bp['ce']) for i, t, l, j, t_, l_ in
                varc[3]) - gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] * bp['ca'] for i in S) - gp.quicksum(
                K[i, t] * bp['rou'] for i in S for t in T) * bp['cs'] * time_interval
        model.setObjective(obj, GRB.MAXIMIZE)
        model.update()


        # model.Params.MIPGap = 1.0E-03
        # model.Params.TimeLimit = 2400
        # model.Params.TimeLimit = 3600 * 2
        # model.Params.Outputflag = 0

        model.optimize()
        _time_=model.runtime
        FS=0
        x_M_a_ = []
        # Arc_indices=[]
        od_floor_={}
        # price123=[[],[],[]]
        for i,t,l,j,t_,l_ in varc[2]:
            od_floor_[i,j,t]=od_floor[i,j,t].X
            # for k in range(n[i, j, t] + 1):
            #     price123[0].append(model.getConstrByName('price1[{},{},{},{},{},{},{}]'.format(i,t,l,j,t_,l_,k)).index)
            #     price123[1].append(model.getConstrByName('price2[{},{},{},{},{},{},{}]'.format(i, t, l, j, t_, l_,k)).index)
            #     price123[2].append(model.getConstrByName('price3[{},{},{},{},{},{},{}]'.format(i, t, l, j, t_, l_,k)).index)
        for i,t,l,j,t_,l_ in varc[2]:
            if od_floor[i,j,t].X>0:
                x_M_a_.append(x_M_a[i,t,l,j,t_,l_].X)
                # Arc_indices.append(model.getConstrByName('ArcDecomposition[{},{},{},{},{},{}]'.format(i,t,l,j,t_,l_)).index)
            else:
                x_M_a_.append(-1)
        # for i, t, l, j, t_, l_ in varc[2]:
        #     x_M_a_.append(x_M_a[i, t, l, j, t_, l_].X)
        for i, t, l, j, t_, l_ in varc[0]:
            FS+=x_SC_a[i, t, l, j, t_, l_].X
        return np.array(model.X), model.varname, np.array(list(od_floor_.values())), np.array(x_M_a_),new,FS,_time_,model.objval
            # ,price123,Arc_indices
    # print('\nprmin模型\n')
    sol_min,varnames_min,od_floor_min,xMa_min,new,FS_min,time1,_=MILP_model(bp['prmin'],bp['prmin'],None,None,None,None)
    # print('\nprmax模型\n')
    sol_max,varnames_max,od_floor_max,xMa_max,new,FS_max,time2,_=MILP_model(bp['prmax'],bp['prmax'],None,None,None,None)
    start=time.time()
    delta_sigma=100
    eta=0.9
    # 调整价格变量上下界
    lb=np.zeros_like(od_floor_min)
    ub=np.zeros_like(od_floor_max)
    condition1= od_floor_min>od_floor_max
    condition2= od_floor_min==od_floor_max
    condition3= od_floor_min==0
    condition4= od_floor_min>0
    lb[np.where(condition1)]=bp['prmin']
    ub[np.where(condition1)]=bp['prmax']
    lb[np.where(np.logical_and(condition2,condition3))]=bp['prmin']
    ub[np.where(np.logical_and(condition2,condition3))]=bp['prmin']
    lb[np.where(np.logical_and(condition2,condition4))]=bp['prmax']
    ub[np.where(np.logical_and(condition2,condition4))]=bp['prmax']

    # 调整服务弧上下界
    xMa_lb=np.zeros_like(xMa_min)
    xMa_ub=np.array(new)
    condition5= xMa_min==xMa_max
    condition6= xMa_min!=-1
    xMa_lb[np.where(np.logical_and(condition5,condition6))]=xMa_min[np.where(np.logical_and(condition5,condition6))]
    xMa_ub[np.where(np.logical_and(condition5,condition6))]=xMa_max[np.where(np.logical_and(condition5,condition6))]
    time3=0
    tmp_time=0
    while True:
        FS_min_=FS_min+delta_sigma
        FS_max_=FS_max-delta_sigma
        tmp_time+=time3+time.time()-start
        sol,varnames,_,_,_,FS,time3,objval=MILP_model(lb,ub,xMa_lb,xMa_ub,FS_min_,FS_max_)
        start=time.time()
        condition7= FS==FS_min_
        condition8= FS==FS_max_
        if np.logical_or(condition7,condition8):
            FS_min=FS
            FS_max=FS
            delta_sigma=int(max(1,eta*delta_sigma))
        else:
            break
    print('目标函数值：',objval)
    print('求解时间：',time1+time2+tmp_time+time3+time.time()-start)
    df = pd.DataFrame({'varnames': varnames, 'solotion': sol})
    writer = pd.ExcelWriter('computational results[{}].xlsx'.format(num))
    df.to_excel(writer, index=False)
    writer.save()

def algorithm_starts3(points_x,points_y,M,num,sig,PD):
    from BasicParameter import readBP
    time_interval, T, S, L, bp, distance, time_, battery, OD, varc, normal, charge = readBP(PD)
    # OD = 0.75 * OD
    def MILP_model(pricemin,pricemax,xMa_lb,xMa_ub,FS_min_,FS_max_):
        epsilon = 1.0E-03
        model = gp.Model('IP')
        ####################################################################################################################################
        # 配置部分
        K = {}
        Q = {}
        for i in S:
            K[i] = model.addVar(lb=0, ub=np.min(charge[i,:]) / bp['rou'], vtype=GRB.CONTINUOUS,
                                       name='K[{}]'.format(i))
            Q[i] = model.addVar(lb=0, ub=np.min(normal[i,:]) / bp['rou'], vtype=GRB.CONTINUOUS,
                                       name='Q[{}]'.format(i))
        # 下面是车辆部分
        # 定义弧
        x_SC_a = model.addVars(varc[0], lb=0, ub=bp['Kmax'] + bp['Qmax'], vtype=GRB.INTEGER, name='x_a_SC')
        x_C_a = model.addVars(varc[1], lb=0, ub=bp['Kmax'], vtype=GRB.INTEGER, name='x_a_C')
        new = []
        for i, t, l, j, t_, l_ in varc[2]:
            new.append(OD[i, j, t])
        if xMa_lb is None:
            if xMa_ub is None:
                x_M_a = model.addVars(varc[2], lb=0, ub=new, vtype=GRB.INTEGER, name='x_a_M')
        else:
            x_M_a = model.addVars(varc[2], lb=xMa_lb, ub=xMa_ub, vtype=GRB.INTEGER, name='x_a_M')
        x_R_a = model.addVars(varc[3], lb=0, ub=bp['Fmax'], vtype=GRB.INTEGER, name='x_a_R')
        x_SK_a = model.addVars(varc[4], lb=0, ub=bp['Kmax'] + bp['Qmax'], vtype=GRB.INTEGER, name='x_a_SK')
        x_W_a = model.addVars(varc[5], lb=0, ub=bp['Qmax'], vtype=GRB.INTEGER, name='x_a_W')
        x_D_a = model.addVars(varc[6], lb=0, ub=bp['Kmax'], vtype=GRB.INTEGER, name='x_a_D')
        for i, t, l, j, t_, l_ in varc[6]:
            if t not in T[4 * 2:4 * 2 + 4 * 3]:
                if t not in T[4*10:4*10+4*5]:
                        x_D_a[i, t, l, j, t_, l_].ub = 0
        x_ARC_a = [x_SC_a, x_M_a, x_C_a, x_R_a, x_SK_a, x_W_a, x_D_a]
        n = np.zeros((len(S), len(S), len(T)), dtype=int)
        for i in S:
            for j in S:
                for t in T:
                    n[i, j, t] = int(np.floor(np.log2(OD[i, j, t] + 1)))
        y = {(k, i, t, l, j, t_, l_): 0 for i, t, l, j, t_, l_ in varc[2] for k in range(n[i, j, t] + 1)}
        # ##############################
        pr = {(i, j, t): 0 for i, t, l, j, t_, l_ in varc[2]}
        sigma = -sig
        prmin = pricemin
        prmax = pricemax
        od={}
        for i, j, t in pr:
            od[i, j, t] = model.addVar(ub=OD[i, j, t], vtype=GRB.CONTINUOUS)
        od_floor = model.addVars(pr, vtype=GRB.INTEGER, name='od_floor')
        pr = model.addVars(pr, lb=prmin, ub=prmax, vtype=GRB.CONTINUOUS, name='pr')
        theta = {(i, j, t, m): (i, j, t) for i, t, l, j, t_, l_ in varc[2] for m in range(M)}
        lamda = {(i, j, t, m): (i, j, t) for i, t, l, j, t_, l_ in varc[2] for m in range(M)}
        theta = model.addVars(theta, vtype=GRB.CONTINUOUS, name='theta')
        lamda = model.addVars(lamda, vtype=GRB.BINARY, name='lamda')
        ####################################################################################################################################
        # 引入效用函数
        TC = {}
        MT = {}
        V = {}
        TC['a'] = {(i, j, t): pr[i, j, t] * time_[i, j]*time_interval for i, t, l, j, t_, l_ in varc[2]}
        MT['a'] = {(i, j, t): time_[i, j]*time_interval for i, t, l, j, t_, l_ in varc[2]}
        V['a'] = {(i, j, t): 0.4 * TC['a'][i, j, t] + 0.6 * MT['a'][i, j, t] for i, t, l, j, t_, l_ in varc[2]}
        model.addConstrs(V['a'][i, j, t] * sigma <= (od[i, j, t] / OD[i, j, t]) * 1 / points_x[m] + points_y[m] - 1 for
                         i, t, l, j, t_, l_ in varc[2] for m in range(M))
        model.addConstrs(
            gp.quicksum(theta[i, j, t, m] * points_y[m] for m in range(M)) <= V['a'][i, j, t] * sigma for i, t, l, j, t_, l_
            in varc[2])
        model.addConstrs(gp.quicksum(theta[i, j, t, m] * points_x[m] for m in range(M)) == (od[i, j, t] / OD[i, j, t]) for
                         i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(gp.quicksum(theta[i, j, t, m] for m in range(M)) == 1 for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs((gp.quicksum(lamda[i, j, t, m] for m in range(M - 1)) == 1 for i, t, l, j, t_, l_ in varc[2]),
                         name='lamdasum')
        model.addConstrs(theta[i, j, t, 0] <= lamda[i, j, t, 0] for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(
            theta[i, j, t, m] <= lamda[i, j, t, m - 1] + lamda[i, j, t, m] for i, t, l, j, t_, l_ in varc[2] for m in
            range(1, M - 1))
        model.addConstrs(theta[i, j, t, M - 1] <= lamda[i, j, t, M - 2] for i, t, l, j, t_, l_ in varc[2])
        z = model.addVars(y, vtype=GRB.CONTINUOUS, name='z')
        y = model.addVars(y, vtype=GRB.BINARY, name='y')
        model.addConstrs(
            (x_M_a[i, t, l, j, t_, l_] == gp.quicksum((2 ** k) * y[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                        OD[i, j, t] - 2 ** n[i, j, t] + 1) * y[n[i, j, t], i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in
            varc[2]),name='ArcDecomposition')
        model.addConstrs(
            (z[k, i, t, l, j, t_, l_] <= pr[i, j, t] for i, t, l, j, t_, l_ in varc[2] for k in range(n[i, j, t] + 1)),name='price1')
        model.addConstrs(
            (z[k, i, t, l, j, t_, l_] <= bp['prmax'] * y[k, i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in varc[2] for k in
            range(n[i, j, t] + 1)),name='price2')
        model.addConstrs(
            (pr[i, j, t] + bp['prmax'] * (y[k, i, t, l, j, t_, l_] - 1) <= z[k, i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in
            varc[2] for k in range(n[i, j, t] + 1)),name='price3')
        ####################################################################################################################################
        # 车辆相关约束条件
        model.addConstrs(
            gp.quicksum(x_D_a[i, t, l, i, t + 1, max(L[[abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L].index(min([abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L]))], bp['safe'])] for l in L[1:])+
             gp.quicksum(x_C_a[i, t, l, i, t + 1, min(L[[abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L].index(min([abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L]))], 1)] for l in L[:-1])
                         <=bp['Klimit']-(bp['Kmax']-charge[i,t]) for i in S for t in T[1:-1])
        model.addConstrs((x_SC_a[len(S), 0, 1, i, 1, 1] <= (K[i] + Q[i]) * bp['rou'] for i in S),
                         name='station_capacity')
        model.addConstrs(
            (gp.quicksum(x_D_a[i, t, l, i, t + 1, max(L[[abs(l - time_interval * bp['normal_charging_rate'] - s) for s in
                                                         L].index(
                min([abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L]))], bp['safe'])] for l in L[1:]) +
             gp.quicksum(x_C_a[i, t, l, i, t + 1, min(L[[abs(l + time_interval * bp['normal_charging_rate'] - s) for s in
                                                         L].index(
                 min([abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L]))], 1)] for l in L[:-1]) <= K[
                 i] * bp['rou']
             for i in S for t in T[1:-1]), name='charging')
        model.addConstrs(x_W_a.sum(i, t, '*', i, t + 1, '*') - Q[i] * bp['rou'] <= 0 for i in S for t in T[1:-1])
        model.addConstrs(od_floor[i, j, t] <= od[i, j, t] for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(od[i, j, t] <= od_floor[i, j, t] + 1 - epsilon for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs((x_M_a.sum(i, t, '*', j, t_, '*') - od_floor[i, j, t] <= 0 for i, t, l, j, t_, l_ in varc[2]),
                         name='OD_a')
        model.addConstr(gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= bp['Fmax'],
                        name='source_a')
        model.addConstrs((gp.quicksum(x_arc.sum(i, t, l, '*', '*', '*') for x_arc in x_ARC_a) - gp.quicksum(
            x_arc.sum('*', '*', '*', i, t, l) for x_arc in x_ARC_a) == 0 for i in S for t in T for l in L),
                         name='autonomous_flow')
        model.setParam('OutputFlag', False)
        model.Params.MIPGAP=1.0E-04
        # model.Params.TimeLimit = 2400
        if FS_max_ is not None:
            if FS_min_ is not None:
                model.addConstr(gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= FS_min_,
                                name='source_min')
                model.addConstr(FS_max_-gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= 0,
                                name='source_max')
                model.Params.MIPGap = 1.0E-03
                model.Params.TimeLimit = 7200
        error=0.0089
        gamma=error/np.sum(charge)/2
        ####################################################################################################################################
        # 定义目标函数
        if FS_max_ is not None:
            if FS_min_ is not None:
                obj = gp.quicksum(
                    (gp.quicksum((2 ** k) * z[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                            OD[i, j, t] - 2 ** n[i, j, t] + 1) * z[n[i, j, t], i, t, l, j, t_, l_]) * time_[
                        i, j] * time_interval for i, t, l, j, t_, l_ in
                    varc[2]) + gp.quicksum(
                    x_D_a[i, t, l, j, t_, l_] * time_interval * (bp['re']+l*gamma) for i, t, l, j, t_, l_ in varc[6]) - gp.quicksum(
                    x_R_a[i, t, l, j, t_, l_] * time_[i, j] * time_interval * (bp['ce']) for i, t, l, j, t_, l_ in
                    varc[3]) - gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] * bp['ca'] for i in S) - gp.quicksum(
                    Q[i] * bp['rou'] for i in S) * bp['cp'] * time_interval - gp.quicksum(
                    K[i] * bp['rou'] for i in S) * bp['cs'] * time_interval
        else:
            obj = gp.quicksum(
                (gp.quicksum((2 ** k) * z[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                            OD[i, j, t] - 2 ** n[i, j, t] + 1) * z[n[i, j, t], i, t, l, j, t_, l_]) * time_[
                    i, j] * time_interval for i, t, l, j, t_, l_ in
                varc[2]) + gp.quicksum(
                x_D_a[i, t, l, j, t_, l_] * time_interval * (bp['re']) for i, t, l, j, t_, l_ in varc[6]) - gp.quicksum(
                x_R_a[i, t, l, j, t_, l_] * time_[i, j] * time_interval * (bp['ce']) for i, t, l, j, t_, l_ in
                varc[3]) - gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] * bp['ca'] for i in S) - gp.quicksum(
                Q[i] * bp['rou'] for i in S) * bp['cp'] * time_interval - gp.quicksum(
                K[i] * bp['rou'] for i in S) * bp['cs'] * time_interval
        model.setObjective(obj, GRB.MAXIMIZE)
        model.update()


        # model.Params.MIPGap = 1.0E-03
        # model.Params.TimeLimit = 2400
        # model.Params.TimeLimit = 3600 * 2
        # model.Params.Outputflag = 0

        model.optimize()
        _time_=model.runtime
        FS=0
        x_M_a_ = []
        # Arc_indices=[]
        od_floor_={}
        # price123=[[],[],[]]
        for i,t,l,j,t_,l_ in varc[2]:
            od_floor_[i,j,t]=od_floor[i,j,t].X
            # for k in range(n[i, j, t] + 1):
            #     price123[0].append(model.getConstrByName('price1[{},{},{},{},{},{},{}]'.format(i,t,l,j,t_,l_,k)).index)
            #     price123[1].append(model.getConstrByName('price2[{},{},{},{},{},{},{}]'.format(i, t, l, j, t_, l_,k)).index)
            #     price123[2].append(model.getConstrByName('price3[{},{},{},{},{},{},{}]'.format(i, t, l, j, t_, l_,k)).index)
        for i,t,l,j,t_,l_ in varc[2]:
            if od_floor[i,j,t].X>0:
                x_M_a_.append(x_M_a[i,t,l,j,t_,l_].X)
                # Arc_indices.append(model.getConstrByName('ArcDecomposition[{},{},{},{},{},{}]'.format(i,t,l,j,t_,l_)).index)
            else:
                x_M_a_.append(-1)
        # for i, t, l, j, t_, l_ in varc[2]:
        #     x_M_a_.append(x_M_a[i, t, l, j, t_, l_].X)
        for i, t, l, j, t_, l_ in varc[0]:
            FS+=x_SC_a[i, t, l, j, t_, l_].X
        return np.array(model.X), model.varname, np.array(list(od_floor_.values())), np.array(x_M_a_),new,FS,_time_,model.objval
            # ,price123,Arc_indices
    # print('\nprmin模型\n')
    sol_min,varnames_min,od_floor_min,xMa_min,new,FS_min,time1,_=MILP_model(bp['prmin'],bp['prmin'],None,None,None,None)
    # print('\nprmax模型\n')
    sol_max,varnames_max,od_floor_max,xMa_max,new,FS_max,time2,_=MILP_model(bp['prmax'],bp['prmax'],None,None,None,None)
    start=time.time()
    delta_sigma=100
    eta=0.9
    # 调整价格变量上下界
    lb=np.zeros_like(od_floor_min)
    ub=np.zeros_like(od_floor_max)
    condition1= od_floor_min>od_floor_max
    condition2= od_floor_min==od_floor_max
    condition3= od_floor_min==0
    condition4= od_floor_min>0
    lb[np.where(condition1)]=bp['prmin']
    ub[np.where(condition1)]=bp['prmax']
    lb[np.where(np.logical_and(condition2,condition3))]=bp['prmin']
    ub[np.where(np.logical_and(condition2,condition3))]=bp['prmin']
    lb[np.where(np.logical_and(condition2,condition4))]=bp['prmax']
    ub[np.where(np.logical_and(condition2,condition4))]=bp['prmax']

    # 调整服务弧上下界
    xMa_lb=np.zeros_like(xMa_min)
    xMa_ub=np.array(new)
    condition5= xMa_min==xMa_max
    condition6= xMa_min!=-1
    xMa_lb[np.where(np.logical_and(condition5,condition6))]=xMa_min[np.where(np.logical_and(condition5,condition6))]
    xMa_ub[np.where(np.logical_and(condition5,condition6))]=xMa_max[np.where(np.logical_and(condition5,condition6))]
    time3=0
    tmp_time=0
    while True:
        FS_min_=FS_min+delta_sigma
        FS_max_=FS_max-delta_sigma
        tmp_time+=time3+time.time()-start
        sol,varnames,_,_,_,FS,time3,objval=MILP_model(lb,ub,xMa_lb,xMa_ub,FS_min_,FS_max_)
        start=time.time()
        condition7= FS==FS_min_
        condition8= FS==FS_max_
        if np.logical_or(condition7,condition8):
            FS_min=FS
            FS_max=FS
            delta_sigma=int(max(1,eta*delta_sigma))
        else:
            break
    print('目标函数值：',objval)
    print('求解时间：',time1+time2+tmp_time+time3+time.time()-start)
    df = pd.DataFrame({'varnames': varnames, 'solotion': sol})
    writer = pd.ExcelWriter('computational results[{}].xlsx'.format(num))
    df.to_excel(writer, index=False)
    writer.save()

def algorithm_starts4(points_x,points_y,M,num,sig,PD):
    from BasicParameter import readBP
    time_interval, T, S, L, bp, distance, time_, battery, OD, varc, normal, charge = readBP(PD)
    # OD = 0.75 * OD
    def MILP_model(pricemin,pricemax,xMa_lb,xMa_ub,FS_min_,FS_max_):
        epsilon = 1.0E-03
        model = gp.Model('IP')
        ####################################################################################################################################
        # 配置部分
        K = {}
        Q = {}
        for i in S:
            for t in T:
                K[i, t] = model.addVar(lb=0, ub=charge[i, t] / bp['rou'], vtype=GRB.CONTINUOUS,
                                       name='K[{},{}]'.format(i, t))
                Q[i, t] = model.addVar(lb=0, ub=normal[i, t] / bp['rou'], vtype=GRB.CONTINUOUS,
                                       name='Q[{},{}]'.format(i, t))
        # 下面是车辆部分
        # 定义弧
        x_SC_a = model.addVars(varc[0], lb=0, ub=bp['Kmax'] + bp['Qmax'], vtype=GRB.INTEGER, name='x_a_SC')
        x_C_a = model.addVars(varc[1], lb=0, ub=bp['Kmax'], vtype=GRB.INTEGER, name='x_a_C')
        new = []
        for i, t, l, j, t_, l_ in varc[2]:
            new.append(OD[i, j, t])
        if xMa_lb is None:
            if xMa_ub is None:
                x_M_a = model.addVars(varc[2], lb=0, ub=new, vtype=GRB.INTEGER, name='x_a_M')
        else:
            x_M_a = model.addVars(varc[2], lb=xMa_lb, ub=xMa_ub, vtype=GRB.INTEGER, name='x_a_M')
        x_R_a = model.addVars(varc[3], lb=0, ub=bp['Fmax'], vtype=GRB.INTEGER, name='x_a_R')
        x_SK_a = model.addVars(varc[4], lb=0, ub=bp['Kmax'] + bp['Qmax'], vtype=GRB.INTEGER, name='x_a_SK')
        x_W_a = model.addVars(varc[5], lb=0, ub=bp['Qmax'], vtype=GRB.INTEGER, name='x_a_W')
        x_D_a = model.addVars(varc[6], lb=0, ub=bp['Kmax'], vtype=GRB.INTEGER, name='x_a_D')
        for i, t, l, j, t_, l_ in varc[6]:
            if t not in T[4 * 2:4 * 2 + 4 * 3]:
                    if t not in T[4*10:4*10+4*5]:
                        x_D_a[i, t, l, j, t_, l_].ub = 0
        x_ARC_a = [x_SC_a, x_M_a, x_C_a, x_R_a, x_SK_a, x_W_a, x_D_a]
        n = np.zeros((len(S), len(S), len(T)), dtype=int)
        for i in S:
            for j in S:
                for t in T:
                    n[i, j, t] = int(np.floor(np.log2(OD[i, j, t] + 1)))
        y = {(k, i, t, l, j, t_, l_): 0 for i, t, l, j, t_, l_ in varc[2] for k in range(n[i, j, t] + 1)}
        # ##############################
        pr = {(i, j, t): 0 for i, t, l, j, t_, l_ in varc[2]}
        sigma = -sig
        prmin = pricemin
        prmax = pricemax
        od={}
        for i, j, t in pr:
            od[i, j, t] = model.addVar(ub=OD[i, j, t], vtype=GRB.CONTINUOUS)
        od_floor = model.addVars(pr, vtype=GRB.INTEGER, name='od_floor')
        pr = model.addVars(pr, lb=prmin, ub=prmax, vtype=GRB.CONTINUOUS, name='pr')
        theta = {(i, j, t, m): (i, j, t) for i, t, l, j, t_, l_ in varc[2] for m in range(M)}
        lamda = {(i, j, t, m): (i, j, t) for i, t, l, j, t_, l_ in varc[2] for m in range(M)}
        theta = model.addVars(theta, vtype=GRB.CONTINUOUS, name='theta')
        lamda = model.addVars(lamda, vtype=GRB.BINARY, name='lamda')
        ####################################################################################################################################
        # 引入效用函数
        TC = {}
        MT = {}
        V = {}
        TC['a'] = {(i, j, t): pr[i, j, t] * time_[i, j]*time_interval for i, t, l, j, t_, l_ in varc[2]}
        MT['a'] = {(i, j, t): time_[i, j]*time_interval for i, t, l, j, t_, l_ in varc[2]}
        V['a'] = {(i, j, t): 0.4 * TC['a'][i, j, t] + 0.6 * MT['a'][i, j, t] for i, t, l, j, t_, l_ in varc[2]}
        model.addConstrs(V['a'][i, j, t] * sigma <= (od[i, j, t] / OD[i, j, t]) * 1 / points_x[m] + points_y[m] - 1 for
                         i, t, l, j, t_, l_ in varc[2] for m in range(M))
        model.addConstrs(
            gp.quicksum(theta[i, j, t, m] * points_y[m] for m in range(M)) <= V['a'][i, j, t] * sigma for i, t, l, j, t_, l_
            in varc[2])
        model.addConstrs(gp.quicksum(theta[i, j, t, m] * points_x[m] for m in range(M)) == (od[i, j, t] / OD[i, j, t]) for
                         i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(gp.quicksum(theta[i, j, t, m] for m in range(M)) == 1 for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs((gp.quicksum(lamda[i, j, t, m] for m in range(M - 1)) == 1 for i, t, l, j, t_, l_ in varc[2]),
                         name='lamdasum')
        model.addConstrs(theta[i, j, t, 0] <= lamda[i, j, t, 0] for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(
            theta[i, j, t, m] <= lamda[i, j, t, m - 1] + lamda[i, j, t, m] for i, t, l, j, t_, l_ in varc[2] for m in
            range(1, M - 1))
        model.addConstrs(theta[i, j, t, M - 1] <= lamda[i, j, t, M - 2] for i, t, l, j, t_, l_ in varc[2])
        z = model.addVars(y, vtype=GRB.CONTINUOUS, name='z')
        y = model.addVars(y, vtype=GRB.BINARY, name='y')
        model.addConstrs(
            (x_M_a[i, t, l, j, t_, l_] == gp.quicksum((2 ** k) * y[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                        OD[i, j, t] - 2 ** n[i, j, t] + 1) * y[n[i, j, t], i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in
            varc[2]),name='ArcDecomposition')
        model.addConstrs(
            (z[k, i, t, l, j, t_, l_] <= pr[i, j, t] for i, t, l, j, t_, l_ in varc[2] for k in range(n[i, j, t] + 1)),name='price1')
        model.addConstrs(
            (z[k, i, t, l, j, t_, l_] <= bp['prmax'] * y[k, i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in varc[2] for k in
            range(n[i, j, t] + 1)),name='price2')
        model.addConstrs(
            (pr[i, j, t] + bp['prmax'] * (y[k, i, t, l, j, t_, l_] - 1) <= z[k, i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in
            varc[2] for k in range(n[i, j, t] + 1)),name='price3')
        ####################################################################################################################################
        # 车辆相关约束条件
        model.addConstrs(
            gp.quicksum(x_D_a[i, t, l, i, t + 1, max(L[[abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L].index(min([abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L]))], bp['safe'])] for l in L[1:])+
             gp.quicksum(x_C_a[i, t, l, i, t + 1, min(L[[abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L].index(min([abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L]))], 1)] for l in L[:-1])
                         <=bp['Klimit']-(bp['Kmax']-charge[i,t]) for i in S for t in T[1:-1])
        model.addConstrs((x_SC_a[len(S), 0, 1, i, 1, 1] <= (K[i, 0] + Q[i, 0]) * bp['rou'] for i in S),
                         name='station_capacity')
        model.addConstrs(
            (gp.quicksum(x_D_a[i, t, l, i, t + 1, max(L[[abs(l - time_interval * bp['normal_charging_rate'] - s) for s in
                                                         L].index(
                min([abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L]))], bp['safe'])] for l in L[1:]) +
             gp.quicksum(x_C_a[i, t, l, i, t + 1, min(L[[abs(l + time_interval * bp['normal_charging_rate'] - s) for s in
                                                         L].index(
                 min([abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L]))], 1)] for l in L[:-1]) <= K[
                 i, t] * bp['rou']
             for i in S for t in T[1:-1]), name='charging')
        model.addConstrs(x_W_a.sum(i, t, '*', i, t + 1, '*') - Q[i, t] * bp['rou'] <= 0 for i in S for t in T[1:-1])
        model.addConstrs(od_floor[i, j, t] <= od[i, j, t] for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs(od[i, j, t] <= od_floor[i, j, t] + 1 - epsilon for i, t, l, j, t_, l_ in varc[2])
        model.addConstrs((x_M_a.sum(i, t, '*', j, t_, '*') - od_floor[i, j, t] <= 0 for i, t, l, j, t_, l_ in varc[2]),
                         name='OD_a')
        model.addConstr(gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= bp['Fmax'],
                        name='source_a')
        model.addConstrs((gp.quicksum(x_arc.sum(i, t, l, '*', '*', '*') for x_arc in x_ARC_a) - gp.quicksum(
            x_arc.sum('*', '*', '*', i, t, l) for x_arc in x_ARC_a) == 0 for i in S for t in T for l in L),
                         name='autonomous_flow')
        model.setParam('OutputFlag', False)
        model.Params.MIPGAP=1.0E-04
        # model.Params.TimeLimit = 2400
        if FS_max_ is not None:
            if FS_min_ is not None:
                model.addConstr(gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= FS_min_,
                                name='source_min')
                model.addConstr(FS_max_-gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= 0,
                                name='source_max')
                model.Params.MIPGap = 1.0E-03
                model.Params.TimeLimit = 7200
        error=0.0089
        gamma=error/np.sum(charge)/2
        ####################################################################################################################################
        # 定义目标函数
        if FS_max_ is not None:
            if FS_min_ is not None:
                obj = gp.quicksum(
                    (gp.quicksum((2 ** k) * z[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                            OD[i, j, t] - 2 ** n[i, j, t] + 1) * z[n[i, j, t], i, t, l, j, t_, l_]) * time_[
                        i, j] * time_interval for i, t, l, j, t_, l_ in
                    varc[2]) + gp.quicksum(
                    x_D_a[i, t, l, j, t_, l_] * time_interval * (bp['re']+l*gamma) for i, t, l, j, t_, l_ in varc[6]) - gp.quicksum(
                    x_R_a[i, t, l, j, t_, l_] * time_[i, j] * time_interval * (bp['ce']) for i, t, l, j, t_, l_ in
                    varc[3]) - gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] * bp['ca'] for i in S) - gp.quicksum(
                    Q[i, t] * bp['rou'] for i in S for t in T) * bp['cp'] * time_interval - gp.quicksum(
                    K[i, t] * bp['rou'] for i in S for t in T) * bp['cs'] * time_interval
        else:
            obj = gp.quicksum(
                (gp.quicksum((2 ** k) * z[k, i, t, l, j, t_, l_] for k in range(n[i, j, t])) + (
                            OD[i, j, t] - 2 ** n[i, j, t] + 1) * z[n[i, j, t], i, t, l, j, t_, l_]) * time_[
                    i, j] * time_interval for i, t, l, j, t_, l_ in
                varc[2]) + gp.quicksum(
                x_D_a[i, t, l, j, t_, l_] * time_interval * (bp['re']) for i, t, l, j, t_, l_ in varc[6]) - gp.quicksum(
                x_R_a[i, t, l, j, t_, l_] * time_[i, j] * time_interval * (bp['ce']) for i, t, l, j, t_, l_ in
                varc[3]) - gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] * bp['ca'] for i in S) - gp.quicksum(
                Q[i, t] * bp['rou'] for i in S for t in T) * bp['cp'] * time_interval - gp.quicksum(
                K[i, t] * bp['rou'] for i in S for t in T) * bp['cs'] * time_interval
        model.setObjective(obj, GRB.MAXIMIZE)
        model.update()


        # model.Params.MIPGap = 1.0E-03
        # model.Params.TimeLimit = 2400
        # model.Params.TimeLimit = 3600 * 2
        # model.Params.Outputflag = 0

        model.optimize()
        _time_=model.runtime
        FS=0
        x_M_a_ = []
        # Arc_indices=[]
        od_floor_={}
        # price123=[[],[],[]]
        for i,t,l,j,t_,l_ in varc[2]:
            od_floor_[i,j,t]=od_floor[i,j,t].X
            # for k in range(n[i, j, t] + 1):
            #     price123[0].append(model.getConstrByName('price1[{},{},{},{},{},{},{}]'.format(i,t,l,j,t_,l_,k)).index)
            #     price123[1].append(model.getConstrByName('price2[{},{},{},{},{},{},{}]'.format(i, t, l, j, t_, l_,k)).index)
            #     price123[2].append(model.getConstrByName('price3[{},{},{},{},{},{},{}]'.format(i, t, l, j, t_, l_,k)).index)
        for i,t,l,j,t_,l_ in varc[2]:
            if od_floor[i,j,t].X>0:
                x_M_a_.append(x_M_a[i,t,l,j,t_,l_].X)
                # Arc_indices.append(model.getConstrByName('ArcDecomposition[{},{},{},{},{},{}]'.format(i,t,l,j,t_,l_)).index)
            else:
                x_M_a_.append(-1)
        # for i, t, l, j, t_, l_ in varc[2]:
        #     x_M_a_.append(x_M_a[i, t, l, j, t_, l_].X)
        for i, t, l, j, t_, l_ in varc[0]:
            FS+=x_SC_a[i, t, l, j, t_, l_].X
        return np.array(model.X), model.varname, np.array(list(od_floor_.values())), np.array(x_M_a_),new,FS,_time_,model.objval
            # ,price123,Arc_indices
    # print('\nprmin模型\n')
    sol_min,varnames_min,od_floor_min,xMa_min,new,FS_min,time1,_=MILP_model(bp['prmin'],bp['prmin'],None,None,None,None)
    # print('\nprmax模型\n')
    sol_max,varnames_max,od_floor_max,xMa_max,new,FS_max,time2,_=MILP_model(bp['prmax'],bp['prmax'],None,None,None,None)
    start=time.time()
    delta_sigma=100
    eta=0.9
    # 调整价格变量上下界
    lb=np.zeros_like(od_floor_min)
    ub=np.zeros_like(od_floor_max)
    condition1= od_floor_min>od_floor_max
    condition2= od_floor_min==od_floor_max
    condition3= od_floor_min==0
    condition4= od_floor_min>0
    lb[np.where(condition1)]=bp['prmin']
    ub[np.where(condition1)]=bp['prmax']
    lb[np.where(np.logical_and(condition2,condition3))]=bp['prmin']
    ub[np.where(np.logical_and(condition2,condition3))]=bp['prmin']
    lb[np.where(np.logical_and(condition2,condition4))]=bp['prmax']
    ub[np.where(np.logical_and(condition2,condition4))]=bp['prmax']

    # 调整服务弧上下界
    xMa_lb=np.zeros_like(xMa_min)
    xMa_ub=np.array(new)
    condition5= xMa_min==xMa_max
    condition6= xMa_min!=-1
    xMa_lb[np.where(np.logical_and(condition5,condition6))]=xMa_min[np.where(np.logical_and(condition5,condition6))]
    xMa_ub[np.where(np.logical_and(condition5,condition6))]=xMa_max[np.where(np.logical_and(condition5,condition6))]
    time3=0
    tmp_time=0
    while True:
        FS_min_=FS_min+delta_sigma
        FS_max_=FS_max-delta_sigma
        tmp_time+=time3+time.time()-start
        sol,varnames,_,_,_,FS,time3,objval=MILP_model(lb,ub,xMa_lb,xMa_ub,FS_min_,FS_max_)
        start=time.time()
        condition7= FS==FS_min_
        condition8= FS==FS_max_
        if np.logical_or(condition7,condition8):
            FS_min=FS
            FS_max=FS
            delta_sigma=int(max(1,eta*delta_sigma))
        else:
            break
    print('目标函数值：',objval)
    print('求解时间：',time1+time2+tmp_time+time3+time.time()-start)
    df = pd.DataFrame({'varnames': varnames, 'solotion': sol})
    writer = pd.ExcelWriter('computational results[{}].xlsx'.format(num))
    df.to_excel(writer, index=False)
    writer.save()