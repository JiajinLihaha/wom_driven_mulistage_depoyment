import gurobipy as gp
from gurobipy import GRB
import numpy as np

def construct_model(Sig, prices):
    from BasicParameter import readBP
    time_interval, T, S, L, bp, distance, time_,battery, OD, varc, normal, charge = readBP()
    epsilon = 1.0E-03
    model = gp.Model('IP')
    ####################################################################################################################################
    # 配置部分
    K={}
    Q={}
    for i in S:
        for t in T:
            K[i,t]=model.addVar(lb=0,ub=charge[i,t],vtype=GRB.INTEGER,name='K[{},{}]'.format(i,t))
            Q[i,t]=model.addVar(lb=0,ub=normal[i,t],vtype=GRB.INTEGER,name='Q[{},{}]'.format(i,t))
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
    for i,t,l,j,t_,l_ in varc[6]:
        if t not in T[4*2:4*2+4*3]:
            x_D_a[i,t,l,j,t_,l_].ub=0
    x_ARC_a = [x_SC_a, x_M_a, x_C_a, x_R_a, x_SK_a,x_W_a,x_D_a]
    # n=np.zeros((len(S),len(S),len(T)),dtype=int)
    # for i in S:
    #     for j in S:
    #         for t in T:
    #             n[i,j,t]=int(np.floor(np.log2(OD[i,j,t]+1)))
    # y={(k,i,t,l,j,t_,l_):0 for i,t,l,j,t_,l_ in varc[2] for k in range(n[i,j,t]+1)}

    # ##############################
    pr={(i,j,t):0 for i, t, l, j, t_, l_ in varc[2]}
    sigma=-Sig
    prmin=bp['prmin']
    prmax=bp['prmax']
    # prmin=prices
    # prmax=prices
    od=model.addVars(pr, vtype=GRB.CONTINUOUS, name='od')
    od_floor = model.addVars(pr, vtype=GRB.INTEGER, name='od_floor')
    pr = {(i, j, t): 0 for i, t, l, j, t_, l_ in varc[2]}
    # pr = model.addVars(pr,lb=prmin,ub=prmax, vtype=GRB.CONTINUOUS,name='pr')

    # tmp = model.addVars(pr, lb=-GRB.INFINITY, vtype=GRB.CONTINUOUS, name='tmp3')
    # LN={(i,j,t): 0 for i, t, l, j, t_, l_ in varc[2]}
    # LN=model.addVars(LN,lb=-GRB.INFINITY, vtype=GRB.CONTINUOUS, name='LN')
    # theta = {(i,j,t,m):(i,j,t) for i, t, l, j, t_, l_ in varc[2] for m in range(M)}
    # lamda = {(i,j,t,m):(i,j,t) for i, t, l, j, t_, l_ in varc[2] for m in range(M)}
    # theta = model.addVars(theta,vtype=GRB.CONTINUOUS,name='theta')
    # lamda = model.addVars(lamda,vtype=GRB.BINARY,name='lamda')
    # P = {(i,j,t): 0 for i, t, l, j, t_, l_ in varc[2]}
    # P=model.addVars(P,vtype=GRB.CONTINUOUS,name='P')

    ####################################################################################################################################
    # 引入效用函数
    TC = {}
    # PU = {}
    # DO = {}
    MT = {}
    V = {}
    TC['a'] = {(i, j, t): pr[i,j,t] * time_[i, j] * time_interval for i, t, l, j, t_, l_ in varc[2]}
    MT['a'] = {(i, j, t): time_[i, j] * time_interval for i, t, l, j, t_, l_ in varc[2]}
    # PU['a'] = {(i, j, t): gp.quicksum(x_arc.sum('*', '*', '*', i, t, l) for x_arc in x_ARC_a) for i, t, l, j, t_, l_
    #            in varc[2]}
    # DO['a'] = {(i, j, t): K[i] + Q[i] - gp.quicksum(x_arc.sum('*', '*', '*', j, t_, l_) for x_arc in x_ARC_a) for i, t, l, j, t_, l_ in varc[2]}
    V['a'] = {(i, j, t): 0.4*TC['a'][i, j, t] + 0.6 * MT['a'][i,j,t] for i, t, l, j, t_, l_ in varc[2]}
    TMP = model.addVars(varc[2],vtype=GRB.CONTINUOUS, name='TMP2')
    # TMP={}
    # tmp={}
    # od={}
    # for i, t, l, j, t_, l_ in varc[2]:
    #     tmp[i, t, l, j, t_, l_]=V['a'][i,j,t]*sigma
    # for i, t, l, j, t_, l_ in varc[2]:
    #     TMP[i, t, l, j, t_, l_] = np.e ** (tmp[i, t, l, j, t_, l_])
    # for i, t, l, j, t_, l_ in varc[2]:
    #     od[i,j,t]=OD[i,j,t]*TMP[i, t, l, j, t_, l_]

    # model.addConstrs(tmp[i, t, l, j, t_, l_]==V['a'][i,j,t]*sigma for i, t, l, j, t_, l_ in varc[2])
    # for i, t, l, j, t_, l_ in varc[2]:
    #     model.addGenConstrExp(tmp[i, t, l, j, t_, l_],TMP[i, t, l, j, t_, l_],options="FuncPieces=301")
    # model.addConstrs(od[i,j,t]==OD[i,j,t]*TMP[i, t, l, j, t_, l_] for i, t, l, j, t_, l_ in varc[2])

    # model.addConstrs(P[i,j,t]==od[i,j,t]/OD[i,j,t] for i, t, l, j, t_, l_ in varc[2])
    # model.addConstrs(LN[i,j,t]==V['a'][i,j,t]*sigma for i, t, l, j, t_, l_ in varc[2])
    # model.addConstrs(V['a'][i,j,t]*sigma<=(od[i,j,t]/OD[i,j,t])*1/points_x[m] + points_y[m]-1 for i, t, l, j, t_, l_ in varc[2] for m in range(M))
    # for i, t, l, j, t_, l_ in varc[2]:
    #     model.addGenConstrPWL(P[i,j,t],tmp[i,j,t],points_x,points_y)
    # model.addConstrs(LN[i,j,t]>=tmp[i,j,t] for i, t, l, j, t_, l_ in varc[2])
    # model.addConstrs(V['a'][i,j,t]*sigma>=gp.quicksum(theta[i,j,t,m]*points_y[m] for m in range(M)) for i, t, l, j, t_, l_ in varc[2])
    # model.addConstrs(gp.quicksum(theta[i,j,t,m]*points_x[m] for m in range(M)) == (od[i,j,t]/OD[i,j,t]) for i, t, l, j, t_, l_ in varc[2])
    # model.addConstrs(gp.quicksum(theta[i,j,t,m] for m in range(M)) == 1 for i, t, l, j, t_, l_ in varc[2])
    # model.addConstrs((gp.quicksum(lamda[i,j,t,m] for m in range(M-1)) == 1 for i, t, l, j, t_, l_ in varc[2]),name='lamdasum')
    # model.addConstrs(theta[i,j,t,0]<=lamda[i,j,t,0] for i, t, l, j, t_, l_ in varc[2])
    # model.addConstrs(theta[i,j,t,m]<=lamda[i,j,t,m-1]+lamda[i,j,t,m] for i, t, l, j, t_, l_ in varc[2] for m in range(1,M-1))
    # model.addConstrs(theta[i,j,t,M-1]<=lamda[i,j,t,M-2] for i, t, l, j, t_, l_ in varc[2])


    # z=model.addVars(y,vtype=GRB.CONTINUOUS,name='z')
    # y=model.addVars(y,vtype=GRB.BINARY,name='y')
    # model.addConstrs(x_M_a[i,t,l,j,t_,l_]==gp.quicksum((2**k)*y[k,i,t,l,j,t_,l_] for k in range(n[i,j,t]))+(OD[i,j,t]-2**n[i,j,t]+1)*y[n[i,j,t],i,t,l,j,t_,l_] for i,t,l,j,t_,l_ in varc[2])
    # model.addConstrs(TMP[i,t,l,j,t_,l_]==(gp.quicksum((2**k)*z[k,i,t,l,j,t_,l_] for k in range(n[i,j,t]))+(OD[i,j,t]-2**n[i,j,t]+1)*z[n[i,j,t],i,t,l,j,t_,l_]) for i,t,l,j,t_,l_ in varc[2])
    # model.addConstrs(z[k,i,t,l,j,t_,l_]<=pr[i,j,t] for i,t,l,j,t_,l_ in varc[2] for k in range(n[i,j,t]+1))
    # model.addConstrs(z[k,i,t,l,j,t_,l_]<=prmax*y[k,i,t,l,j,t_,l_] for i,t,l,j,t_,l_ in varc[2] for k in range(n[i,j,t]+1))
    # model.addConstrs(z[k,i,t,l,j,t_,l_]>=pr[i,j,t]+prmax*(y[k,i,t,l,j,t_,l_]-1) for i,t,l,j,t_,l_ in varc[2] for k in range(n[i,j,t]+1))


    ####################################################################################################################################
    # 车辆相关约束条件
    model.addConstrs(
        gp.quicksum(x_D_a[i, t, l, i, t + 1, max(L[[abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L].index(min([abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L]))], bp['safe'])] for l in L[1:])+
         gp.quicksum(x_C_a[i, t, l, i, t + 1, min(L[[abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L].index(min([abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L]))], 1)] for l in L[:-1])
                     <=bp['Klimit']-(bp['Kmax']-charge[i,t]) for i in S for t in T[1:-1])
    model.addConstrs((x_SC_a[len(S), 0, 1, i, 1, 1] <= K[i,0]+Q[i,0] for i in S),name='station_capacity')
    model.addConstrs(
        (gp.quicksum(x_D_a[i, t, l, i, t + 1, max(L[[abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L].index(min([abs(l - time_interval * bp['normal_charging_rate'] - s) for s in L]))], bp['safe'])] for l in L[1:])+
         gp.quicksum(x_C_a[i, t, l, i, t + 1, min(L[[abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L].index(min([abs(l + time_interval * bp['normal_charging_rate'] - s) for s in L]))], 1)] for l in L[:-1])<=K[i,t]
         for i in S for t in T[1:-1]), name='charging')
    model.addConstrs(x_W_a.sum(i,t,'*',i,t+1,'*')-Q[i,t]<=0 for i in S for t in T[1:-1])
    model.addConstrs(od_floor[i, j, t] <= od[i, j, t] for i, t, l, j, t_, l_ in varc[2])
    model.addConstrs(od[i, j, t] <= od_floor[i, j, t]+1-epsilon for i, t, l, j, t_, l_ in varc[2])
    model.addConstrs((x_M_a.sum(i, t, '*', j, t_, '*')- od_floor[i,j,t]<=0 for i, t, l, j, t_, l_ in varc[2]),name='OD_a')
    # model.addConstrs((x_M_a.sum(i, t, '*', j, t_, '*') - np.floor(od[i, j, t]) <= 0 for i, t, l, j, t_, l_ in varc[2]),
    #                  name='OD_a')
    model.addConstr(gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] for i in S) <= bp['Fmax'],
                    name='source_a')
    model.addConstrs((gp.quicksum(x_arc.sum(i, t, l, '*', '*', '*') for x_arc in x_ARC_a) - gp.quicksum(
        x_arc.sum('*', '*', '*', i, t, l) for x_arc in x_ARC_a)==0 for i in S for t in T for l in L),name='autonomous_flow')
    # model.addConstrs((x_SC_a[len(S), 0, 1, i, 1, 1] - gp.quicksum(
    #     x_SK_a[i, len(T) - 1, l, len(S) + 1, len(T), 0.2] for l in L)== 0 for i in S),name='a_source_sink_flow')

    # model.addConstrs(x_M_a.sum('*', t, '*', '*', '*', '*')<=np.sum(OD[:,:,t]) for t in T)
    # model.addConstrs(gp.quicksum((2**k)*y[k,i,t,l,j,t_,l_] for k in range(n[i,j,t]))+(OD[i,j,t]-2**n[i,j,t]+1)*y[n[i,j,t],i,t,l,j,t_,l_]<=OD[i,j,t] for i,t,l,j,t_,l_ in varc[2])
    # model.addConstrs(x_M_a.sum('*', t, '*', '*', '*', '*')+x_R_a.sum('*', t, '*', '*', '*', '*')<=gp.quicksum(K[j]+Q[j]  - gp.quicksum(
    #     x_arc.sum('*', '*', '*', j, t_, '*') for x_arc in x_ARC_a) for i, _, _, j, t_, _ in varc[2] if t_==t+time_[i,j]) for t in T)
    # model.addConstrs(x_M_a.sum('*', t, '*', '*', '*', '*')+x_R_a.sum('*', t, '*', '*', '*', '*')<=gp.quicksum(gp.quicksum(x_arc.sum('*', '*', '*', i, t1, '*') for x_arc in x_ARC_a) for i, t1, _, _, _, _
    #            in varc[2] if t1==t) for t in T)

    ####################################################################################################################################
    # 定义目标函数
    obj =gp.quicksum(
        pr[i,j,t]*x_M_a[i,t,l,j,t_,l_] * time_[i, j] * time_interval for i, t, l, j, t_, l_ in
        varc[2])+gp.quicksum(x_D_a[i,t,l,j,t_,l_]*time_interval*(bp['re']) for i,t,l,j,t_,l_ in varc[6]) - gp.quicksum(
        x_R_a[i, t, l, j, t_, l_] * time_[i, j] * time_interval * (bp['ce']) for i, t, l, j, t_, l_ in
        varc[3])-gp.quicksum(x_SC_a[len(S), 0, 1, i, 1, 1] * bp['ca'] for i in S)-gp.quicksum(Q[i,t] for i in S for t in T)*bp['cp']*time_interval-gp.quicksum(K[i,t] for i in S for t in T)*bp['cs']*time_interval
    model.setObjective(obj, GRB.MAXIMIZE)
    model.update()
    model.write('model file\MINLP.lp')
    # model.setParam('NonConvex',2)
    model.Params.TimeLimit =3600*2
    # model.setObjective(0)
    # model.params.NoRelHeurTime = 200
    model.Params.MIPGap=1.0E-06
    # model.Params.Presolve=0
    model.optimize()
    print('目标函数值：',model.objval)
    print('求解时间：',model.runtime)
    return np.array(model.X),model.varname




