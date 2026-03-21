import gurobipy as gp
from gurobipy import GRB
import os
import numpy as np
# 动态定价模块
def fix_price(price,varc,time_,time_interval,OD):
    # if os.path.exists('model file\FixPrice.lp'):
    #     model=gp.read('model file\FixPrice.lp')
    #     model.Params.Outputflag = 0
    #     model.optimize()
    #     for i in range(len(model.varname)):
    #         if 'od_floor' in model.varname[i]:
    #             print(model.varname[i], '=', model.X[i])
    #     return np.array(model.X)
    from BPSmodel import BPS
    M = 5
    points_x, points_y = BPS(M)
    model = gp.Model('IP')
    pr = {(i, j, t): 0 for i, t, l, j, t_, l_ in varc[2]}
    sigma = 0.1
    epsilon=1.0E-03
    od = model.addVars(pr, lb=0,vtype=GRB.CONTINUOUS, name='od')
    od_floor=model.addVars(pr, lb=0,vtype=GRB.INTEGER, name='od_floor')
    pr = model.addVars(pr, lb=price,ub=price,vtype=GRB.CONTINUOUS, name='pr')
    theta = {(i, j, t, m): (i, j, t) for i, t, l, j, t_, l_ in varc[2] for m in range(M)}
    lamda = {(i, j, t, m): (i, j, t) for i, t, l, j, t_, l_ in varc[2] for m in range(M - 1)}
    theta=model.addVars(theta,lb=0,vtype=GRB.CONTINUOUS,name='theta')
    lamda=model.addVars(lamda,lb=0,vtype=GRB.BINARY,name='lamda')
    TC = {}
    MT = {}
    V = {}
    TC['a'] = {(i, j, t): pr[i, j, t] * time_[i, j] * time_interval for i, t, l, j, t_, l_ in varc[2]}
    MT['a'] = {(i, j, t): time_[i, j] * time_interval for i, t, l, j, t_, l_ in varc[2]}
    V['a'] = {(i, j, t): -0.2*TC['a'][i, j, t] -0.3*MT['a'][i, j, t] for i, t, l, j, t_, l_ in varc[2]}
    model.addConstrs(V['a'][i, j, t] * sigma <= od[i, j, t] / OD[i, j, t] * 1 / points_x[m] + points_y[m] - 1 for i, t, l, j, t_, l_ in varc[2] for m in range(M))
    model.addConstrs(V['a'][i, j, t] * sigma >= gp.quicksum(theta[i, j, t, m] * points_y[m] for m in range(M)) for i, t, l, j, t_, l_ in varc[2])
    model.addConstrs(gp.quicksum(theta[i, j, t, m] * points_x[m] for m in range(M)) == od[i, j, t] / OD[i, j, t] for i, t, l, j, t_, l_ in varc[2])
    model.addConstrs(gp.quicksum(theta[i, j, t, m] for m in range(M)) == 1 for i, t, l, j, t_, l_ in varc[2])
    model.addConstrs(gp.quicksum(lamda[i, j, t, m] for m in range(M - 1)) == 1 for i, t, l, j, t_, l_ in varc[2])
    model.addConstrs(theta[i,j,t,0]<=lamda[i,j,t,0] for i,t,l,j,t_,l_ in varc[2])
    model.addConstrs(theta[i, j, t, m] <= lamda[i, j, t, m - 1] + lamda[i, j, t, m] for i, t, l, j, t_, l_ in varc[2] for m in range(1, M - 1))
    model.addConstrs(theta[i, j, t, M - 1] <= lamda[i, j, t, M - 2] for i, t, l, j, t_, l_ in varc[2])
    model.addConstrs(od_floor[i, j, t] <= od[i, j, t] for i, t, l, j, t_, l_ in varc[2])
    model.addConstrs(od[i, j, t] <= od_floor[i, j, t]+1-epsilon for i, t, l, j, t_, l_ in varc[2])
    model.update()
    model.write('model file\FixPrice.lp')
    model.Params.Outputflag=0
    model.optimize()
    OD_tmp=np.zeros_like(OD)
    for i, t, l, j, t_, l_ in varc[2]:
        if od_floor[i,j,t].X>0:
            OD_tmp[i,j,t]=od_floor[i,j,t].X
    return np.array(model.X),OD_tmp




