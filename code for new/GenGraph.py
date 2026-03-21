def genVARC(time,battery,S,T,L,OD,safe=0.2,time_interval=15,normal_charging_rate=1/225):
    # 定义节点
    vertex = [(i, t, l) for i in S for t in T for l in L]
    # 定义弧
    arc_ori = []
    for i, t, l in vertex:
        if l>L[0]:
            vertex_d = [(j, t + time[i, j], L[[abs(l - battery[i, j] - s) for s in L].index(min([abs(l - battery[i, j] - s) for s in L]))]) for j in S if (i != j and L[[abs(l - battery[i, j] - s) for s in L].index(min([abs(l - battery[i, j] - s) for s in L]))]>=safe)]
            arc_ori = arc_ori + [*zip(len(vertex_d) * [(i, t, l), ], vertex_d)]
    arc_SOURCE = {(len(S), 0, 1, i, 1, 1): 0 for i in S}  # 生成源弧
    arc_SINK = {(i, len(T) - 1, l, len(S) + 1, len(T), 0.2): 0 for i in S for l in L}  # 生成汇弧
    arc_ori = {e + f: 0 for e, f in arc_ori}

    arc_R = {}
    arc_M = {}
    for i,t,l,j,t_,l_ in arc_ori:
        if t_ < len(T):
            if l-battery[i,j]>=l_:
                if OD[i][j][t] != 0:
                    arc_M[i,t,l,j,t_,l_] = 0  # 生成服务弧
                else:
                    arc_R[i,t,l,j,t_,l_]=0  # 生成搬迁弧
    # 搬迁弧处理
    for k in S:
        for i in S:
            for j in S:
                if i!=j and i!=k and j!=k:
                    if time[i,k]==time[i,j]+time[j,k]:
                        if battery[i,k]==battery[i,j]+battery[j,k]:
                            for e in list(arc_R.keys()):
                                if e[0]==i:
                                    if e[3]==j:
                                        arc_R.pop(e,None)

    arc_C = {e: 0 for e in
             [(i, t, l) + (i, t + 1, min(L[[abs(l + time_interval * normal_charging_rate - s) for s in L].index(min([abs(l + time_interval * normal_charging_rate - s) for s in L]))], 1)) for i in S for t in T[1:-1] for l
              in L[:-1]]}  # 生成充电弧
    arc_W = {e: 0 for e in
             [(i, t, l) + (i, t + 1, l) for i in S for t in T[1:-1] for l in L]}  # 生成等待弧
    arc_D = {e: 0 for e in
             [(i, t, l) + (i, t + 1, max(L[[abs(l - time_interval * normal_charging_rate - s) for s in L].index(min([abs(l - time_interval * normal_charging_rate - s) for s in L]))], safe)) for i in S for t in T[1:-1] for l
              in L[1:]]}  # 生成放电弧
    varc = [arc_SOURCE, arc_C, arc_M, arc_R, arc_SINK,arc_W,arc_D]
    return varc