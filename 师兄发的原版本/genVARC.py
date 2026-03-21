def genVARC(trip_time,battery,S,T,L,safe,time_interval=15,normal_charging_rate=1/225):
    '''
    trip_time:i到j的行程时间
    K:发电机集合
    T:时间集合
    OD:t时刻,i到j的人工车或自动驾驶车辆的需求量。
    L:电量等级，L=[2,3,4,5,6,7,8,9,10]

    
    弧集合的数据结构:  arc = {(i,t,l,j,t_,l_) :0 } 其中w表示场景,k表示弧种类
    源弧标号:(len(s),0,L[-1],i,1,L[-1])  , 汇弧标号:(i , len(T) -1,l ,len(s)+1 , len(T),L[-1])
    t从0开始,节点1 (i,0)
    '''
    
    ################################定义节点
    vertex = [(i,t,l) for i in S for t in T for l in L]
    
    ################################定义弧
    
    #源弧
    A_arc_SOURCE = {(len(S),0,L[-1],i,1,L[-1]) : 0  for i in S}

    # #汇弧
    # A_arc_SINK = {(i,len(T)-1,l,len(S)+1,len(T),l):0  for i in S for l in L}
    # 汇弧
    A_arc_SINK = {(i, len(T) - 1, L[-1], len(S) + 1, len(T), L[-1]): 0 for i in S}

    #进入弧
    H_arc_E = {(len(S)+i,t,i,t):0 for i in S for t in T}
    
    #离开弧
    H_arc_D = {(i,t,i+len(S),t):0  for i in S for t in T}
    # H车的汇弧
    H_arc_SINK = {(i, len(T) - 1, len(S) + 1, len(T)): 0 for i in S}

    #服务弧和搬迁弧
    arc_R = {}
    arc_S = {}
    arc_ori = []
    for i, t,l in vertex:
        vertex_d = [(i,t,l,j,t+trip_time[i,j],l-battery[i,j])  for j in S if (j != i and l - battery[i,j] >= safe)]
        arc_ori += vertex_d
    
    A_arc_R = {}  #搬迁弧集合
    A_arc_S = {}  #服务弧集合
    
    for i,t,l,j,t_,l_ in arc_ori:
        if t_ < len(T):
            if i != j :
            #if l-battery[i,j] >= safe:   ###############
                if l-battery[i,j] == l_:
                    #if (OD_A[i][j][t] != 0) or (OD_B[i][j][t] != 0) :
                    A_arc_S[i,t,l,j,t_,l_] = 0
                
                    A_arc_R[i,t,l,j,t_,l_] = 0    #添加调度弧
    
    H_arc_R = {}
    H_arc_S = {}
    arc_ori = []
    vertex = [(i,t) for i in S for t in T]
    for i, t in vertex:
        vertex_d = [(i,t,j,t+trip_time[i,j])  for j in S if (j != i)]
        arc_ori += vertex_d
    
    for i,t,j,t_ in arc_ori:
        if t_ < len(T):
            #if (OD_H[i][j][t] != 0) or (OD_B[i][j][t] != 0):
            H_arc_S[i,t,j,t_] = 0
            
            H_arc_R[i,t,j,t_] = 0    #添加调度弧
    #搬迁弧的处理
    for i in S:
        for j in S:
            for h in S:
                if (i != j) and (i != h) and (j != h ):
                    if trip_time[i,j]==trip_time[i,h]+trip_time[h,j]:
                                for e in list(H_arc_R.keys()):
                                    if e[0]==i:
                                        if e[2]==j:
                                            H_arc_R.pop(e,None) 
    arc_R['A'] = A_arc_R
    arc_R['H'] = H_arc_R
    arc_S['A'] = A_arc_S
    arc_S['H'] = H_arc_S
    #等待弧
    arc_I = {}
    A_arc_I = {(i,t,l,i,(t+1),l) :0  for i in S for t in T[:-1] for l in L}
    H_arc_I = {(i,t,i,(t+1)) :0  for i in S for t in T[:-1]}
    arc_I['A'] = A_arc_I
    arc_I['H'] = H_arc_I
    #充电弧
    A_arc_C = {(i, t, l,i, t + 1, min(l+1,L[-1])):0 for i in S for t in T[:-1] for l in L[:-1] if l != L[-1]}  # 生成充电弧

   
    varc = {'A_arc_SOURCE':A_arc_SOURCE , 'A_arc_SINK':A_arc_SINK ,  'H_arc_SINK':H_arc_SINK ,'arc_R':arc_R ,
            'arc_S' : arc_S , 'arc_I':arc_I,'A_arc_C':A_arc_C,'H_arc_D':H_arc_D,'H_arc_E':H_arc_E}  #,'OD_k' :OD_k,'P_k':P_k , 'V':V,'PU' :PU}
    return varc