def genVARC(trip_time, S, T, safe=0, time_interval=15):
    '''
    基于给出的数学建模生成时空网络弧集合（无充电弧、无电量维度）。

    弧集合的数据结构:
      - 服务弧 / 搬迁弧: (i, t, j, t_) 表示从区域 i 的时间 t 到区域 j 的时间 t_
      - 等待弧: (i, t, i, t+1)
      - 源弧: (len(S), 0, i, 1)   超级源 -> 区域 i 的首时刻
      - 汇弧: (i, len(T)-1, len(S)+1, len(T)) 区域 i 末时刻 -> 超级汇

    参数:
        trip_time: 行程时间矩阵/字典 {(i,j): travel_time}
        S: 区域集合
        T: 时间集合（序号，从0开始，长度为len(T)）
        safe: 预留参数（无电量约束时可忽略）
        time_interval: 时间粒度（未直接使用，保留接口）
    '''

    # 服务弧与搬迁弧（这里统一生成，是否服务或搬迁由上层约束控制）
    arc_S_A = {}
    arc_R_A = {}
    for i in S:
        for j in S:
            if i == j:
                continue
            for t in T:
                t_to = t + trip_time[i, j]
                if t_to < len(T):
                    arc_S_A[i, t, j, t_to] = 0
                    arc_R_A[i, t, j, t_to] = 0  # 调度/搬迁弧

    # 等待弧
    arc_I_A = {(i, t, i, t + 1): 0 for i in S for t in T[:-1]}

    # 源弧、汇弧
    A_arc_SOURCE = {(len(S), 0, i, 1): 0 for i in S}
    A_arc_SINK = {(i, len(T) - 1, len(S) + 1, len(T)): 0 for i in S}

    arc_R = {'A': arc_R_A}
    arc_S = {'A': arc_S_A}
    arc_I = {'A': arc_I_A}

    varc = {
        'A_arc_SOURCE': A_arc_SOURCE,
        'A_arc_SINK': A_arc_SINK,
        'arc_R': arc_R,
        'arc_S': arc_S,
        'arc_I': arc_I
    }
    return varc