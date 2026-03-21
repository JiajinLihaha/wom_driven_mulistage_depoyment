import numpy as np
def BPS(M):
    # BPS model
    U=np.linspace(0,1,101)[1:]
    E = {(m+1,v+1):np.inf for m in range(M) for v in range(len(U))}
    Pred = {(m+1,v+1):np.nan for m in range(M) for v in range(len(U))}
    error = {}
    for u in range(len(U)):
        for v in range(len(U)):
            error[u+1,v+1] = ((np.log(U[v])-np.log(U[u]))/(U[v]-U[u]))*(U[v]+U[u])-1-((np.log(U[v])-np.log(U[u]))**2)/((U[v]-U[u])**2)*U[v]*U[u]
    for v in range(1,len(U)+1):
        E[2,v] = error[1,v]
        Pred[2,v] = 1
    for m in range(3,M+1):
        for v in range(m,len(U)-(M-m)+1):
            for u in range(m-1,v):
                if E[m-1,u] + error[u,v] < E[m,v]:
                    E[m,v] = E[m-1,u] + error[u,v]
                    Pred[m,v]=u
    v = len(U)
    m = M
    points=[]
    while v!=1:
        points.append(v)
        v = Pred[m,v]
        m = m-1
    points.append(1)
    points.sort()
    points_x = [U[index-1] for index in points]
    points_y = [np.log(i) for i in points_x]
    return points_x,points_y
# points_x,points_y= BPS(5)
# tmp=0
# for i in range(1,len(points_x)):
#     for j in range(1,len(points_x)):
#         if j>i:
#             tmp+=(points_y[j]-points_y[i])/(points_x[j]-points_x[i])*(points_x[j]+points_x[i])-1-((points_y[j]-points_y[i])**2/(points_x[j]-points_x[i])**2)*points_x[j]*points_x[i]
# print(tmp)