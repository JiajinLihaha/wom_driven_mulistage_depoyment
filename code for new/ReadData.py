import pandas as pd
import numpy as np
from geopy.distance import geodesic as gd
def read_DTB(S,v_driving,normal_discharging_rate,charging_interval=1/15):
    data = pd.read_excel(r'parking station\location output[{}].xlsx'.format(len(S)))
    yita=1.2
    distance = {}
    time = {}
    battery={}
    for i in data.iloc[:, 0]:
        for j in data.iloc[:, 0]:
            p1=(data.iloc[i-1,1],data.iloc[i-1,2])
            p2=(data.iloc[j-1,1],data.iloc[j-1,2])
            distance[i,j]=yita*gd(p1,p2).km
            battery[i, j] = np.ceil(distance[i,j]*normal_discharging_rate/charging_interval)*charging_interval
            time[i,j]=np.ceil(distance[i,j] * 4 / v_driving).astype(int)
    return distance,time,battery

def readOD(S,T):
    OD = np.zeros([len(S), len(S), len(T)]).astype(int)
    for i in range(len(T)):
        OD[:,:,i]=pd.read_excel(r'OD\OD[{}].xlsx'.format(len(S)),sheet_name='{}'.format(i),header=0,index_col=0)
    np.save('OD\OD for read.npy', OD)
    return OD
