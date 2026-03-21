import numpy as np
import pandas as pd
def saveBP(time_interval, T, S, L, bp, distance, time_,battery, varc):
    filename='BasicParameter.txt'
    f = open(filename,'w')
    f.write(str(time_interval)+'\n')
    f.write(str(T.tolist())+'\n')
    f.write(str(S)+'\n')
    f.write(str(L.tolist())+'\n')
    f.write(str(bp)+'\n')
    f.write(str(distance)+'\n')
    f.write(str(time_)+'\n')
    f.write(str(battery) + '\n')
    f.write(str(varc)+'\n')
    f.close()

def readBP(PD):
    file = 'BasicParameter.txt'
    f = open(file, 'r')
    time_interval = int(f.readline().strip('\n'))
    T = eval(f.readline().strip('\n'))
    S = eval(f.readline().strip('\n'))
    L = eval(f.readline().strip('\n'))
    bp = eval(f.readline().strip('\n'))
    distance = eval(f.readline().strip('\n'))
    time_ = eval(f.readline().strip('\n'))
    battery = eval(f.readline().strip('\n'))
    OD=np.load('OD\OD for read.npy')
    varc = eval(f.readline().strip('\n')[1:-1])
    normal = np.array(pd.read_excel('parking station\Available Parking Spaces[{},{},{}].xlsx'.format(len(S),len(T),PD),sheet_name='available normal',index_col=0)).astype(int)
    charge = np.array(pd.read_excel('parking station\Available Parking Spaces[{},{},{}].xlsx'.format(len(S),len(T),PD),sheet_name='available charge',index_col=0)).astype(int)
    f.close()
    return time_interval, T, S, L, bp, distance, time_,battery, OD, varc,normal,charge
