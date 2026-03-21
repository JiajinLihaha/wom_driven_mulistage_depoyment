import numpy as np
def space_time_battery_network(S,T,L,s_cost,p_cost,FS,re,price,PD):
    # 时空电池网络三维参数
    time_interval = 15
    # L = np.linspace(0, 1, int(225/time_interval) + 1)[3:]
    # L = np.linspace(0, 1, 10 + 1)[2:]
    # T = np.linspace(0, 18, 18 + 1).astype(int)
    # S = list(range(15))
    parking_demand=PD
    # 站点配置参数
    station_parameter = {'Fmax': FS, 'Kmax': 50, 'Qmax': 100, 'rou': 100, 'Klimit': 80}
    # station_parameter = {'Fmax':len(S)*50,'Kmax':50,'Qmax':100,'rou':100,'Klimit':80}
    # 车辆基础参数
    vehicle_parameter = {'v_driving':30,'safe':0.2,'normal_charging_rate':1/225,'normal_discharging_rate':1/150,
                         'charging_interval':1 / (225/time_interval)}
    # 运营相关参数
    # operation_parameter = {'ce': 0.2,'cs':6/(24*60),'cp':2/(24*60),'ca':10*(len(T)-1)/(4*24),'prmin':0.3,'prmax':0.5,'re':0.0089}
    operation_parameter = {'ce': 0.2, 'cs': s_cost, 'cp': p_cost, 'ca': 10 * (len(T) - 1) / (4 * 24),
                           'prmin': 0.3, 'prmax': 0.5, 're': re}
    bp = {**station_parameter,**vehicle_parameter,**operation_parameter}
    if price==None:
        pass
    else:
        bp['prmin']=price
        bp['prmax']=price
    return S,T,L,time_interval,bp,parking_demand