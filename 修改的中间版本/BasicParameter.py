def saveBP(p_s,Pi_lb, Pi_ub,S_E_ub,S_E_lb,S_D_ub,S_D_lb):
    filename='C:/Users/刘洪汛/Desktop/童-网约车/实验程序/实验数据/data.txt'
    f = open(filename,'w')
    f.write(str(p_s)+'\n')
    f.write(str(Pi_lb) + '\n')
    f.write(str(Pi_ub)+'\n')
    f.write(str(S_E_ub)+'\n')
    f.write(str(S_E_lb) + '\n')
    f.write(str(S_D_ub)+'\n')
    f.write(str(S_D_lb) + '\n')
    f.close()




def readBP():
    file = 'C:/Users/刘洪汛/Desktop/童-网约车/实验程序/实验数据/data.txt'
    f = open(file, 'r')
    S = eval(f.readline().strip('\n'))
    time_ = eval(f.readline().strip('\n'))
    battery = eval(f.readline().strip('\n'))
    p_s = eval(f.readline().strip('\n'))
    f.close()
    return  S, time_,battery, p_s
