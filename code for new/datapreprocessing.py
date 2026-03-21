import numpy as np
import pandas as pd
import os
from copy import deepcopy
filenames = os.listdir(r'C:\Users\Admin\Desktop\code for new')
file_copy=deepcopy(filenames)
for i in range(len(filenames)):
    if 'computational' in filenames[i]:
        pass
    else:
        file_copy.remove(filenames[i])
writer = pd.ExcelWriter(r'实验2静态定价.xlsx',mode='w')
for i in range(80):
    data=pd.read_excel(r'C:\Users\Admin\Desktop\code for new\\'+file_copy[i])
    data.to_excel(writer,index=False,sheet_name='静态定价{}'.format(i+1))
writer._save()

