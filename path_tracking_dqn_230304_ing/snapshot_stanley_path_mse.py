# -*- coding: utf-8 -*-
"""
Created on Mon Jan 16 22:14:56 2023

@author: tmdrj
"""
import pandas as pd
import os
import matplotlib.pyplot as plt
import sys
import pathlib
sys.path.append(str(pathlib.Path(__file__).parent.parent.parent))
import cubic_spline_planner 

ax = [0.0, 20.0, 50.0, 80.0, 100.0]
ay = [3.0, 10.0, -30.0, 40.0, -30.0]
 

cx, cy, cyaw, ck, s = cubic_spline_planner.calc_spline_course(
    ax, ay, ds=0.1)




       
#noiseVar=0
path_noise_0 = 'C:/Users/tmdrj/Desktop/aipSources/stanley_data_save_speed=100_noiseVar=0.5'
file_list_noise_0 = os.listdir(path_noise_0)
  
for i in range(0, len(file_list_noise_0)):
    print(file_list_noise_0[i])

    noise_0_x_coor=pd.read_excel(path_noise_0+'/'+file_list_noise_0[i],sheet_name=0)
    globals()["x_0_{}".format(i)]=noise_0_x_coor.iloc[0].to_list()
    globals()["x_0_{}".format(i)].pop(0)
    globals()["x_0_{}".format(i)].pop(0)
    
    noise_0_y_coor=pd.read_excel(path_noise_0+'/'+file_list_noise_0[i],sheet_name=1)
    globals()["y_0_{}".format(i)]=noise_0_y_coor.iloc[0].to_list()
    globals()["y_0_{}".format(i)].pop(0)
    globals()["y_0_{}".format(i)].pop(0)
    
    noise_0_time=pd.read_excel(path_noise_0+'/'+file_list_noise_0[i],sheet_name=2)
    globals()["t_0_{}".format(i)]=noise_0_time.iloc[0].to_list()
    globals()["t_0_{}".format(i)].pop()
    globals()["t_0_{}".format(i)].pop(0)
    
    noise_0_mse=pd.read_excel(path_noise_0+'/'+file_list_noise_0[i],sheet_name=3)
    globals()["m_0_{}".format(i)]=noise_0_mse.iloc[0].to_list()
    globals()["m_0_{}".format(i)].pop(0)
    
    noise_0_gain=pd.read_excel(path_noise_0+'/'+file_list_noise_0[i],sheet_name=4)
    globals()["g_0_{}".format(i)]=noise_0_gain.iloc[0].to_list()
    globals()["g_0_{}".format(i)].pop(0)


 


plt.figure(1)

plt.plot(cx, cy,"-k",linestyle='--')
plt.plot(globals()["x_0_{}".format(0)], globals()["y_0_{}".format(0)],"-b")
plt.plot(globals()["x_0_{}".format(1)], globals()["y_0_{}".format(1)],"-r")
plt.plot(globals()["x_0_{}".format(2)], globals()["y_0_{}".format(2)],"-c")
plt.plot(globals()["x_0_{}".format(3)], globals()["y_0_{}".format(3)],"-m")
plt.plot(globals()["x_0_{}".format(4)], globals()["y_0_{}".format(4)],"-y")
 
plt.legend(["ideal trajectory","control gain : k = "+str((globals()["g_0_{}".format(0)][0]))
            ,"control gain : k = "+str((globals()["g_0_{}".format(1)][0]))
            ,"control gain : k = "+str((globals()["g_0_{}".format(2)][0]))
            ,"control gain : k = "+str((globals()["g_0_{}".format(3)][0]))
            ,"control gain : k = "+str((globals()["g_0_{}".format(4)][0]))],loc='best')
 
 
plt.grid(True)
plt.xlabel('x-coordinate')
plt.ylabel('y-coordinate')
plt.show()

#------------------

plt.figure("mse_")

plt.plot(globals()["t_0_{}".format(0)], globals()["m_0_{}".format(0)],"-b")
plt.plot(globals()["t_0_{}".format(1)], globals()["m_0_{}".format(1)],"-r")
plt.plot(globals()["t_0_{}".format(2)], globals()["m_0_{}".format(2)],"-c")
plt.plot(globals()["t_0_{}".format(3)], globals()["m_0_{}".format(3)],"-m")
plt.plot(globals()["t_0_{}".format(4)], globals()["m_0_{}".format(4)],"-y")
 
plt.legend(["control gain : k = "+str((globals()["g_0_{}".format(0)][0]))
            ,"control gain : k = "+str((globals()["g_0_{}".format(1)][0]))
            ,"control gain : k = "+str((globals()["g_0_{}".format(2)][0]))
            ,"control gain : k = "+str((globals()["g_0_{}".format(3)][0]))
            ,"control gain : k = "+str((globals()["g_0_{}".format(4)][0]))],loc='best')
 
  
plt.grid(True)
plt.xlabel('time[s]')
plt.ylabel('MSE')
plt.show()