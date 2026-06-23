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

#False
show_animation_pp=True

parameter=''       
#noiseVar=0

if (show_animation_pp ==True):
    path_noise_0 = 'C:/Users/tmdrj/Desktop/aipSources/pp_v=20_Var=0.5_x=[0.0, 5.0, 15.0, 10.0, 10.0, 25.0, 35.0, 30.0, 25.0]_y=[3.0, 13.0, 7.0, -13.0, -26.0, -26.0, 0.0, 11.0, 0.0]'
    parameter='k_pp = '
else:    
    path_noise_0 = 'C:/Users/tmdrj/Desktop/aipSources/st_v=100_Var=0.5_x=[0.0, 20.0, 50.0, 80.0, 100.0]_y=[3.0, 10.0, -30.0, 40.0, -30.0]'
    parameter='control gain : k = '
file_list_noise_0 = os.listdir(path_noise_0)
  
for i in range(0, len(file_list_noise_0)):
    print(file_list_noise_0[i])

    x_coor=pd.read_excel(path_noise_0+'/'+file_list_noise_0[i],sheet_name=0)
    globals()["x_0_{}".format(i)]=x_coor.iloc[0].to_list()
    globals()["x_0_{}".format(i)].pop(0)
    globals()["x_0_{}".format(i)].pop(0)
    
    y_coor=pd.read_excel(path_noise_0+'/'+file_list_noise_0[i],sheet_name=1)
    globals()["y_0_{}".format(i)]=y_coor.iloc[0].to_list()
    globals()["y_0_{}".format(i)].pop(0)
    globals()["y_0_{}".format(i)].pop(0)
    
    time=pd.read_excel(path_noise_0+'/'+file_list_noise_0[i],sheet_name=2)
    globals()["t_0_{}".format(i)]=time.iloc[0].to_list()
    globals()["t_0_{}".format(i)].pop()
    globals()["t_0_{}".format(i)].pop(0)
    
    mse=pd.read_excel(path_noise_0+'/'+file_list_noise_0[i],sheet_name=3)
    globals()["m_0_{}".format(i)]=mse.iloc[0].to_list()
    globals()["m_0_{}".format(i)].pop(0)
    
    gain=pd.read_excel(path_noise_0+'/'+file_list_noise_0[i],sheet_name=4)
    globals()["g_0_{}".format(i)]=gain.iloc[0].to_list()
    globals()["g_0_{}".format(i)].pop(0)
    
    x_ideal=pd.read_excel(path_noise_0+'/'+file_list_noise_0[i],sheet_name=5)
    globals()["x_1_{}".format(i)]=x_ideal.iloc[0].to_list()
    globals()["x_1_{}".format(i)].pop(0)
    
    y_ideal=pd.read_excel(path_noise_0+'/'+file_list_noise_0[i],sheet_name=6)
    globals()["y_1_{}".format(i)]=y_ideal.iloc[0].to_list()
    globals()["y_1_{}".format(i)].pop(0)

 
 
i=0

plt.figure(1)
plt.plot(globals()["x_1_{}".format(0)], globals()["y_1_{}".format(0)],"-k",linestyle='--')
 
while(i<len(file_list_noise_0)):
    plt.plot(globals()["x_0_{}".format(i)], globals()["y_0_{}".format(i)],label=parameter+str((globals()["g_0_{}".format(i)][0])))
    i=i+1

#plt.legend("ideal trajectory"+str((globals()["g_0_{}".format(0)][0])),loc='best')
plt.legend()
plt.grid(True)
plt.xlabel('x-coordinate')
plt.ylabel('y-coordinate')
plt.show()

#mse plot
i=0

plt.figure("mse_")
while(i<len(file_list_noise_0)):
    plt.plot(globals()["t_0_{}".format(i)], globals()["m_0_{}".format(i)],label=parameter+str((globals()["g_0_{}".format(i)][0])))
    i=i+1
 
  
plt.grid(True)
plt.legend()
plt.xlabel('time[s]')
plt.ylabel('MSE')
plt.show()