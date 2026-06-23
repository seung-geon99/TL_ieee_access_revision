"""
강화학습으로 학습된 가중치를 불러와 시뮬레이션 하는 코드
"""
 

import cubic_spline_planner
import numpy as np
import random
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
from collections import deque
import math
import sys
import pathlib
import pandas as pd
import os
sys.path.append(str(pathlib.Path(__file__).parent.parent.parent))



#MDP-A_noise : 0 : 1380 / 230823 
#MDP-A_noise : 0.05 : 1420 / 230825
#MDP-A_noise : 0.1 : 1360
model=load_model("D:/ysg/tracking_DQN_fourwheel_mdp_a_230825_re=d_f_ep=1420.h5")

#True
show_animation=False
show_image=False
save_data_dqn = False
save_per_dqn=False

save_orien_date=True

# 하이퍼 매개변수 설정
dt = 0.1
target_speed_dqn = 50/3.6  

max_steer = np.radians(20)  # [rad] max steering angle / 25

# model parameters
WB = 3.0  # [m] wheel base of vehicle / 3.0
WR = 0.64  # [m] wheel radius / 0.64
FrontWD = 1.5  # [m] front Wheel Dist / 1.5
RearWD = 1.5  # [m] rear Wheel Dist / 1.5
noise_Var = 0.05

rList = []
dList=[]
NUM = []


class States:

    def __init__(self):
        self.x = []
        self.y = []

    def append(self, state):
        self.x.append(state[0])
        self.y.append(state[1])


class State_fourwheel:

    def __init__(self, x=0.0, y=0.0, yaw=0.0, r=0.0, vx=0, vy=0, noiseVar=0.0, ws=0, sa=0, phi=0, vWheel=0):
        self.x = x
        self.y = y
        self.yaw = yaw
        self.vWheel = vWheel
        self.r = r
        self.vx = vx
        self.vy = vy

        self.noiseVar = noiseVar

        self.ws = ws
        self.sa = sa
        self.phi = phi
        
        self.front_x = self.x + ((WB/2) * math.cos(self.yaw))
        self.front_y = self.y + ((WB/2) * math.sin(self.yaw))

    def update(self, delta_in):
        
        self.error = np.random.normal(loc=0, scale=math.sqrt(self.noiseVar))
        
        self.x += self.vx * np.cos(self.yaw)*dt + self.error
        self.y += self.vx * np.sin(self.yaw)*dt + self.error

        # inverse
        self.phi = math.atan2(np.tan(delta_in)*target_speed_dqn/WB*(FrontWD+RearWD), target_speed_dqn)
        self.vWheel = target_speed_dqn/np.cos(self.phi)
        self.ws = np.array([self.vWheel/WR, self.vWheel/WR])  # wheel speeds
        self.sa = np.array([self.phi, -self.phi])  # steer angle

    
        # forward
        self.vx = 0.5*WR*(self.ws[0]*np.cos(self.sa[0])+self.ws[1]*np.cos(self.sa[1]))
        self.w = (self.ws[0]*np.sin(self.sa[0])-self.ws[1] *np.sin(self.sa[1]))*WR/(FrontWD+RearWD)*dt + self.error
        self.yaw += self.w
        #self.yaw = normalize_angle_st(self.yaw)
        
        self.front_x = self.x + ((WB/2) * math.cos(self.yaw))
        self.front_y = self.y + ((WB/2) * math.sin(self.yaw))

def normalize_angle_st(angle):
    """
    Normalize an angle to [-pi, pi].
    :param angle: (float)
    :return: (float) Angle in radian in [-pi, pi]
    """
    while angle > np.pi:
        angle -= 2.0*np.pi

    while angle < -np.pi:
        angle += 2.0*np.pi

    return angle


# =====================path===========================================
ax=[0.00, 19.67, 36.72, 43.71, 47.16, 38.18, 17.54, -4.00, -17.30, -25.99, -39.80, -58.34, -88.04]
ay=[0.00, 7.32, 16.11, 10.22, 4.70, 0.30, -9.70, -23.96, -39.36, -43.33, -29.78, -11.82, 16.14]

timestep = 300

cx, cy, cyaw = cubic_spline_planner.calc_spline_course(ax, ay, ds=0.1)
# =====================path===========================================
### nomalization xx ###
#
#
for i in range(1445,len(cyaw)):
      cyaw[i]=cyaw[i]+np.radians(-360)
#
#
####################
Delta = []
for delt in range(81):
    Delta.append(np.radians(0.5*delt-20))
    
act_len = len(Delta)  # act 개수 = 81


def tran_diff_dis(n_state_front,n_state): 
    #front coor input
    rx_f = [-n_state_front[0] + icx for icx in cx]
    ry_f = [-n_state_front[1] + icy for icy in cy]
    d_front = np.hypot(rx_f, ry_f)
    ind_f = np.argmin(d_front)
    

    reward = -d_front[ind_f]    #front wheel ~ target point
    
    xe=np.cos(n_state_front[2])*rx_f[ind_f]+np.sin(n_state_front[2])*ry_f[ind_f]
    ye=-np.sin(n_state_front[2])*rx_f[ind_f]+np.cos(n_state_front[2])*ry_f[ind_f]
    theta_e=cyaw[ind_f]-n_state_front[2]
    
    n_state_diff = [xe, ye, theta_e]    
    
    #calculate distance 
    rx = [-n_state[0] + icx for icx in cx]
    ry = [-n_state[1] + icy for icy in cy]
    d = np.hypot(rx, ry)
    ind = np.argmin(d)

    distance_c = -d[ind]    #front wheel ~ target point
    
    
    #cal yaw, yaw_diff
    
    yaw_per=[n_state[2],cyaw[ind]-n_state[2]]
    
    return n_state_diff, reward, distance_c,ind,yaw_per


def car_arr_dis(n_state):
    rx = [n_state[0]-cx[-1]]
    ry = [n_state[1]-cy[-1]]
    arr_dis = np.hypot(rx, ry)

    return arr_dis



def RL_step(action, index):

    # 취할 수 있는 행동 리스트
    actions = [Delta[i] for i in range(act_len)]

    # 다음 상태 계산
    delta = actions[action]

    state_dqn.update(delta)
    
    new_state = [state_dqn.x, state_dqn.y, state_dqn.yaw]   #car position
    
    new_state_front = [state_dqn.front_x, state_dqn.front_y, state_dqn.yaw]   #car front position for calculate mdp
    
    n_state_diff, reward, distance_c,arr_ind, yaw_per = tran_diff_dis(new_state_front,new_state)
    # 종료 여부 계산
    done = (index == timestep-1) or (arr_ind==len(cx)-1)

    return new_state, n_state_diff, reward, done, distance_c, yaw_per, delta


# 500 trial
Orientation_trial=[] 
Yaw_trial=[]  
Steer_angle_trial=[] 

for i in range(500):
    # show performance
    Orientation_error=[] #orientation error
    Yaw=[]  #yaw of the UV 
    Steer_angle=[] #Steer angle of the UV 

    Dis=[]  # distance mean

    DT=0
    Time_per=[]
    Timestep=0

    # four wheel model
    # Initialize environment
    State = States()
    state_dqn = State_fourwheel(x=0.0, y=0.0, yaw=0.0, r=0.0, vx=0, vy=0,noiseVar=noise_Var, ws=0, sa=0, phi=0, vWheel=0)
    state = [state_dqn.x, state_dqn.y, state_dqn.yaw]  # start state
    state_diff = [0, 0, 0]
    done=False

    for e in range(timestep):
        
        q = model.predict(np.reshape(state_diff, [1, 3]))  # 신경망이 예측한 행동
        a = np.argmax(q[0])
        new_state, new_state_diff, re, done, distance_c, yaw_per, delta = RL_step(a, e)  
        state_diff = new_state_diff
        state = new_state
        
     # performance save ====================================================================
        Orientation_error.append(abs(yaw_per[1])) #orientation error  
        Yaw.append(yaw_per[0])  #yaw of the UV 
        Steer_angle.append(delta)
        Dis.append(distance_c)
        State.append(state)
        Time_per.append(DT)
        DT+=dt
        Timestep+=1
    # ====================================================================
        if show_animation == True:
                    plt.figure("Path Tracking")
                    plt.plot(cx, cy, "k", label="course")
                    plt.plot(State.x, State.y, "-b", label="trajectory_st")
                    #plt.plot(tx[e], ty[e], "xg", label="target_st")
                    plt.axis("equal")
                    plt.grid(True)
                    plt.xlabel('X[m]')
                    plt.ylabel('Y[m]')
                    plt.pause(0.00001)
        if done:
             break 
    Orientation_trial.append(sum(Orientation_error)/Timestep)
    #print("total distance mean : ",sum(Dis)/Timestep)  
    #plt.plot(cx, cy, "k", label="course")
    #plt.plot(State.x, State.y, "-b", label="trajectory_st")
    #print(i, sum(Orientation_error)/Timestep)


#noise=0.05
if save_orien_date==True:    
    avg_orien = pd.DataFrame([Orientation_trial])
    download_path = r'D:/ysg/MDP-A_average_orientation_error_noiseVar='+str(state_dqn.noiseVar)
    
    # 폴더가 있는지 확인 후 없다면 폴더 생성
    if os.path.isdir(download_path) == False:
        os.mkdir(download_path)
            
    with pd.ExcelWriter('D:/ysg/MDP-A_average_orientation_error_noiseVar='+str(state_dqn.noiseVar)+'/DQN_noiseVar = '+str(state_dqn.noiseVar)+'.xlsx') as writer:
        avg_orien.to_excel(writer, sheet_name='orien')

    




if show_image == True:
    
    #orientation error
    plt.figure("Orientation Error")
    plt.plot(Time_per, Orientation_error, label="orientation error")
    plt.axis("equal")
    plt.xlabel('Time[s]')
    plt.ylabel('Orientation Error')
    plt.title('DRL orientation error')
   
    
    #yaw
    plt.figure("Yaw")
    plt.plot(Time_per, Yaw, label="yaw")
    plt.axis("equal")
    plt.xlabel('Time[s]')
    plt.ylabel('Yaw')
    plt.title('DRL yaw')
    
    
    #steer angle
    plt.figure("steer angle")
    plt.plot(Time_per, Steer_angle, label="steer angle")
    plt.xlabel('Time[s]')
    plt.ylabel('steer angle')
    plt.title('DRL steer angle')
    plt.ylim(-0.8, 0.8)  
    
    #dis 
    plt.figure("Distance Error")
    plt.plot(Time_per, Dis, label="distance")
    plt.axis("equal")
    plt.xlabel('Time[s]')
    plt.ylabel('Distance Error')
    plt.title('distance')
  

    plt.show()
#============================================================================
#plt.xlim([1600,1900])      # X축의 범위: [xmin, xmax]
#plt.ylim([-1, 0.42])     # Y축의 범위: [ymin, ymax]



if save_data_dqn == True:
             
            x_coordinate_dqn = pd.DataFrame([State.x])
            
            y_coordinate_dqn = pd.DataFrame([State.y])
            
            x_ideal_dqn = pd.DataFrame([cx])
            
            y_ideal_dqn = pd.DataFrame([cy])
        

            # 엑셀 파일  덮어 쓰기_stanley
            download_path = r'C:/Users/tmdrj/aipSources/dqn_data_save_speed='+str(round(target_speed_dqn*3.6))+'_noiseVar='+str(state_dqn.noiseVar)

            # 폴더가 있는지 확인 후 없다면 폴더 생성
            if os.path.isdir(download_path) == False:
                os.mkdir(download_path)
                
            with pd.ExcelWriter('C:/Users/tmdrj/aipSources/dqn_data_save_speed='+str(round(target_speed_dqn*3.6))+'_noiseVar='+str(state_dqn.noiseVar)+'/DQN_noiseVar = '+str(state_dqn.noiseVar)+'.xlsx') as writer:
                x_coordinate_dqn.to_excel(writer, sheet_name='x_coordinate')
                y_coordinate_dqn.to_excel(writer, sheet_name='y_coordinate')
                x_ideal_dqn.to_excel(writer, sheet_name='x_ideal')
                y_ideal_dqn.to_excel(writer, sheet_name='y_ideal')
 
if save_per_dqn==True: # noise=0
            #=============================================================================
            #yaw, orientation, steer angle save
                            
                        Yaw_change_amount = pd.DataFrame([Yaw])
                            
                        orientation_change_amount = pd.DataFrame([Orientation_error])
                            
                        steer_change_amount = pd.DataFrame([Steer_angle])
                            
                        Time_per_change= pd.DataFrame([Time_per])

                        # 엑셀 파일  덮어 쓰기_stanley
                        download_path = r'C:/Users/tmdrj/aipSources/PTAs_yaw_performance_save_var=0'

                        # 폴더가 있는지 확인 후 없다면 폴더 생성
                        if os.path.isdir(download_path) == False:
                            os.mkdir(download_path)
                                
                        with pd.ExcelWriter('C:/Users/tmdrj/aipSources/PTAs_yaw_performance_save_var=0/DQN-A-PER_noiseVar = '+str(state_dqn.noiseVar)+'.xlsx') as writer:
                                Yaw_change_amount.to_excel(writer, sheet_name='YAW')
                                orientation_change_amount.to_excel(writer, sheet_name='Orientation')
                                steer_change_amount.to_excel(writer, sheet_name='steer')
                                Time_per_change.to_excel(writer, sheet_name='time')