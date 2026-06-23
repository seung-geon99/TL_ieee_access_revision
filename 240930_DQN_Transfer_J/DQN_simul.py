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

#s2가중치
#model=load_model("C:/Users/tmdrj/aipSources/h-dqn_bicycle_save_data/240625/seoul1_seoul2_x_240612_new_rho=0.1t_net=100_re=-d_noise=0.0steering_ep=830.h5")
#model=load_model("C:/Users/tmdrj/aipSources/h-dqn_bicycle_save_data/240923/seoul2_seoul1_q_net_240717_new_rho=0.02t_net=50_re=-d_noise=0.0steering_ep=890.h5")

model=load_model("D:/ysg/240930_DQN_Transfer_J_result/DQN_seoul_a_240930/weight/DQN_seoul_a_240930_rho=0.1t_net=100ep=847.h5")
#mdp_a_
#True
show_animation=True
show_image=False
save_data_dqn = False
save_per_dqn=False

save_orien_date=False

# 하이퍼 매개변수 설정
dt = 0.1
target_vel = 80/3.6  

max_steer = np.radians(40)  # [rad] max steering angle / 25

# model parameters
WB = 3.0  # [m] wheel base of vehicle / 3.0
WR = 0.64  # [m] wheel radius / 0.64
FrontWD = 1.5  # [m] front Wheel Dist / 1.5
RearWD = 1.5  # [m] rear Wheel Dist / 1.5
noise_Var = 0.0
Kp=0.2
ki=0.1
kd=0.1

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


class kinematic_bicycle_model:

    def __init__(self, x=0.0, y=0.0, yaw=0.0, v=0.0, noiseVar=0.0, w=0):
        self.x = x
        self.y = y
        
        self.yaw = yaw
        
        self.w=w
        
        self.v = v
        
        self.front_x = self.x + ((WB/2) * math.cos(self.yaw))
        self.front_y = self.y + ((WB/2) * math.sin(self.yaw)) 
        
        self.noiseVar = noiseVar
        
    def update(self,accel, delta):
        
        delta = np.clip(delta, -max_steer, max_steer)
        beta = 0
        
        self.v = limit_to_range(self.v + accel * dt, 10/3.6, target_vel)
        
        self.error = np.random.normal(loc=0, scale=math.sqrt(self.noiseVar))
        self.error1 = np.random.normal(loc=0, scale=math.sqrt(self.noiseVar/10))
        
        
        self.x += self.v * math.cos(self.yaw+beta) * dt + self.error
        self.y += self.v * math.sin(self.yaw+beta) * dt + self.error
        self.w=self.v / WB * math.tan(delta)*np.cos(beta) * dt + self.error1
        
        self.yaw += self.w

        self.yaw = normalize_angle_st(self.yaw)
        
        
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


def limit_to_range(value, min_value, max_value):
    if value < min_value:
        return min_value
    elif value > max_value:
        return max_value
    return value


def pid_control(kp, ki, kd, target, current, last_error, integral, dt):
    # Calculate error
    error = target - current
    
    d_error = (error - last_error) / dt
    
    # Calculate P
    p_term = kp * error
        
    # Calculate I
    integral += ki * error * dt
    
    # Calculate D
    d_term = kd * d_error
    
    pid_output = p_term + integral + d_term
    
    return pid_output, error, integral

def accel_cut(aai):
    ai=0
    if aai>=3:
        ai=3
    else:
        ai=aai
    return ai

# =====================path===========================================


timestep = 1500

#hknu-1
x = [0.0, 36.40, 46.42, 15.65, -6.80, -22.83, -21.30, -10.87]
y = [0.0, 15.99, 3.94, -15.00, -32.12, -52.13, -70.80, -88.77]

# 좌표를 왼쪽으로 90도 회전
ax = [-y_val for y_val in y]
ay = x

#seoul2
ax = [0.00, 14.55, 25.04, 30.96, 32.33, 31.51, 26.52, 26.65, 31.86, 38.11, 43.32, 47.85, 53.00, 57.60, 62.49, 69.55, 73.66, 74.46, 71.64, 63.67, 54.57, 49.91, 48.92, 48.42]
ay = [0.00, -1.23, -0.76, 2.24, 7.38, 14.73, 26.13, 32.78, 37.80, 38.08, 32.60, 30.69, 29.09, 23.87, 18.48, 19.18, 22.17, 28.04, 33.82, 43.44, 50.72, 58.83, 66.41, 73.09]


# 좌표를 오른쪽으로 45도 회전.
coordinates = np.array([ax, ay])
angle_degrees = 45
angle_radians = np.radians(angle_degrees)

# Define the rotation matrix for 45 degrees rotation to the right (clockwise)
rotation_matrix = np.array([[np.cos(angle_radians), np.sin(angle_radians)],
                            [-np.sin(angle_radians), np.cos(angle_radians)]])

# Apply the rotation matrix to the coordinates
rotated_coordinates = np.dot(rotation_matrix, coordinates)

# Extract the rotated coordinates
ax, ay = rotated_coordinates

#hknu-2
x = [0.00, -4.95, -7.70, -6.40, 0.71, 8.45, 15.66, 25.95, 32.69, 33.32, 27.94, 19.59, 13.63, 8.11, 7.98, 12.16, 21.38, 39.64]
y = [0.00, 3.58, 7.51, 11.94, 20.23, 30.51, 30.94, 22.89, 15.75, 10.13, 2.15, -10.26, -18.48, -32.54, -39.73, -50.39, -64.11, -79.93]

# 좌표를 왼쪽으로 90도 회전
ax = [-y_val for y_val in y]
ay = x

#seoul-1
ax = [0.00, 6.72, 14.18, 19.61, 25.03, 27.61, 34.01, 39.61, 41.57, 39.41, 39.65, 50.96, 61.84, 65.82, 70.00, 74.24, 78.42, 83.33, 83.69, 78.75, 79.99, 79.70]
ay = [0.00, -1.42, -0.41, 5.28, 10.97, 20.46, 25.06, 22.89, 17.73, 12.67, 7.27, -4.06, -12.32, -22.41, -27.01, -28.07, -26.71, -23.05, -17.29, -7.81, 7.59, 27.18]

cx, cy, cyaw  = cubic_spline_planner.calc_spline_course(ax, ay, ds=0.1)
### nomalization xx ##
#
#
#for i in range(1445,len(cyaw)):
#     cyaw[i]=cyaw[i]+np.radians(-360)

#
#
####################
# =====================path===========================================

Delta = []
for delt in range(81):
    Delta.append(np.radians(delt-40))
    
act_len = len(Delta)  # act 개수 = 81


def tran_diff_dis(state_main): 
    #calculate distance 
    rx = np.array(cx)-state_main.front_x
    ry = np.array(cy)-state_main.front_y
    
    d_front = np.hypot(rx, ry)
    ind_f = np.argmin(d_front)
    
    xe=np.cos(state_main.yaw)*rx[ind_f]+np.sin(state_main.yaw)*ry[ind_f]
    ye=-np.sin(state_main.yaw)*rx[ind_f]+np.cos(state_main.yaw)*ry[ind_f]
    theta_e=normalize_angle_st(cyaw[ind_f]-state_main.yaw)
    
    n_state_diff = [xe, ye, theta_e, state_main.w, state_main.v/target_vel]    
    
    rx = np.array(cx)-state_main.x
    ry = np.array(cy)-state_main.y
    
    d = np.hypot(rx, ry)
    ind = np.argmin(d)
    
    theta_error=normalize_angle_st(cyaw[ind]-state_main.yaw)
    distance_c = -d[ind]    #front wheel ~ target point
    reward= -d[ind]
    
    return n_state_diff, reward, distance_c,ind, theta_error


def car_arr_dis(n_state):
    rx = [n_state[0]-cx[-1]]
    ry = [n_state[1]-cy[-1]]
    arr_dis = np.hypot(rx, ry)

    return arr_dis



def RL_step(action, index, error, integral):

    # 취할 수 있는 행동 리스트
    actions = [Delta[i] for i in range(act_len)]

    # 다음 상태 계산
    delta = actions[action]
    
    ai, error_, integral_ = pid_control(Kp, ki, kd,  target_vel, state_dqn.v, error, integral, dt)
    
    ai=accel_cut(ai)
    
    state_dqn.update(ai, delta)
    
    new_state = [state_dqn.x, state_dqn.y, state_dqn.yaw]   #car position
    
    new_state_front = [state_dqn.front_x, state_dqn.front_y, state_dqn.yaw]   #car front position for calculate mdp
    
    n_state_diff, reward, distance_c,arr_ind, yaw_per = tran_diff_dis(state_dqn)
    # 종료 여부 계산
    done = (index == timestep-1) or (arr_ind==len(cx)-1)

    return new_state, n_state_diff, reward, done, distance_c, yaw_per, delta, error_, integral_


# 500 trial
Orientation_trial=[] 
Yaw_trial=[]  
Steer_angle_trial=[] 

for i in range(1):
    # show performance
    Orientation_error=[] #orientation error
    Yaw=[]  #yaw of the UV 
    Steer_angle=[] #Steer angle of the UV 
    Dis=[]  # distance mean
    DT=0
    Time_per=[]
    Timestep=0
    Vel=[]
    
    # four wheel model
    # Initialize environment
    State = States()
    state_dqn = kinematic_bicycle_model(x=0.0, y=0.0, yaw=cyaw[0], v=10/3.6, noiseVar=noise_Var)
    state = [state_dqn.x, state_dqn.y, state_dqn.yaw]  # start state
    state_diff,_,__,___,____ = tran_diff_dis(state_dqn)
    done=False
    error=0
    integral=0
    for e in range(timestep):
        
        q = model.predict(np.reshape(state_diff, [1, 5]))  # 신경망이 예측한 행동
        a = np.argmax(q[0])
        new_state, new_state_diff, re, done, distance_c, yaw_per, delta, error, integral = RL_step(a, e, error, integral)  
        state_diff = new_state_diff
        state = new_state
        
     # performance save ====================================================================
     ##
     ## abs -> avg cal / abs x -> orien cal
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
         
    Timestep-=1 
    
   
    for _ in range(1):
        Dis.pop()
    
    for _ in range(1):
        Time_per.pop()
        
    Orientation_trial.append(sum(Orientation_error)/Timestep)
    print("total distance mean : ",sum(Dis)/Timestep) 
    print("total orientation mean : ",sum(Orientation_error)/Timestep)
    print("max distance : ",min(Dis)) 
    #plt.plot(cx, cy, "k", label="course")
    #plt.plot(State.x, State.y, "-b", label="trajectory_st")
    


#============================================================================
#plt.xlim([1600,1900])      # X축의 범위: [xmin, xmax]
#plt.ylim([-1, 0.42])     # Y축의 범위: [ymin, ymax]


if save_data_dqn == True:
             
            x_coordinate_dqn = pd.DataFrame([State.x])
            
            y_coordinate_dqn = pd.DataFrame([State.y])
            
            x_ideal_dqn = pd.DataFrame([cx])
            
            y_ideal_dqn = pd.DataFrame([cy])
        
            lateral_error = pd.DataFrame([Dis])
            
            orientation_change_amount = pd.DataFrame([Orientation_error])
                
            steer_change_amount = pd.DataFrame([Steer_angle])
                
            Time_per_change= pd.DataFrame([Time_per])
            
            vel_change_amount = pd.DataFrame([Vel])

            # 엑셀 파일  덮어 쓰기_stanley
            download_path = r'D:/ysg/240930_DQN_Transfer_J_result/DQN_seoul_a_b_q_240930/dqn_v1_data_save_var='+str(state_dqn.noiseVar)

            # 폴더가 있는지 확인 후 없다면 폴더 생성
            if os.path.isdir(download_path) == False:
                os.mkdir(download_path)
                
            with pd.ExcelWriter('D:/ysg/240930_DQN_Transfer_J_result/DQN_seoul_a_b_q_240930/dqn_v1_data_save_var='+str(state_dqn.noiseVar)+'/DQN_vw_mdp_max_steer = '+str(round(np.degrees(max_steer)))+'.xlsx') as writer:
                x_coordinate_dqn.to_excel(writer, sheet_name='x_coordinate')
                y_coordinate_dqn.to_excel(writer, sheet_name='y_coordinate')
                x_ideal_dqn.to_excel(writer, sheet_name='x_ideal')
                y_ideal_dqn.to_excel(writer, sheet_name='y_ideal')
                lateral_error.to_excel(writer, sheet_name='Lateral_error')
                orientation_change_amount.to_excel(writer, sheet_name='Orientation')
                steer_change_amount.to_excel(writer, sheet_name='steer')
                Time_per_change.to_excel(writer, sheet_name='time')
                vel_change_amount.to_excel(writer, sheet_name='vel')
 
