# -*- coding: utf-8 -*-
"""
Created on Wed Apr  5 08:20:09 2023

@author: tmdrj
"""


# -*- coding: utf-8 -*-
 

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
import os
sys.path.append(str(pathlib.Path(__file__).parent.parent.parent))
import cubic_spline_planner
#C:\Users\tmdrj\aipSources\four_wheel_save_data\last
model=load_model("C:/Users/tmdrj/aipSources/four_wheel_save_data/tracking_DQN_fourwheel_230412_last_try_ep_0_200.h5")
#True False
show_animation=True
save_image=True
# 하이퍼 매개변수 설정
rho=0.99# 학습률
lamda=0.99 # 할인율
eps=0.00001
eps_decay=0.999 
batch_siz=128
n_episode=100
dt=0.1
Vel=50/3.6 # m/s

max_steer = np.radians(20)  # [rad] max steering angle / 25

#model parameters
WB = 3.0  # [m] wheel base of vehicle / 3.0
WR = 0.64 # [m] wheel radius / 0.64
FrontWD = 1.5 # [m] front Wheel Dist / 1.5
RearWD = 1.5 # [m] rear Wheel Dist / 1.5
noise_Var = 0
radi=3
 
rList=[]
NUM=[]


class States:

    def __init__(self):
        self.x = []
        self.y = []
        
    def append(self, state):
        self.x.append(state[0])
        self.y.append(state[1])
        
class State_fourwheel:
    
    
    def __init__(self, x=0.0, y=0.0, yaw=0.0, r=0.0,vx=0,vy=0,noiseVar=0.0,ws=0,sa=0,phi=0,vWheel=0,delta_stack=0):
        self.x = x
        self.y = y
        self.yaw = yaw
        self.vWheel=vWheel
        self.delta_stack=delta_stack
        self.r = r
        self.vx = vx
        self.vy = vy
        
        self.noiseVar=noiseVar
  
        self.ws = ws
        self.sa = sa
        self.phi = phi
    
    def update(self, delta_in):
        
        
        #self.delta_stack+=delta_in
        #self.delta_stack = np.clip(self.delta_stack, -max_steer, max_steer)
        self.x += self.vx * np.cos(self.yaw)
        self.y += self.vx * np.sin(self.yaw)
        
        #inverse
        self.phi = math.atan2(np.tan(delta_in)*Vel/WB*(FrontWD+RearWD),Vel)
        self.vWheel = Vel/np.cos(self.phi)
        self.ws = np.array([self.vWheel/WR,self.vWheel/WR]) #wheel speeds
        self.sa = np.array([self.phi,-self.phi]) #steer angle
        
        #noise
        self.error=np.random.normal(loc=0,scale=math.sqrt(self.noiseVar))
        
        #forward
        self.vx = 0.5*WR*(self.ws[0]*np.cos(self.sa[0])+self.ws[1]*np.cos(self.sa[1]))*dt+ self.error *dt
        self.w=(self.ws[0]*np.sin(self.sa[0])-self.ws[1]*np.sin(self.sa[1]))*WR/(FrontWD+RearWD)*dt + self.error *dt
        self.yaw += self.w 
        self.yaw = normalize_angle_st(self.yaw)
 
        
def normalize_angle_st(angle):
    """
    Normalize an angle to [-pi, pi].
    :param angle: (float)
    :return: (float) Angle in radian in [-pi, pi]
    """
    while angle > np.pi:
        angle -= 2.0 * np.pi

    while angle < -np.pi:
        angle += 2.0 * np.pi

    return angle

#=====================path===========================================        
ax=[0.0, 20.0, 50.0, 80.0, 100.0]
ay=[3.0, 10.0, -30.0, 40.0, -30.0]

cx, cy, cyaw, = cubic_spline_planner.calc_spline_course(
    ax, ay, ds=0.1)
timestep=200 #
#=====================path===========================================        

Delta=[]
for delt in range(501):
    Delta.append(np.radians(2/25*delt-20))
act_len=len(Delta) # act 개수

def car_arr_dis(n_state):
    rx = [n_state[0] - cx[-1]]
    ry = [n_state[1] - cy[-1]]
    arr_dis = np.hypot(rx, ry)
    
    return arr_dis
# find inside points 
def get_points_inside(path_x, path_y, center_x, center_y, radius):
    points_inside_x = [x for x, y in zip(path_x, path_y) if math.sqrt((x - center_x)**2 + (y - center_y)**2) < radius]
    points_inside_y = [y for x, y in zip(path_x, path_y) if math.sqrt((x - center_x)**2 + (y - center_y)**2) < radius]
    return points_inside_x, points_inside_y
 
def tran_diff_dis(n_state):
    rx = [n_state[0] - icx for icx in cx]
    ry = [n_state[1] - icy for icy in cy]
    d = np.hypot(rx, ry)
    ind = np.argmin(d)
    reward = -d[ind]
    n_state_diff = [rx[ind], ry[ind], n_state[2]]
    return n_state_diff, reward

def tran_diff(n_state): # agent의 위치 좌표를 경로와 agent의 거리차로 변환.  
    
    points_inside_x, points_inside_y = get_points_inside(cx, cy, n_state[0], n_state[1], radi)
    dx = [n_state[0] - icx for icx in points_inside_x]
    dy = [n_state[1] - icy for icy in points_inside_y]
    distance_group = np.hypot(dx, dy)
    
    #레이더 안에 점이 없을 경우 -> 가장 가까운 점까지의 차를 state로 지정.
    if len(distance_group)==0:
        rx = [n_state[0] - icx for icx in cx]
        ry = [n_state[1] - icy for icy in cy]
        d = np.hypot(rx, ry)
        ind = np.argmin(d)
        reward=-2*radi
        n_state_diff=[rx[ind],ry[ind],n_state[2]]
    else :    
        ind = np.argmin(distance_group)
        reward = - distance_group[ind]    
        n_state_diff=[dx[ind],dy[ind],n_state[2]]
    
    return n_state_diff,reward

def RL_step(action,index):
     
    # 취할 수 있는 행동 리스트
    actions = [Delta[i] for i in range(act_len)]
    
    # 다음 상태 계산
    delta = actions[action]
    
    state_dqn.update(delta)
    new_state=[state_dqn.x,state_dqn.y,state_dqn.yaw]
    n_state_diff,reward=tran_diff(new_state)
    
    # 종료 여부 계산
    done = (index == timestep-1) or car_arr_dis(new_state)<=0.8
    
    return new_state,n_state_diff, reward, done

State=States()

#four wheel model
state_dqn=State_fourwheel(x=0.0, y=3.0, yaw=0.0, r=0.0,vx=0,vy=0,noiseVar=noise_Var,ws=0,sa=0,phi=0,vWheel=0,delta_stack=0)

#Initialize environment
state_dqn=State_fourwheel(x=0.0, y=3.0, yaw=0.0, r=0.0,vx=0,vy=0,noiseVar=noise_Var,ws=0,sa=0,phi=0,vWheel=0,delta_stack=0)
state = [state_dqn.x,state_dqn.y,state_dqn.yaw] #start state
state_diff=[0,0,0]
total_reward = 0
State.x=[]
State.y=[]
k=0 
done=False
time_step=0
for e in range(timestep):#time step
        
        q=model.predict(np.reshape(state_diff,[1,3]))# 신경망이 예측한 행동
        a=np.argmax(q[0])
       
        new_state,new_state_diff,re,done=RL_step(a,e)
        
        state_diff=new_state_diff
        state=new_state
        total_reward+=re
        time_step+=1
#============================================================================
        State.append(state)
        if show_animation==True:
            plt.cla() 
            plt.plot(cx, cy,"k", label="course")
            plt.plot(State.x, State.y, "-b", label="trajectory_st")
            #plt.plot(tx[e], ty[e], "xg", label="target_st")
            plt.axis("equal")
            plt.grid(True)
            plt.xlabel('X-coordinate')
            plt.ylabel('Y-coordinate')
            plt.pause(0.00001)
        if done==True : 
            break
print(total_reward/time_step)
#============================================================================            
