# -*- coding: utf-8 -*-
"""
Created on Mon Feb 13 14:44:37 2023

@author: tmdrj
"""
import numpy as np
import random
import matplotlib.pyplot as plt
from collections import deque
from tensorflow.keras.models import Sequential 
from tensorflow.keras.models import load_model 
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
import numpy as np 
import math
import sys
import pathlib
from tensorflow.keras.models import Sequential 
from tensorflow.keras.models import load_model 
sys.path.append(str(pathlib.Path(__file__).parent.parent.parent))
import cubic_spline_planner
import gym 
import time
# 신경망 블러옴

 
model = load_model("C:/Users/tmdrj/aipSources/four_wheel_save_data/path_tracking_four_wheel_by_DQN_230404_retry01_ep_600_800.h5")


#True False
show_animation=True
dt=0.1
R=[50/3.6, 50/3.6, 50/3.6, 50/3.6, 50/3.6, 50/3.6, 50/3.6, 50/3.6, 50/3.6, 50/3.6, 50/3.6]#길이
act_len=len(R)
max_steer = np.radians(20)  # [rad] max steering angle / 25

#model parameters
WB = 3.0  # [m] wheel base of vehicle / 3.0
WR = 0.64 # [m] wheel radius / 0.64
FrontWD = 1.5 # [m] front Wheel Dist / 1.5
RearWD = 1.5 # [m] rear Wheel Dist / 1.5
noise_Var = 0
delta_stack=0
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
    
    def update(self, r, delta_in):
        
        
        #self.delta_stack+=delta_in
        #self.delta_stack = np.clip(self.delta_stack, -max_steer, max_steer)
        self.x += self.vx * np.cos(self.yaw)
        self.y += self.vx * np.sin(self.yaw)
        
        #inverse
        self.phi = math.atan2(np.tan(delta_in)*r/WB*(FrontWD+RearWD),r)
        self.vWheel = r/np.cos(self.phi)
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

#path
from scipy import interpolate
import numpy as np

# original path
x = cx
y = cy
# resample path at uniform distance
resampled_path = []
resampled_distance = []
total_distance = 0
for i in range(1, len(x)):
    dist = np.sqrt((x[i] - x[i-1])**2 + (y[i] - y[i-1])**2)
    total_distance += dist
    resampled_distance.append(total_distance)
resampled_distance = np.array(resampled_distance)
num_points = 166 # 수정된 값
uniform_distance = total_distance / (num_points - 1)
for i in range(num_points):
    d = i * uniform_distance
    idx = np.searchsorted(resampled_distance, d)
    if idx == 0:
        resampled_path.append([x[0], y[0]])
    elif idx == len(x):
        resampled_path.append([x[-1], y[-1]])
    else:
        t = (d - resampled_distance[idx-1]) / (resampled_distance[idx] - resampled_distance[idx-1])
        xi = x[idx-1] + t * (x[idx] - x[idx-1])
        yi = y[idx-1] + t * (y[idx] - y[idx-1])
        resampled_path.append([xi, yi])
resampled_path = np.array(resampled_path)

# interpolate path
tck, u = interpolate.splprep(resampled_path.T, s=0)
xi, yi = interpolate.splev(np.linspace(0, 1, num_points), tck)
tx=xi
ty=yi
timestep=len(tx)
#=====================path===========================================        
    
rList=[]
NUM=[]

Delta=[]
for q in range(11):
    Delta.append(np.radians(4*q-20))

def tran_diff(state,Index): # agent의 위치 좌표를 경로와 agent의 거리차로 변환.  
    if Index >= timestep:
        Index=timestep-1
        
    #close point and distance calculate
    dx = state[0] - tx[Index]
    dy = state[1] - ty[Index]
    
    state_diff=[dx,dy,state[2]]
    
    return state_diff

def RL_step(state,state_diff, action, index):
     
    # 취할 수 있는 행동 리스트
    actions = [(Delta[i], R[i]) for i in range(act_len)]
    
    # 다음 상태 계산
    d, r = actions[action]
    
    state_dqn.update(r,d)
    new_state=[state_dqn.x,state_dqn.y,state_dqn.yaw]
    n_state_diff=tran_diff(new_state,index+1)
     
    Distance = np.hypot(n_state_diff[0], n_state_diff[1])
    reward = -Distance  
    
    # 종료 여부 계산
    done = (index == timestep-1)
    
    return new_state,n_state_diff, reward, done

State=States()

#four wheel model
state_dqn=State_fourwheel(x=0.0, y=3.0, yaw=0.0, r=0.0,vx=0,vy=0,noiseVar=noise_Var,ws=0,sa=0,phi=0,vWheel=0,delta_stack=0)
state = [state_dqn.x,state_dqn.y,state_dqn.yaw] #start state
state_diff=[0,0,0]
total_reward = 0
State.x=[]
State.y=[]
k=0 
NUM.append(i)
done=False
# target_net_update  

for e in range(timestep):#time step
        
        q=model.predict(np.reshape(state_diff,[1,3]))# 신경망이 예측한 행동
        a=np.argmax(q[0])
       
        new_state,new_state_diff,re,done=RL_step(state,state_diff,a,e)
      
        state_diff=new_state_diff
        state=new_state
        total_reward+=re
        if e==timestep-1:
            print("에피소드의 reward mean:", total_reward/timestep)
            
    
#============================================================================
        State.append(state)
        if show_animation==True:
            plt.cla() 
            plt.plot(tx, ty,"k", label="course")
            plt.plot(State.x, State.y, "-b", label="trajectory_st")
            plt.plot(tx[e], ty[e], "xg", label="target_st")
            plt.axis("equal")
            plt.grid(True)
            plt.xlabel('X-coordinate')
            plt.ylabel('Y-coordinate')
    
            plt.pause(0.00001)    
