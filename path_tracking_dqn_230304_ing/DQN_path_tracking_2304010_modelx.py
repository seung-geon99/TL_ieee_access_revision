# -*- coding: utf-8 -*-
"""
Created on Mon Apr 10 09:42:50 2023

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

#True False
show_animation=True
save_image=True
# 하이퍼 매개변수 설정
rho=0.99# 학습률
lamda=0.99 # 할인율
eps=0.0001
eps_decay=0.999 
batch_siz=128
n_episode=200
dt=0.1
Vel=50/3.6 # m/s
act_del=0#초기 방향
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
model=load_model("C:/Users/tmdrj/aipSources/four_wheel_save_data/tracking_DQN_nomodel_2304010_try__ac240_ep_000_200.h5")

class States:

    def __init__(self):
        self.x = []
        self.y = []
        
    def append(self, state):
        self.x.append(state[0])
        self.y.append(state[1])
 
        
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
for delt in range(241):
    Delta.append(np.radians(1/6*delt-20))
act_len=len(Delta) # act 개수

# find inside points 
def get_points_inside(path_x, path_y, center_x, center_y, radius):
    points_inside_x = [x for x, y in zip(path_x, path_y) if math.sqrt((x - center_x)**2 + (y - center_y)**2) < radius]
    points_inside_y = [y for x, y in zip(path_x, path_y) if math.sqrt((x - center_x)**2 + (y - center_y)**2) < radius]
    return points_inside_x, points_inside_y
 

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

def RL_step(state,action,index):
     
    # 취할 수 있는 행동 리스트
    actions = [Delta[i] for i in range(act_len)]
    
    # 다음 상태 계산
    delta = actions[action] #조향각  
    act_del=state[2] # 현재 방향
    act_del+=delta # 현재 방향에 조향각 증감
    act_del=normalize_angle_st(act_del)
    new_state=[state[0]+Vel*0.1*np.cos(act_del),state[1]+Vel*0.1*np.sin(act_del),act_del]#[위치, 방향] 으로 새로운 상태 업데이트
    n_state_diff,reward=tran_diff(new_state) # 새로운 상태로 부터 경로차 업데이트
    
    # 종료 여부 계산
    done = (index == timestep-1)
    
    return new_state,n_state_diff, reward, done

  
# 신경망을 설계해주는 함수
def deep_network():

    mlp=Sequential()
    mlp.add(Dense(128,input_dim=3,activation='relu'))
    mlp.add(Dense(512,activation='relu'))
    mlp.add(Dense(act_len,activation='linear'))
    mlp.compile(loss='mse',optimizer='Adam')
    return mlp


# DON
def model_learning():
    #Sample minibatch from replay memory
    mini_batch=np.asarray(random.sample(D,batch_siz),dtype=object)
    
    state_diff=np.asarray([mini_batch[i,0] for i in range(batch_siz)])
    action=mini_batch[:,1]
    reward=mini_batch[:,2]
    state1_diff=np.asarray([mini_batch[i,3] for i in range(batch_siz)])
    done=mini_batch[:,4]  
        
    target=model.predict(state_diff)
    target1=model_target.predict(state1_diff) 
    
    for i in range(batch_siz):
        if done[i]:
                target[i][action[i]]=reward[i] 
        else:
            target[i][action[i]]+=rho*((reward[i]+lamda*np.amax(target1[i]))-target[i][action[i]])
    
    model.fit(state_diff,target,batch_size=batch_siz,epochs=1, verbose=0)
    
#model=deep_network()  # 학습 네트워크 모델 생성
model_target=deep_network()
 

#target network 새로 생성 해야 함.
D=deque(maxlen=3000)# 리플레이 메모리 초기화
scores=[]
State=States()

#four wheel model

for i in range(200,200+n_episode):
    
    #Initialize environment
    state = [0,3,0] #start state
    state_diff=[0,0,0]
    total_reward = 0
    State.x=[]
    State.y=[]
    k=0 
    NUM.append(i+1)
    done=False
    # target_net_update  
    model_target.set_weights(model.get_weights())    
    for e in range(timestep):#time step
        r=np.random.random()
        eps=max(0.0001, eps*eps_decay) # 엡시론을 조금씩 줄여나감
        if(r<eps):
            a=np.random.randint(0,act_len)# 랜덤 정책
        
        else:
            q=model.predict(np.reshape(state_diff,[1,3]))# 신경망이 예측한 행동
            a=np.argmax(q[0])
       
        new_state,new_state_diff,re,done=RL_step(state,a,e)
        #store the sample in replay memory
        D.append((state_diff,a,re,new_state_diff,done))
        if len(D)>batch_siz:
             
            model_learning()
            
        state_diff=new_state_diff
        state=new_state
        total_reward+=re
        if e==timestep-1:
            print(i,"번째 에피소드의 점수:", total_reward)
            scores.append(total_reward)
            break
    
#============================================================================
        State.append(state)
    if show_animation==True:
            plt.cla() 
            plt.plot(cx, cy,"k", label="course")
            plt.plot(State.x, State.y, "-b", label="trajectory_st")
            plt.axis("equal")
            plt.grid(True)
            plt.xlabel('X-coordinate')
            plt.ylabel('Y-coordinate')
            filename = 'episode_graph_{}.png'.format(str(i))
            if save_image == True : 
            # 저장 경로 설정
                save_dir = r'C:\Users\tmdrj\aipSources\tracking_DQN_image_nomodel\230410_try_ac240'
                
                # 경로가 존재하지 않는 경우 경로 생성
                if not os.path.exists(save_dir):
                    os.makedirs(save_dir)
                
                # 그래프를 파일로 저장
                plt.savefig(os.path.join(save_dir, filename))
            plt.pause(0.00001)
#============================================================================            
    rList.append(total_reward/timestep)    
    # 신경망 저장
model.save("C:/Users/tmdrj/aipSources/four_wheel_save_data/tracking_DQN_nomodel_2304010_try__ac240_ep_200_400.h5")


import matplotlib.pyplot as plt

plt.plot(NUM,rList)
plt.title('DQN scores for path_tracking')
plt.ylabel('total reward')
plt.xlabel('Episode')
plt.grid()
plt.show()
