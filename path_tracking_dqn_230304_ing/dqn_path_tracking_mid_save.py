# -*- coding: utf-8 -*-
"""
Created on Fri Mar 24 18:07:03 2023

@author: tmdrj
"""

# -*- coding: utf-8 -*-
"""
Created on Mon Feb 13 10:00:40 2023

@author: tmdrj
"""
"""
1. 에이전트랑 경로를 묶어서 환경으로 설정.
2. actuator은 four wheel model, action은 우선 r 은 한 개로 설정, 
3. 자동차 최대 steer angle을 찾아보기.
4. state의 위치는 센서로 안다고 가정.

"""
import numpy as np
import random
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
from collections import deque
import math
import sys
import pathlib
sys.path.append(str(pathlib.Path(__file__).parent.parent.parent))
import cubic_spline_planner
import time
import os

  

#True False
show_animation=True
# 하이퍼 매개변수 설정
rho=0.95# 학습률
lamda=0.99 # 할인율
eps=0.1
eps_decay=0.999 
batch_siz=64
n_episode=70
R=[1.7,1.7,1.7,1.7,1.7,1.7,1.7,1.7,
   0.4,0.4,0.4,0.4,0.4,0.4,0.4,0.4,
   1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,]#길이

 
 
class States:

    def __init__(self):
        self.x = []
        self.y = []
        
    def append(self, state):
        self.x.append(state[0])
        self.y.append(state[1])
        
 
        
        
ax=[0.0, 20.0, 50.0, 80.0, 100.0]
ay=[3.0, 10.0, -30.0, 40.0, -30.0]

cx, cy, _, = cubic_spline_planner.calc_spline_course(
    ax, ay, ds=0.1)

timestep=round(len(cx)/12)

#path
tx=[]
ty=[]

for k in range(timestep):
    k1=k*12
    tx.append(cx[k1])
    ty.append(cy[k1])

#
xd=[ ]
yd=[ ]
for i in range(24):
    xd.append(round(np.cos(np.pi*i/4),2))
    yd.append(round(np.sin(np.pi*i/4),2))

rList=[]
NUM=[]

 
    
def tran_diff(state,Index): # agent의 위치 좌표를 경로와 agent의 거리차로 변환.  
    if Index >= timestep:
        Index=timestep-1
        
    #close point and distance calculate
    dx = state[0] - tx[Index]
    dy = state[1] - ty[Index]
    state_diff=[dx,dy]
    
    return state_diff

 

def RL_step(state,state_diff, action, index):
     
    # 취할 수 있는 행동 리스트
    actions = [(xd[i], yd[i], R[i]) for i in range(24)]
    
    # 다음 상태 계산
    x, y, r = actions[action]
    
    new_state = [state[0]+x*r, state[1]+y*r]
    
    n_state_diff=tran_diff(new_state,index+1)
    # 현재 좌표 계산
     
    Distance = np.hypot(n_state_diff[0], n_state_diff[1])
    reward = -Distance  # 적절한 보상 함수로 변경 가능
    
    # 종료 여부 계산
    done = (index == timestep-1)
    
    return new_state,n_state_diff, reward, done

  
# 신경망을 설계해주는 함수
def deep_network():

    mlp=Sequential()
    mlp.add(Dense(32,input_dim=2,activation='relu'))
    mlp.add(Dense(96,activation='relu'))
    mlp.add(Dense(96,activation='relu'))
    mlp.add(Dense(24,activation='linear'))
    mlp.compile(loss='mse',optimizer='Adam')
    return mlp


# DON
def model_learning(kk):
    #Sample minibatch from replay memory
    mini_batch=np.asarray(random.sample(D,batch_siz),dtype=object)
    
    state_diff=np.asarray([mini_batch[i,0] for i in range(batch_siz)])
    action=mini_batch[:,1]
    reward=mini_batch[:,2]
    state1_diff=np.asarray([mini_batch[i,3] for i in range(batch_siz)])
    done=mini_batch[:,4]
    
   
    target=model.predict(state_diff)
    target1=model.predict(state1_diff)  
    
    for i in range(batch_siz):
        if done[i]:
                target[i][action[i]]=reward[i] 
        else:
            target[i][action[i]]+=rho*((reward[i]+lamda*np.amax(target1[i]))-target[i][action[i]])
    
    model.fit(state_diff,target,batch_size=batch_siz,epochs=1, verbose=0)
    
    
model=deep_network()  # 학습 네트워크 모델 생성
  # 타겟 네트워크 모델 생성
#model_target.set_weights(model.get_weights())  # 학습 네트워크 모델의 가중치를 타겟 네트워크 모델에 복사

#target network 새로 생성 해야 함.
D=deque(maxlen=4000)# 리플레이 메모리 초기화
scores=[]
State=States()
 
# 일정 주기마다 학습 네트워크 모델의 가중치를 타겟 네트워크 모델에 복사

 
# 신경망 학습
#q=np.zeros(shape=(timestep,24))
for i in range(n_episode):
    
    #Initialize environment
    
    state = [0,3] #start state
    state_diff=[0,0]
    total_reward = 0
    State.x=[]
    State.y=[]
    k=0 
    NUM.append(i)
    done=False
    for e in range(timestep):#time step
        r=np.random.random()
        eps=max(0.01, eps*eps_decay) # 엡시론을 조금씩 줄여나감
        if(r<eps):
            a=np.random.randint(0,24)# 랜덤 정책
        else:
            q=model.predict(np.reshape(state_diff,[1,2]))# 신경망이 예측한 행동
            a=np.argmax(q[0])
         
        new_state,new_state_diff,re,done=RL_step(state,state_diff,a,e)
         
        #store the sample in replay memory
        D.append((state_diff,a,re,new_state_diff,done))
        if len(D)>batch_siz:
             
            model_learning(e)
            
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
            plt.plot(tx, ty,"k", label="course")
            plt.plot(State.x, State.y, "-b", label="trajectory_st")
            plt.axis("equal") 
            plt.grid(True)
            plt.xlabel('X-coordinate')
            plt.ylabel('Y-coordinate')
            plt.pause(0.00001)
#============================================================================            
    rList.append(total_reward/timestep)    
    # 신경망 저장
model.save("C:/Users/tmdrj/aipSources/CartPole_save_data/path_tracking_by_DQN_230324_1500.h5")


import matplotlib.pyplot as plt

plt.plot(NUM,rList)
plt.title('DQN scores for path_tracking')
plt.ylabel('reward')
plt.xlabel('Episode')
plt.grid()
plt.show()