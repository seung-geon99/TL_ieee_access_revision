# -*- coding: utf-8 -*-
"""
Created on Thu Aug 17 15:38:47 2023

@author: user
"""


# -*- coding: utf-8 -*-


import cubic_spline_planner
import numpy as np
import random
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import load_model
from collections import deque
import math
import sys
import pathlib
import pandas as pd
import os
sys.path.append(str(pathlib.Path(__file__).parent.parent.parent))


# True False
show_animation = True
save_image = True
# 하이퍼 매개변수 설정
rho = 0.1  # 학습률
lamda = 0.99  # 할인율
eps = 0.1
eps_decay = 0.999
batch_siz = 64
D = deque(maxlen=3000)  # 리플레이 메모리 초기화
n_episode = 1500
dt = 0.1
Vel = 50/3.6  

max_steer = np.radians(20)  # [rad] max steering angle / 25

# model parameters
WB = 3.0  # [m] wheel base of vehicle / 3.0
WR = 0.64  # [m] wheel radius / 0.64
FrontWD = 1.5  # [m] front Wheel Dist / 1.5
RearWD = 1.5  # [m] rear Wheel Dist / 1.5
noise_Var = 0
radi=3

rList = []
dList=[]
oList=[]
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

    def update(self, delta_in):
        
        self.error = np.random.normal(loc=0, scale=math.sqrt(self.noiseVar))
        
        self.x += self.vx * np.cos(self.yaw)*dt + self.error
        self.y += self.vx * np.sin(self.yaw)*dt + self.error

        # inverse
        self.phi = math.atan2(np.tan(delta_in)*Vel/WB*(FrontWD+RearWD), Vel)
        self.vWheel = Vel/np.cos(self.phi)
        self.ws = np.array([self.vWheel/WR, self.vWheel/WR])  # wheel speeds
        self.sa = np.array([self.phi, -self.phi])  # steer angle

    
        # forward
        self.vx = 0.5*WR*(self.ws[0]*np.cos(self.sa[0])+self.ws[1]*np.cos(self.sa[1]))
        self.w = (self.ws[0]*np.sin(self.sa[0])-self.ws[1] *np.sin(self.sa[1]))*WR/(FrontWD+RearWD)*dt + self.error
        self.yaw += self.w
        self.yaw = normalize_angle_st(self.yaw)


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

cx, cy, cyaw, = cubic_spline_planner.calc_spline_course(ax, ay, ds=0.1)
# =====================path===========================================
### nomalization xx ##

#
#
#for i in range(1445,len(cyaw)):
#      cyaw[i]=cyaw[i]+np.radians(-360)
      
#     
#
####################
Delta = []
for delt in range(81):
    Delta.append(np.radians(0.5*delt-20))
    
act_len = len(Delta)  # act 개수 = 81




def get_points_inside(path_x, path_y, center_x, center_y, radius):
    points_inside_x = [x for x, y in zip(path_x, path_y) if math.sqrt((x - center_x)**2 + (y - center_y)**2) < radius]
    points_inside_y = [y for x, y in zip(path_x, path_y) if math.sqrt((x - center_x)**2 + (y - center_y)**2) < radius]
    return points_inside_x, points_inside_y
 

def tran_diff_dis(n_state): # agent의 위치 좌표를 경로와 agent의 거리차로 변환.  
    
    points_inside_x, points_inside_y = get_points_inside(cx, cy, n_state[0], n_state[1], radi)
    dx = [-n_state[0] + icx for icx in points_inside_x]
    dy = [-n_state[1] + icy for icy in points_inside_y]
    distance_group = np.hypot(dx, dy)
    
    #레이더 안에 점이 없을 경우 -> 가장 가까운 점까지의 차를 state로 지정.
    if len(distance_group)==0:
        rx = [-n_state[0] + icx for icx in cx]
        ry = [-n_state[1] + icy for icy in cy]
        d = np.hypot(rx, ry)
        ind = np.argmin(d)
        distance_c=-d[ind]
        theta_e=normalize_angle_st(cyaw[ind]-n_state[2])    
        reward=-2*d[ind]
        n_state_diff=[rx[ind],ry[ind],n_state[2]]
    else :    
        ind = np.argmin(distance_group)
        distance_c= -distance_group[ind] 
        reward = - distance_group[ind]    
        n_state_diff=[dx[ind],dy[ind],n_state[2]]
        theta_e=normalize_angle_st(cyaw[ind]-n_state[2])    
    
    
    return n_state_diff, reward, distance_c, ind, theta_e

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
    new_state = [state_dqn.x, state_dqn.y, state_dqn.yaw]
    n_state_diff, reward, distance_c,arr_ind, theta_e = tran_diff_dis(new_state)

    # 종료 여부 계산
    done = (index == timestep-1) or (arr_ind==len(cx)-1)

    return new_state, n_state_diff, reward, done, distance_c, theta_e


# 신경망을 설계해주는 함수
def deep_network():

    mlp = Sequential()
    mlp.add(Dense(64, input_dim=3, activation='relu'))
    mlp.add(Dense(128, activation='relu'))
    mlp.add(Dense(128, activation='relu'))
    mlp.add(Dense(act_len, activation='linear'))
    mlp.compile(loss='mse', optimizer='Adam')
    return mlp


# DQN
def model_learning():
    # Sample minibatch from replay memory
    mini_batch = np.asarray(random.sample(D, batch_siz), dtype=object)

    state_diff = np.asarray([mini_batch[i, 0] for i in range(batch_siz)])
    action = mini_batch[:, 1]
    reward = mini_batch[:, 2]
    state1_diff = np.asarray([mini_batch[i, 3] for i in range(batch_siz)])
    done = mini_batch[:, 4]

    target = model.predict(state_diff)
    target1 = model_target.predict(state1_diff)

    for i in range(batch_siz):
        if done[i]:
            target[i][action[i]] = reward[i]
        else:
            target[i][action[i]]+=rho*((reward[i]+lamda*np.amax(target1[i]))-target[i][action[i]])

    model.fit(state_diff, target, batch_size=batch_siz, epochs=1, verbose=0)



model=deep_network()  # 학습 네트워크 모델 생성
#model=load_model("D:/ysg/dqn/four_wheel_save_data/mid/tracking_DQN_fourwheel_mdp_c_231025_re=d_ep=400.h5")
model_target=deep_network()
#model_target=model


# target network 새로 생성 해야 함.

State = States()

# four wheel model
state_dqn = State_fourwheel(x=0.0, y=0.0, yaw=0.0, r=0.0, vx=0, vy=0,noiseVar=noise_Var, ws=0, sa=0, phi=0, vWheel=0)


for i in range(n_episode):
    time_step=0
    # Initialize environment
    state_dqn = State_fourwheel(x=0.0, y=0.0, yaw=0.0, r=0.0, vx=0, vy=0, noiseVar=noise_Var, ws=0, sa=0, phi=0, vWheel=0)
    
    state = [state_dqn.x, state_dqn.y, state_dqn.yaw]  # start state
    state_diff = [0, 0, 0]
    
    total_reward = 0
    total_dis = 0
    total_orien=0
    State.x = []
    State.y = []
    k = 0
    NUM.append(i+1)
    done = False
    # target_net_update
    model_target.set_weights(model.get_weights())
    if i>=200:
        eps=0
    for e in range(timestep):  # time step
        r=np.random.random()
        eps=eps*eps_decay # 엡시론을 조금씩 줄여나감
        if(r<eps):
            a=np.random.randint(0,80)# 랜덤 정책
        else:
            q = model.predict(np.reshape(state_diff, [1, 3]))  # 신경망이 예측한 행동
            a = np.argmax(q[0])
        new_state, new_state_diff, re, done, distance_c, theta_error = RL_step(a, e)
        # store the sample in replay memory
        D.append((state_diff, a, re, new_state_diff, done))
        if len(D) > batch_siz:
 
            model_learning()

        state_diff = new_state_diff
        state = new_state
        total_reward += re
        total_dis+=distance_c
        total_orien+=abs(theta_error)
        time_step+=1
        if done == True:
            print(i, "번째 에피소드의 점수:", total_reward, "평균 거리 차  : ",total_dis/time_step, "평균 방향 차 : ", total_orien/time_step,"[rad]")
            if i%10==0:
                model.save("D:/ysg/dqn/four_wheel_save_data/mid/tracking_DQN_fourwheel_mdp_c_231030_re=d_ep="+str(i)+".h5")
            break
 
# ============================================================================
        State.append(state)
    if show_animation == True:
        if i%3==0:
                plt.cla()
                plt.plot(cx, cy, "k", label="course")
                plt.plot(State.x, State.y, "-b", label="trajectory_st")
                #plt.plot(tx[e], ty[e], "xg", label="target_st")
                plt.axis("equal")
                plt.grid(True)
                plt.xlabel('X[m]')
                plt.ylabel('Y[m]')
                filename = 'episode_graph_{}.png'.format(str(i))
                if save_image == True:
                    # 저장 경로 설정
                    save_dir = r'D:\ysg\dqn\tracking_DQN_image_fourwheel_mdp_c\231030_re=d'
        
                    # 경로가 존재하지 않는 경우 경로 생성
                    if not os.path.exists(save_dir):
                        os.makedirs(save_dir)
        
                    # 그래프를 파일로 저장
                    plt.savefig(os.path.join(save_dir, filename))
        
                plt.pause(0.00001)
        # ============================================================================
    rList.append(total_reward/time_step)
    dList.append(total_dis/time_step)
    oList.append(total_orien/time_step)
   # reward save
    if save_image == True:
        rlist_save = pd.DataFrame([rList])
        dList_save = pd.DataFrame([dList]) 
        oList_save = pd.DataFrame([oList])
        path_save_x= pd.DataFrame([ax])
        path_save_y= pd.DataFrame([ay])
        # 엑셀 파일  덮어 쓰기_stanley
        download_path = r'D:\ysg\dqn\tracking_DQN_image_fourwheel_mdp_c\231030_re=d\reward_save'
     
        # 폴더가 있는지 확인 후 없다면 폴더 생성
        if os.path.isdir(download_path) == False:
            os.mkdir(download_path)
    
        with pd.ExcelWriter('D:/ysg/dqn/tracking_DQN_image_fourwheel_mdp_c/231030_re=d/reward_save/ep_0_1500_re=d.xlsx') as writer:
            rlist_save.to_excel(writer, sheet_name='reward mean')
            dList_save.to_excel(writer, sheet_name='distance mean')
            oList_save.to_excel(writer, sheet_name='orien error mean')
            path_save_x.to_excel(writer, sheet_name='x_coor')
            path_save_y.to_excel(writer, sheet_name='y_coor')
            
model.save("D:/ysg/dqn/four_wheel_save_data/tracking_DQN_fourwheel_mdp_c_231030_re=d_ep_0_1500.h5")


plt.plot(NUM, rList)
plt.title('DQN scores for path_tracking')
plt.ylabel('total reward')
plt.xlabel('Episode')
plt.grid()
plt.show()
