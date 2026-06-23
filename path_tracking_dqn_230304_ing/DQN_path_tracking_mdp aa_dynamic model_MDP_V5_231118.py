# -*- coding: utf-8 -*-
"""
Created on Fri Nov 10 10:10:01 2023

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
rho = 0.9  # 학습률
lamda = 0.99  # 할인율
eps = 0.1
eps_decay = 0.999
batch_siz = 64
D = deque(maxlen=3000)  # 리플레이 메모리 초기화
n_episode = 1500
dt = 0.1
Vel = 50/3.6  

max_steer = np.radians(20)  # [rad] max steering angle / 25

# model parameters(kinematic four-wheel)
WB = 3.0  # [m] wheel base of vehicle / 3.0
WR = 0.64  # [m] wheel radius / 0.64
FrontWD = 1.5  # [m] front Wheel Dist / 1.5
RearWD = 1.5  # [m] rear Wheel Dist / 1.5
noise_Var = 0

# model parameters(dynamic bicycle model)
max_steer = np.radians(20.0)  # [rad] max steering angle
L = 3  # [m] Wheel base of vehicle
dt = 0.1
L_r = 1.5  # [m]
L_f = 1.5
Cf = 38909.0 * 2.0  # N/rad
Cr = 21410.0 * 2.0  # N/rad
Iz = 3040.0  # kg/m2
m = 1700.0  # kg

w0=0.25
w1=80

target=50/3.6 #m/s


rList = []
dList=[]
oList=[]
vList=[]
tList=[]
MdList=[]
MoList=[]
NUM = []


class States:

    def __init__(self):
        self.x = []
        self.y = []

    def append(self, state):
        self.x.append(state[0])
        self.y.append(state[1])

# linear lateral bicycle model
class LinearBicycleModel:
    def __init__(self, x=0.0, y=0.0, yaw=0.0, vx=0, vy=0, omega=0.0, sideslip=0, noiseVar=0.0):
        self.x = x
        self.y = y
        self.yaw = yaw
        self.vx = vx
        self.vy = vy
        
        self.noiseVar = noiseVar
        
        #state
        self.omega = omega
        self.sideslip=sideslip
        
        self.front_x4 = self.x + (L * math.cos(self.yaw))
        self.front_y4 = self.y + (L * math.sin(self.yaw))
        
        self.front_x3 = self.x + ((L/2) * math.cos(self.yaw))
        self.front_y3 = self.y + ((L/2) * math.sin(self.yaw))
        
        self.rear_x2 = self.x - ((L/2) * math.cos(self.yaw))
        self.rear_y2 = self.y - ((L/2) * math.sin(self.yaw))
        
        self.rear_x1 = self.x - (L * math.cos(self.yaw))
        self.rear_y1 = self.y - (L * math.sin(self.yaw))

    def update(self ,accel, delta):
        
            
        self.error = np.random.normal(loc=0, scale=math.sqrt(self.noiseVar))
        
        self.x = self.x + self.vx * math.cos(self.yaw) * dt - self.vy * math.sin(self.yaw) * dt + self.error
        self.y = self.y + self.vx * math.sin(self.yaw) * dt + self.vy * math.cos(self.yaw) * dt + self.error
        
        Ffy = -Cf * (self.sideslip + (L_f * self.omega) / self.vx - delta)
        Fry = -Cr * (self.sideslip - (L_r * self.omega) / self.vx)
           
        
        self.yaw = self.yaw + self.omega * dt + self.error
        self.sideslip = self.sideslip+((Ffy+Fry)/(m*self.vx)-self.omega)*dt
        
        self.vx=limit_to_range(self.vx + accel*dt + (self.vy * self.omega) * dt, 1/3.6 ,target)
          
        self.vy = self.vy + (Fry / m + Ffy * math.cos(delta) / m - self.vx * self.omega) * dt

        self.omega = self.omega + (Ffy * L_f - Fry * L_r) / Iz * dt
        
        self.front_x4 = self.x + (L * math.cos(self.yaw))
        self.front_y4 = self.y + (L * math.sin(self.yaw))
        
        self.front_x3 = self.x + ((L/2) * math.cos(self.yaw))
        self.front_y3 = self.y + ((L/2) * math.sin(self.yaw))
        
        self.rear_x2 = self.x - ((L/2) * math.cos(self.yaw))
        self.rear_y2 = self.y - ((L/2) * math.sin(self.yaw))
        
        self.rear_x1 = self.x - (L * math.cos(self.yaw))
        self.rear_y1 = self.y - (L * math.sin(self.yaw))
        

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


def limit_to_max(value, max_value):
    if value > max_value:
        return max_value
    return value


def limit_to_range(value, min_value, max_value):
    if value < min_value:
        return min_value
    elif value > max_value:
        return max_value
    return value


def cal_distance_preview(state, cx, cy):
     
    # Calc reward distance
    # Search nearest point index
    dx1 = [state.rear_x1 - icx for icx in cx]
    dy1 = [state.rear_y1 - icy for icy in cy]
    D1 = np.hypot(dx1, dy1)
    d1_ind = np.argmin(D1)
    d1=D1[d1_ind]
    
    dx2 = [state.rear_x2 - icx for icx in cx]
    dy2 = [state.rear_y2 - icy for icy in cy]
    D2 = np.hypot(dx2, dy2)
    d2_ind = np.argmin(D2)
    d2=D2[d2_ind]
    
    dx3 = [state.front_x3 - icx for icx in cx]
    dy3 = [state.front_y3 - icy for icy in cy]
    D3 = np.hypot(dx3, dy3)
    d3_ind = np.argmin(D3)
    d3=D3[d3_ind]
    
    dx4 = [state.front_x4 - icx for icx in cx]
    dy4 = [state.front_y4 - icy for icy in cy]
    D4 = np.hypot(dx4, dy4)
    d4_ind = np.argmin(D4)
    d4=D4[d4_ind]
    
    return d1, d2, d3, d4


# =====================path===========================================
ax=[0.00, 19.67, 36.72, 43.71, 47.16, 38.18, 17.54, -4.00, -17.30, -25.99, -39.80, -58.34, -88.04]
ay=[0.00, 7.32, 16.11, 10.22, 4.70, 0.30, -9.70, -23.96, -39.36, -43.33, -29.78, -11.82, 16.14]

timestep = 300

cx, cy, cyaw, = cubic_spline_planner.calc_spline_course(ax, ay, ds=0.1)
# =====================path===========================================

Delta = []
for delt in range(81):
    Delta.append(np.radians(0.5*delt-20))

for delt in range(11):
    Delta.append(delt-5)


act_len = len(Delta)  # act 개수 = 81


def tran_diff_dis(n_state, vel, old_dis): 
    
    #calculate distance 
    rx = [-n_state[0] + icx for icx in cx]
    ry = [-n_state[1] + icy for icy in cy]
    d = np.hypot(rx, ry)
    ind = np.argmin(d)
    distance_c = -d[ind]
    theta_error=normalize_angle_st(cyaw[ind]-n_state[2])
    
    a1=abs(np.cos(n_state[2]))
    a2=abs(np.sin(n_state[2]))
    
    reward=w0*(vel*a1-vel*a2-w1*(abs(distance_c)-abs(old_dis)))

    return reward, distance_c, ind, theta_error


def car_arr_dis(n_state):
    rx = [n_state[0]-cx[-1]]
    ry = [n_state[1]-cy[-1]]
    arr_dis = np.hypot(rx, ry)

    return arr_dis



def RL_step(action, index, old_ai, old_di, old_distance):
    #print(old_ai, old_di)
    # 취할 수 있는 행동 리스트
    actions = [Delta[i] for i in range(act_len)]
    
    # 다음 상태 계산
    
    if action>=81:
        ai = actions[action]
        di=old_di
    elif action<=80:    
        di = actions[action]
        ai=old_ai

    accel=ai
    delta=di    
    
    #print(action, accel, delta)
    
    state_dqn.update(accel, delta)
    
    new_state = [state_dqn.x, state_dqn.y, state_dqn.yaw]   #car position
    
    d1,d2,d3,d4=cal_distance_preview(state_dqn,cx,cy)
    
    new_state_dis = [d1,d2,d3,d4]   #car front position for calculate mdp
  
    reward, distance_c,arr_ind, theta_e = tran_diff_dis(new_state, state_dqn.vx, old_distance)
    
    # 종료 여부 계산
    done = (index == timestep-1) or (arr_ind==len(cx)-1)
 
    return new_state, new_state_dis, reward, done, distance_c, theta_e, accel, delta


# 신경망을 설계해주는 함수
def deep_network():

    mlp = Sequential()
    mlp.add(Dense(64, input_dim=4, activation='relu'))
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
#model=load_model("D:/ysg/dqn/four_wheel_save_data/mid/tracking_DQN_mdp_a_231027_re=d_f_ep=950.h5")
model_target=deep_network()
#model_target=model


# target network 새로 생성 해야 함.

State = States()

# four wheel model
#state_dqn = LinearBicycleModel(x=0.0, y=0.0, yaw=0.0, vx=3.6/3.6, vy=0.1, omega=0.0, sideslip=0, noiseVar=0.0)


for i in range(n_episode):
    time_step=0
    
    # Initialize environment ------------------------------------------------------------------------------------
    state_dqn = LinearBicycleModel(x=0.0, y=0.0, yaw=0.0, vx=20/3.6, vy=0.1, omega=0.0, sideslip=0, noiseVar=0.0)
    
    state = [state_dqn.x, state_dqn.y, state_dqn.yaw]  # start state
    
    d1,d2,d3,d4=cal_distance_preview(state_dqn,cx,cy)
    
    state_diff = [d1,d2,d3,d4]
    #--------------------------------------------------------------------------------------------------------------
    old_ai, old_di, distance_c=0,0,0
    total_reward = 0
    total_dis = 0
    total_ori=0
    total_vel=0
    Max_d=[]
    Max_o=[]
    State.x = []
    State.y = []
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
            a=np.random.randint(0,91)# 랜덤 정책
        else:
            q = model.predict(np.reshape(state_diff, [1, 4]))  # 신경망이 예측한 행동
            a = np.argmax(q[0])
        new_state, new_state_diff, re, done, distance_c, theta_e, old_ai, old_di = RL_step(a, e, old_ai, old_di, distance_c)
        # store the sample in replay memory
        D.append((state_diff, a, re, new_state_diff, done))
        if len(D) > batch_siz:
 
            model_learning()

        state_diff = new_state_diff
        state = new_state
        total_reward += re
        total_dis+=distance_c
        total_ori+=abs(theta_e)
        Max_d.append(abs(distance_c))
        Max_o.append(abs(theta_e))
        total_vel+=state_dqn.vx
        time_step+=1
        if done == True:
            print(i, "번째 에피소드의 점수:", total_reward, " 거리 차  : ",total_dis ," total_orien : ",total_ori,"[rad]")
            print("총 타임 스텝:", time_step, " 평균 속도  : ",total_vel/time_step ," [m/s] ")
            if i%10==0:
                model.save("D:/ysg/dqn/four_wheel_save_data/mid/tracking_DQN_mdp_aa_231118_dynamic_speed_state_re=d_f(speed)v5_ep="+str(i)+".h5")
            break
 
# ============================================================================
        State.append(state)
    if show_animation == True:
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
                    save_dir = r"D:\ysg\dqn\tracking_DQN_image_fourwheel_mdp_aa\231118_dynamic_speed_state_re=d_f(speed)v5_noise="+str(state_dqn.noiseVar)
        
                    # 경로가 존재하지 않는 경우 경로 생성
                    if not os.path.exists(save_dir):
                        os.makedirs(save_dir)
        
                    # 그래프를 파일로 저장
                    plt.savefig(os.path.join(save_dir, filename))
        
                plt.pause(0.00001)
        # ============================================================================
    rList.append(total_reward/time_step)
    dList.append(total_dis/time_step)
    oList.append(total_ori/time_step)
    vList.append(total_vel/time_step)
    tList.append(time_step)
    MdList.append(max(Max_d))
    MoList.append(max(Max_o))
   # reward save
    if save_image == True:
        rlist_save = pd.DataFrame([rList])
        dList_save = pd.DataFrame([dList]) 
        oList_save = pd.DataFrame([oList]) 
        vList_save = pd.DataFrame([vList])
        tList_save = pd.DataFrame([tList])
        MdList_save = pd.DataFrame([MdList])
        MoList_save = pd.DataFrame([MoList])
        path_save_x= pd.DataFrame([ax])
        path_save_y= pd.DataFrame([ay])
        # 엑셀 파일  덮어 쓰기_stanley
        download_path = r"D:\ysg\dqn\tracking_DQN_image_fourwheel_mdp_aa\231118_dynamic_speed_state_re=d_f(speed)v5_noise="+str(state_dqn.noiseVar)+"/reward_save"
     
        # 폴더가 있는지 확인 후 없다면 폴더 생성
        if os.path.isdir(download_path) == False:
            os.mkdir(download_path)
    
        with pd.ExcelWriter("D:/ysg/dqn/tracking_DQN_image_fourwheel_mdp_aa/231118_dynamic_speed_state_re=d_f(speed)v5_noise="+str(state_dqn.noiseVar)+"/reward_save/ep_0_1500_re=d_f.xlsx") as writer:
            rlist_save.to_excel(writer, sheet_name='reward mean')
            dList_save.to_excel(writer, sheet_name='distance mean')
            oList_save.to_excel(writer, sheet_name='orientation error mean')
            vList_save.to_excel(writer, sheet_name='avg velocity mean')
            tList_save.to_excel(writer, sheet_name='total timestep')
            MdList_save.to_excel(writer, sheet_name='Max Distance')
            MoList_save.to_excel(writer, sheet_name='Max Orientaion')
            path_save_x.to_excel(writer, sheet_name='x_coor')
            path_save_y.to_excel(writer, sheet_name='y_coor')
            
model.save("D:/ysg/dqn/four_wheel_save_data/tracking_DQN_mdp_aa_231118_dynamic_speed_state_re=d_f(speed)v5_ep_0_1000.h5")


plt.plot(NUM, rList)
plt.title('DQN scores for path_tracking')
plt.ylabel('total reward')
plt.xlabel('Episode')
plt.grid()
plt.show()