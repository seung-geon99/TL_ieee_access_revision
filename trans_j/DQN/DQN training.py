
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
import gc
import pickle
from openpyxl import load_workbook, Workbook

sys.path.append(str(pathlib.Path(__file__).parent.parent.parent))

gc.collect()
# True False
show_animation = True
save_image = True
# 하이퍼 매개변수 설정
rho = 0.1 # 학습률
lamda = 0.99  # 할인율
eps = 0.1

initial_eps=eps

eps_decay = 0.99
batch_siz = 64
D = deque(maxlen=3000)  # 리플레이 메모리 초기화
n_episode = 1001
dt = 0.1
target_vel = 80/3.6  
seed=42
Kp=0.2 
ki=0.1 
kd=0.1

t_up=100

max_steer = np.radians(40)  # [rad] max steering angle / 25

# model parameters
WB = 3.0  # [m] wheel base of vehicle / 3.0
WR = 0.64  # [m] wheel radius / 0.64
FrontWD = 1.5  # [m] front Wheel Dist / 1.5
RearWD = 1.5  # [m] rear Wheel Dist / 1.5
noise_Var = 0.0

L = 3  # [m] Wheel base of vehicle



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


class kinematic_bicycle_model:

    def __init__(self, x=0.0, y=0.0, yaw=0.0, v=0.0, noiseVar=0.0, w=0):
        self.x = x
        self.y = y
        
        self.yaw = yaw
        
        self.w=w
        
        self.v = v
        
        self.front_x = self.x + ((L/2) * math.cos(self.yaw))
        self.front_y = self.y + ((L/2) * math.sin(self.yaw)) 
        
        self.noiseVar = noiseVar
        
    def update_accel(self, a, delta):
        
        self.error_x = np.random.normal(loc=0, scale=math.sqrt(self.noiseVar))
        self.error_y = np.random.normal(loc=0, scale=math.sqrt(self.noiseVar))
          
        beta = np.arctan(1/2*np.tan(delta))
        #beta=0      
        
        self.v = limit_to_range(self.v + a * dt, 10/3.6, target_vel)
          
        self.x += self.v * math.cos(self.yaw+beta) * dt + self.error_x
        self.y += self.v * math.sin(self.yaw+beta) * dt + self.error_y
        
        self.error_theta = np.random.normal(loc=0, scale=math.sqrt(self.noiseVar/10))
    
        self.w=self.v / L * math.tan(delta)*np.cos(beta)
        self.yaw += self.w * dt + self.error_theta
        self.yaw = normalize_angle_st(self.yaw)        
        
        self.front_x = self.x + ((L/2) * math.cos(self.yaw))
        self.front_y = self.y + ((L/2) * math.sin(self.yaw))
        
        
        
        
def limit_to_range(value, min_value, max_value):
    if value < min_value:
        return min_value
    elif value > max_value:
        return max_value
    
    return value    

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
#seoul-a
ax = [0.00, 14.55, 25.04, 30.96, 32.33, 31.51, 26.52, 26.65, 31.86, 38.11, 43.32, 47.85, 53.00, 57.60, 62.49, 69.55, 73.66, 74.46, 71.64, 63.67, 54.57, 49.91, 48.92, 48.42]
ay = [0.00, -1.23, -0.76, 2.24, 7.38, 14.73, 26.13, 32.78, 37.80, 38.08, 32.60, 30.69, 29.09, 23.87, 18.48, 19.18, 22.17, 28.04, 33.82, 43.44, 50.72, 58.83, 66.41, 73.09]


#hknu-a
x = [0.00, 36.40, 46.42, 15.65, -6.80, -22.83, -21.30, -10.87]
y = [0.00, 15.99, 3.94, -15.00, -32.12, -52.13, -70.80, -88.77]
ax = [-y_val for y_val in y]
ay = x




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
timestep = 500

cx, cy, cyaw,  = cubic_spline_planner.calc_spline_course(ax, ay, ds=0.1)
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


def accel_cut(aai):
    ai=0
    if aai>=3:
        ai=3
    else:
        ai=aai
    return ai
        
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


def RL_step(action, ai, index, state_main):

    # 취할 수 있는 행동 리스트
    actions = [Delta[i] for i in range(act_len)]

    # 다음 상태 계산
    delta = actions[action]
    
    state_main.update_accel(ai, delta)
    
    new_state = [state_main.x, state_main.y, state_main.yaw]   #car position
        
    n_state_diff, reward, distance_c,arr_ind, theta_e = tran_diff_dis(state_main)

    # 종료 여부 계산
    done = (index == timestep-1) or (arr_ind==len(cx)-1)

    return new_state, n_state_diff, reward, done, distance_c, theta_e


# high_net
def deep_network(state_dim, action_dim):

    mlp = Sequential()
    mlp.add(Dense(32, input_dim=state_dim, activation='relu'))
    mlp.add(Dense(32, activation='relu'))
    mlp.add(Dense(action_dim, activation='linear'))
    mlp.compile(loss='mse', optimizer='Adam')
    return mlp
#
# DQN
def model_learning():
    # Sample minibatch from replay memory
    mini_batch = np.asarray(random.sample(D, batch_siz), dtype=object)

    state_diff = np.asarray([mini_batch[i, 0] for i in range(batch_siz)])
    action = mini_batch[:, 1]
    reward = mini_batch[:, 2]
    state1_diff = np.asarray([mini_batch[i, 3] for i in range(batch_siz)])
    done = mini_batch[:, 4]

    target = model.predict(state_diff, verbose=0)
    target1 = model_target.predict(state1_diff, verbose=0)

    for i in range(batch_siz):
        if done[i]:
            target[i][action[i]] = reward[i]
        else:
            target[i][action[i]]+=rho*((reward[i]+lamda*np.amax(target1[i]))-target[i][action[i]])

    model.fit(state_diff, target, batch_size=batch_siz, epochs=1, verbose=0)
    tf.keras.backend.clear_session()

random.seed(seed) 
np.random.seed(seed)
tf.random.set_seed(seed)

model=deep_network(5, act_len)  # 학습 네트워크 모델 생성
model_target=deep_network(5, act_len)
# target network 새로 생성 해야 함.

State = States()

# four wheel model
state_dqn = kinematic_bicycle_model(x=0.0, y=0.0, yaw=cyaw[0], v=10/3.6, noiseVar=0.0)
target_n=0


# 엑셀 파일 경로--------------------------------------------------------------
#----------------------------------------------------------------------------
#----------------------------------------------------------------------------
#----------------------------------------------------------------------------

file_path = 'D:/ysg/240930_DQN_Transfer_J_result/DQN_seoul_a_240930/DQN_seoul_a_240930.xlsx'

# 파일이 존재하는지 확인하고, 존재하지 않으면 새로 생성
if not os.path.exists(file_path):
    # 새 워크북 생성
    wb = Workbook()
    wb.save(file_path)

# 엑셀 파일 열기
workbook = load_workbook(file_path)

# 각 시트가 존재하는지 확인하고 없으면 생성
sheets = ['reward mean', 'distance mean', 'orientation error mean', 'avg velocity mean', 
          'total timestep', 'Max Distance', 'Max Orientaion', 'Lateral_Errors', 'x_coor_snap', 'y_coor_snap']

for sheet_name in sheets:
    if sheet_name not in workbook.sheetnames:
        workbook.create_sheet(title=sheet_name)

# 시트 선택
reward_sheet = workbook['reward mean']
distance_sheet = workbook['distance mean']
orientation_sheet = workbook['orientation error mean']
velocity_sheet = workbook['avg velocity mean']
timestep_sheet = workbook['total timestep']
max_distance_sheet = workbook['Max Distance']
max_orientation_sheet = workbook['Max Orientaion']
error_sheet = workbook['Lateral_Errors']
x_coor_sheet = workbook['x_coor_snap']
y_coor_sheet = workbook['y_coor_snap']

#----------------------------------------------------------------------------
#----------------------------------------------------------------------------
#----------------------------------------------------------------------------
#----------------------------------------------------------------------------

for i in range(1,n_episode):
    time_step=0
    # Initialize environment
    state_dqn = kinematic_bicycle_model(x=0.0, y=0.0, yaw=cyaw[0], v=10/3.6, noiseVar=noise_Var, w=0)
    
    state = [state_dqn.x, state_dqn.y, state_dqn.yaw]  # start state
    
    
    total_reward = 0
    total_dis = 0
    total_ori=0
    total_vel=0
    
    Max_d=[0]
    Max_o=[0]
    
    State.x = [0]
    State.y = [0]
    done = False
   
    error=0
    integral=0
    
    eps=eps*eps_decay # 엡시론을 조금씩 줄여나감
    
    for e in range(timestep):  # time step
    
        r=np.random.random()
        
        #가속도 액션
        ai, error, integral = pid_control(Kp, ki, kd,  target_vel, state_dqn.v, error, integral, dt)
        ai=accel_cut(ai)
        
        state_diff,_,__,___,____ = tran_diff_dis(state_dqn)
        
        if(r<eps):
            a=np.random.randint(0,80)# 랜덤 정책
            
        else:
            q = model.predict(np.reshape(state_diff, [1, 5]), verbose=0)  # 신경망이 예측한 행동
            a = np.argmax(q[0])
            
        new_state, new_state_diff, re, done, distance_c, theta_e = RL_step(a, ai, e, state_dqn)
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
        total_vel+=state_dqn.v
        time_step+=1
        target_n+=1
        
        if target_n%t_up==0:
            # target_net_update
            model_target.set_weights(model.get_weights())
        
            
        tf.keras.backend.clear_session()   
        
        
        if done == True:
            print(i, "번째 에피소드의 점수:", total_reward, " 거리 차  : ",total_dis ," total_orien : ",total_ori,"[rad]")
            print("총 타임 스텝:", time_step, " 평균 속도  : ",total_vel/time_step ," [m/s] ")
            
            model.save("D:/ysg/240930_DQN_Transfer_J_result/DQN_seoul_a_240930/weight/DQN_seoul_a_240930_rho="+str(rho)+"t_net="+str(t_up)+"ep="+str(i)+".h5")
            
            with open("D:/ysg/240930_DQN_Transfer_J_result/DQN_seoul_a_240930/buffer/DQN_seoul_a_240930_buffer_ep="+str(i)+".pkl", 'wb') as f:
                    pickle.dump(D, f)
            break
 
# ============================================================================
        State.append(state)
        
    total_reward -= re
    total_dis-=distance_c
    total_ori-=abs(theta_e)
    
    for _ in range(1):
            
            Max_d.pop()
            Max_o.pop()
            
    total_vel-=state_dqn.v
    
    
    plt.cla()
    plt.plot(cx, cy, "k", label="course")
    plt.plot(State.x, State.y, "-b", label="trajectory_st")
    plt.axis("equal")
    plt.grid(True)
    plt.xlabel('X[m]')
    plt.ylabel('Y[m]')
    plt.pause(0.00001)
    
    # ============================================================================
    # ============================================================================
    # ============================================================================
    # ============================================================================
    # ============================================================================
    
    rlist_save = pd.Series([sum(Max_d)/time_step])  # 평균값을 저장할 데이터
    dList_save = pd.Series([sum(Max_d)/time_step])
    oList_save = pd.Series([sum(Max_o)/time_step])
    vList_save = pd.Series([total_vel/time_step])
    tList_save = pd.Series([time_step])
    MdList_save = pd.Series([max(Max_d)])
    MoList_save = pd.Series([max(Max_o)])
    
    # reward save
    if save_image == True:

        # 에피소드 데이터 추가
        reward_sheet.cell(row=1, column=i + 1, value=rlist_save.iloc[0])
        distance_sheet.cell(row=1, column=i + 1, value=dList_save.iloc[0])
        orientation_sheet.cell(row=1, column=i + 1, value=oList_save.iloc[0])
        velocity_sheet.cell(row=1, column=i + 1, value=vList_save.iloc[0])
        timestep_sheet.cell(row=1, column=i + 1, value=tList_save.iloc[0])
        max_distance_sheet.cell(row=1, column=i + 1, value=MdList_save.iloc[0])
        max_orientation_sheet.cell(row=1, column=i + 1, value=MoList_save.iloc[0])
          
        # 에러 데이터 추가
        new_row_index = error_sheet.max_row + 1
        for col, Lerror in enumerate(Max_d, start=1):
            error_sheet.cell(row=new_row_index, column=col, value=Lerror)
        
        # x_coor_snap 시트에 추가
        for col, x in enumerate(State.x, start=1):
            x_coor_sheet.cell(row=new_row_index, column=col, value=x)
        
        # y_coor_snap 시트에 추가
        for col, y in enumerate(State.y, start=1):
            y_coor_sheet.cell(row=new_row_index, column=col, value=y)
        
        # 엑셀 파일 저장
        workbook.save(file_path)
        workbook.close()  
        
              

            


