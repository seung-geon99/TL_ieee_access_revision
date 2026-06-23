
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
sys.path.append(str(pathlib.Path(__file__).parent.parent.parent))

gc.collect()
# True False
show_animation = True
save_image = True
# 하이퍼 매개변수 설정
rho = 0.1 # 학습률
lamda = 0.99  # 할인율
eps = 0.0

initial_eps=eps

eps_decay = 0.99
batch_siz = 64
#D = deque(maxlen=3000)  # 리플레이 메모리 초기화
with open("D:/ysg/dqn/tracking_DQN_image_kinematic bicycle_mdp_aa/seoul1_hknu2_x_240612_New_rho=0.1t_net=100_DQN_trans_re=-d_steering_noise=0.0/reward_save/D990.pkl", 'rb') as f:
    D = pickle.load(f)
    
n_episode = 1000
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
          
        #beta = np.arctan(1/2*np.tan(delta))
        beta=0      
        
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
timestep = 500

cx, cy, cyaw, = cubic_spline_planner.calc_spline_course(ax, ay, ds=0.1)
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

model=load_model("D:/ysg/dqn/four_wheel_save_data/mid/seoul1_hknu2_x_240612_new_rho=0.1t_net=100_re=-d_noise=0.0steering_ep=990.h5")
model_target=load_model("D:/ysg/dqn/four_wheel_save_data/mid/seoul1_hknu2_x_240612_new_rho=0.1t_net=100_re=-d_noise=0.0steering_ep=990.h5")
  

random.seed(seed) 
np.random.seed(seed)

# target network 새로 생성 해야 함.

State = States()

# four wheel model
state_dqn = kinematic_bicycle_model(x=0.0, y=0.0, yaw=cyaw[0], v=10/3.6, noiseVar=0.0)

target_n=0

for i in range(n_episode):
    time_step=0
    # Initialize environment
    state_dqn = kinematic_bicycle_model(x=0.0, y=0.0, yaw=cyaw[0], v=10/3.6, noiseVar=noise_Var, w=0)
    
    state = [state_dqn.x, state_dqn.y, state_dqn.yaw]  # start state
    
    
    total_reward = 0
    total_dis = 0
    total_ori=0
    total_vel=0
    
    Max_d=[]
    Max_o=[]
    
    State.x = []
    State.y = []
    k = 0
    NUM.append(i+1)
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
            if i%10==0:
                model.save("D:/ysg/dqn/four_wheel_save_data/mid/seoul2_hknu2_q_net_buffer_240624_new_rho="+str(rho)+"t_net="+str(t_up)+"_re=-d_noise="+str(state_dqn.noiseVar)+"steering_ep="+str(i)+".h5")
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
    
    time_step-=1    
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
                    save_dir = r"D:\ysg\dqn\tracking_DQN_image_kinematic bicycle_mdp_aa\seoul2_hknu2_q_net_buffer_240624_New_rho="+str(rho)+"t_net="+str(t_up)+"_DQN_trans_re=-d_steering_noise="+str(state_dqn.noiseVar)
        
                    # 경로가 존재하지 않는 경우 경로 생성
                    if not os.path.exists(save_dir):
                        os.makedirs(save_dir)
        
                    # 그래프를 파일로 저장
                    plt.savefig(os.path.join(save_dir, filename))
        
                plt.pause(0.00001)
        # ============================================================================
    rList.append(sum(Max_d)/time_step)
    dList.append(sum(Max_d)/time_step)
    oList.append(sum(Max_o)/time_step)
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
        download_path = r"D:\ysg\dqn\tracking_DQN_image_kinematic bicycle_mdp_aa\seoul2_hknu2_q_net_buffer_240624_New_rho="+str(rho)+"t_net="+str(t_up)+"_DQN_trans_re=-d_steering_noise="+str(state_dqn.noiseVar)+"/reward_save"
     
        # 폴더가 있는지 확인 후 없다면 폴더 생성
        if os.path.isdir(download_path) == False:
            os.mkdir(download_path)
    
        if not os.path.exists("D:/ysg/dqn/tracking_DQN_image_kinematic bicycle_mdp_aa/seoul2_hknu2_q_net_buffer_240624_New_rho="+str(rho)+"t_net="+str(t_up)+"_DQN_trans_re=-d_steering_noise="+str(state_dqn.noiseVar)+"/reward_save/DQN.xlsx"):
                with pd.ExcelWriter("D:/ysg/dqn/tracking_DQN_image_kinematic bicycle_mdp_aa/seoul2_hknu2_q_net_buffer_240624_New_rho="+str(rho)+"t_net="+str(t_up)+"_DQN_trans_re=-d_steering_noise="+str(state_dqn.noiseVar)+"/reward_save/DQN.xlsx", mode='w') as writer:
                    
                    pd.DataFrame([]).to_excel(writer, header=False, index=False, sheet_name='reward mean')
                    pd.DataFrame([]).to_excel(writer, header=False, index=False, sheet_name='distance mean')
                    pd.DataFrame([]).to_excel(writer, header=False, index=False, sheet_name='orientation error mean')
                    pd.DataFrame([]).to_excel(writer, header=False, index=False, sheet_name='avg velocity mean')
                    pd.DataFrame([]).to_excel(writer, header=False, index=False, sheet_name='total timestep')
                    pd.DataFrame([]).to_excel(writer, header=False, index=False, sheet_name='Max Distance')
                    pd.DataFrame([]).to_excel(writer, header=False, index=False, sheet_name='Max Orientaion')
                    pd.DataFrame([]).to_excel(writer, header=False, index=False, sheet_name='x_coor')
                    pd.DataFrame([]).to_excel(writer, header=False, index=False, sheet_name='y_coor')
                    
        with pd.ExcelWriter("D:/ysg/dqn/tracking_DQN_image_kinematic bicycle_mdp_aa/seoul2_hknu2_q_net_buffer_240624_New_rho="+str(rho)+"t_net="+str(t_up)+"_DQN_trans_re=-d_steering_noise="+str(state_dqn.noiseVar)+"/reward_save/DQN.xlsx", mode='a',  if_sheet_exists='overlay') as writer:
                rlist_save.to_excel(writer, header=False, index=False, sheet_name='reward mean', startcol=i)
                dList_save.to_excel(writer, header=False, index=False,sheet_name='distance mean', startcol=i)
                oList_save.to_excel(writer, header=False, index=False,sheet_name='orientation error mean', startcol=i)
                vList_save.to_excel(writer, header=False, index=False,sheet_name='avg velocity mean', startcol=i)
                tList_save.to_excel(writer, header=False, index=False,sheet_name='total timestep', startcol=i)
                MdList_save.to_excel(writer, header=False, index=False,sheet_name='Max Distance', startcol=i)
                MoList_save.to_excel(writer, header=False, index=False,sheet_name='Max Orientaion', startcol=i)
                path_save_x.to_excel(writer, header=False, index=False,sheet_name='x_coor')
                path_save_y.to_excel(writer, header=False, index=False,sheet_name='y_coor')
                
        if i%10==0:
            with open("D:/ysg/dqn/tracking_DQN_image_kinematic bicycle_mdp_aa/seoul1_hknu1_q_net_buffer_240623_New_rho="+str(rho)+"t_net="+str(t_up)+"_DQN_trans_re=-d_steering_noise="+str(state_dqn.noiseVar)+"/reward_save/D"+str(i)+".pkl", 'wb') as f:
                    pickle.dump(D, f)
                    
        rList.clear()
        dList.clear()
        oList.clear()
        vList.clear()
        tList.clear()
        MdList.clear()
        MoList.clear()
            


