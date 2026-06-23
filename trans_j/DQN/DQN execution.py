# -*- coding: utf-8 -*-
"""
DQN 추론 전용 스크립트 (DQN MT-FT.py 환경과 동일, 학습/리플레이 없음).
H-DQN execution.py 구조를 참고함.
"""

import cubic_spline_planner
import numpy as np
import random
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import load_model
import math
import sys
import pathlib
import pandas as pd
import os
from openpyxl import load_workbook, Workbook

sys.path.append(str(pathlib.Path(__file__).parent.parent.parent))

# ---------------------------------------------------------------------------
# 실행 옵션
# ---------------------------------------------------------------------------
show_animation = True
save_image = True
n_trials = 500  # 평가 반복 횟수 (H-DQN execution과 동일하게 조정 가능)

# 학습된 가중치 (.h5) — 실제 경로로 수정하세요.
SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
MODEL_PATH = os.environ.get(
    "DQN_MODEL_PATH",
    str(SCRIPT_DIR / "weight" / "DQN_model.h5"),
)

# 하이퍼 매개변수 (DQN MT-FT.py와 동일하게 맞출 것)
dt = 0.1
target_vel = 80 / 3.6
seed = 42
Kp = 0.2
ki = 0.1
kd = 0.1
noise_Var = 0.0

L = 3  # [m] Wheel base
timestep = 500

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
        self.w = w
        self.v = v
        self.front_x = self.x + ((L / 2) * math.cos(self.yaw))
        self.front_y = self.y + ((L / 2) * math.sin(self.yaw))
        self.noiseVar = noiseVar

    def update_accel(self, a, delta):
        self.error_x = np.random.normal(loc=0, scale=math.sqrt(self.noiseVar))
        self.error_y = np.random.normal(loc=0, scale=math.sqrt(self.noiseVar))

        beta = np.arctan(1 / 2 * np.tan(delta))

        self.v = limit_to_range(self.v + a * dt, 10 / 3.6, target_vel)

        self.x += self.v * math.cos(self.yaw + beta) * dt + self.error_x
        self.y += self.v * math.sin(self.yaw + beta) * dt + self.error_y

        self.error_theta = np.random.normal(loc=0, scale=math.sqrt(self.noiseVar / 10))

        self.w = self.v / L * math.tan(delta) * np.cos(beta)
        self.yaw += self.w * dt + self.error_theta
        self.yaw = normalize_angle_st(self.yaw)

        self.front_x = self.x + ((L / 2) * math.cos(self.yaw))
        self.front_y = self.y + ((L / 2) * math.sin(self.yaw))


def limit_to_range(value, min_value, max_value):
    if value < min_value:
        return min_value
    if value > max_value:
        return max_value
    return value


def normalize_angle_st(angle):
    while angle > np.pi:
        angle -= 2.0 * np.pi
    while angle < -np.pi:
        angle += 2.0 * np.pi
    return angle


ax = [
    0.00, 6.72, 14.18, 19.61, 25.03, 27.61, 34.01, 39.61, 41.57, 39.41, 39.65,
    50.96, 61.84, 65.82, 70.00, 74.24, 78.42, 83.33, 83.69, 78.75, 79.99, 79.70,
]
ay = [
    0.00, -1.42, -0.41, 5.28, 10.97, 20.46, 25.06, 22.89, 17.73, 12.67, 7.27,
    -4.06, -12.32, -22.41, -27.01, -28.07, -26.71, -23.05, -17.29, -7.81, 7.59, 27.18,
]

cx, cy, cyaw, _, _ = cubic_spline_planner.calc_spline_course(ax, ay, ds=0.1)

Delta = [np.radians(delt - 40) for delt in range(81)]
act_len = len(Delta)


def tran_diff_dis(state_main):
    rx = np.array(cx) - state_main.front_x
    ry = np.array(cy) - state_main.front_y
    d_front = np.hypot(rx, ry)
    ind_f = np.argmin(d_front)

    xe = np.cos(state_main.yaw) * rx[ind_f] + np.sin(state_main.yaw) * ry[ind_f]
    ye = -np.sin(state_main.yaw) * rx[ind_f] + np.cos(state_main.yaw) * ry[ind_f]
    theta_e = normalize_angle_st(cyaw[ind_f] - state_main.yaw)
    n_state_diff = [xe, ye, theta_e, state_main.w, state_main.v / target_vel]

    rx = np.array(cx) - state_main.x
    ry = np.array(cy) - state_main.y
    d = np.hypot(rx, ry)
    ind = np.argmin(d)

    theta_error = normalize_angle_st(cyaw[ind] - state_main.yaw)
    distance_c = -d[ind]
    reward = -d[ind]

    return n_state_diff, reward, distance_c, ind, theta_error


def accel_cut(aai):
    return 3 if aai >= 3 else aai


def pid_control(kp, ki, kd, target, current, last_error, integral, dt):
    error = target - current
    d_error = (error - last_error) / dt
    p_term = kp * error
    integral += ki * error * dt
    d_term = kd * d_error
    pid_output = p_term + integral + d_term
    return pid_output, error, integral


def RL_step(action, ai, index, state_main):
    actions = [Delta[i] for i in range(act_len)]
    delta = actions[action]
    state_main.update_accel(ai, delta)
    new_state = [state_main.x, state_main.y, state_main.yaw]
    n_state_diff, reward, distance_c, arr_ind, theta_e = tran_diff_dis(state_main)
    done = (index == timestep - 1) or (arr_ind == len(cx) - 1)
    return new_state, n_state_diff, reward, done, distance_c, theta_e


random.seed(seed)
np.random.seed(seed)
tf.random.set_seed(seed)

if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(
        f"모델 파일이 없습니다: {MODEL_PATH}\n"
        "DQN_MODEL_PATH 환경 변수 또는 스크립트 상단 MODEL_PATH를 설정하세요."
    )

model = load_model(MODEL_PATH, compile=False)

State = States()

file_path = str(SCRIPT_DIR / "DQN_execution_results.xlsx")
if not os.path.exists(file_path):
    wb = Workbook()
    wb.save(file_path)

workbook = load_workbook(file_path)
sheets = [
    "reward mean", "distance mean", "orientation error mean", "avg velocity mean",
    "total timestep", "Max Distance", "Max Orientaion", "Lateral_Errors",
    "x_coor_snap", "y_coor_snap",
]
for sheet_name in sheets:
    if sheet_name not in workbook.sheetnames:
        workbook.create_sheet(title=sheet_name)

reward_sheet = workbook["reward mean"]
distance_sheet = workbook["distance mean"]
orientation_sheet = workbook["orientation error mean"]
velocity_sheet = workbook["avg velocity mean"]
timestep_sheet = workbook["total timestep"]
max_distance_sheet = workbook["Max Distance"]
max_orientation_sheet = workbook["Max Orientaion"]
error_sheet = workbook["Lateral_Errors"]
x_coor_sheet = workbook["x_coor_snap"]
y_coor_sheet = workbook["y_coor_snap"]

dis_trial = []

for i in range(n_trials):
    state_dqn = kinematic_bicycle_model(
        x=0.0, y=0.0, yaw=cyaw[0], v=10 / 3.6, noiseVar=noise_Var, w=0
    )
    state = [state_dqn.x, state_dqn.y, state_dqn.yaw]

    total_reward = 0
    total_dis = 0
    total_ori = 0
    total_vel = 0
    Max_d = [0]
    Max_o = [0]
    State.x = [0]
    State.y = [0]
    done = False
    error = 0
    integral = 0
    time_step = 0

    NUM.append(i + 1)

    for e in range(timestep):
        ai, error, integral = pid_control(
            Kp, ki, kd, target_vel, state_dqn.v, error, integral, dt
        )
        ai = accel_cut(ai)

        state_diff, _, _, _, _ = tran_diff_dis(state_dqn)
        q = model.predict(np.reshape(state_diff, [1, 5]), verbose=0)
        a = np.argmax(q[0])

        new_state, new_state_diff, re, done, distance_c, theta_e = RL_step(
            a, ai, e, state_dqn
        )

        state_diff = new_state_diff
        state = new_state
        total_reward += re
        total_dis += distance_c
        total_ori += abs(theta_e)
        Max_d.append(abs(distance_c))
        Max_o.append(abs(theta_e))
        total_vel += state_dqn.v
        time_step += 1

        if done:
            print(
                i + 1,
                "번째 트라이얼 점수:",
                total_reward,
                " 거리 차:",
                total_dis,
                " total_orien:",
                total_ori,
                "[rad]",
            )
            print(
                "총 타임 스텝:",
                time_step,
                " 평균 속도:",
                total_vel / time_step,
                "[m/s]",
            )
            break

        State.append(state)

    total_reward -= re
    total_dis -= distance_c
    total_ori -= abs(theta_e)

    for _ in range(1):
        Max_d.pop()
        Max_o.pop()

    total_vel -= state_dqn.v

    if show_animation:
        plt.cla()
        plt.plot(cx, cy, "k", label="course")
        plt.plot(State.x, State.y, "-b", label="trajectory_st")
        plt.axis("equal")
        plt.grid(True)
        plt.xlabel("X[m]")
        plt.ylabel("Y[m]")
        plt.pause(0.00001)

    if time_step > 0:
        dis_trial.append(sum(Max_d) / time_step)
        rlist_save = pd.Series([total_reward])
        dList_save = pd.Series([sum(Max_d) / time_step])
        oList_save = pd.Series([sum(Max_o) / time_step])
        vList_save = pd.Series([total_vel / time_step])
        tList_save = pd.Series([time_step])
        MdList_save = pd.Series([max(Max_d)])
        MoList_save = pd.Series([max(Max_o)])
    else:
        _empty = pd.Series([0.0])
        rlist_save = dList_save = oList_save = vList_save = tList_save = MdList_save = MoList_save = _empty

    if save_image:
        reward_sheet.cell(row=1, column=i + 1, value=float(rlist_save.iloc[0]))
        distance_sheet.cell(row=1, column=i + 1, value=float(dList_save.iloc[0]))
        orientation_sheet.cell(row=1, column=i + 1, value=float(oList_save.iloc[0]))
        velocity_sheet.cell(row=1, column=i + 1, value=float(vList_save.iloc[0]))
        timestep_sheet.cell(row=1, column=i + 1, value=float(tList_save.iloc[0]))
        max_distance_sheet.cell(row=1, column=i + 1, value=float(MdList_save.iloc[0]))
        max_orientation_sheet.cell(row=1, column=i + 1, value=float(MoList_save.iloc[0]))

        new_row_index = error_sheet.max_row + 1
        for col, Lerror in enumerate(Max_d, start=1):
            error_sheet.cell(row=new_row_index, column=col, value=Lerror)
        for col, x in enumerate(State.x, start=1):
            x_coor_sheet.cell(row=new_row_index, column=col, value=x)
        for col, y in enumerate(State.y, start=1):
            y_coor_sheet.cell(row=new_row_index, column=col, value=y)

        workbook.save(file_path)

if dis_trial:
    print("평균 distance mean (|distance_c| 평균):", sum(dis_trial) / len(dis_trial))

workbook.close()
