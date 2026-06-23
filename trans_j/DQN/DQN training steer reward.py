# -*- coding: utf-8 -*-
"""
DQN 조향 학습 — 조향 각 이산 간격 1도 고정.
조향 변화량 보상 패널티 적용: r_k = -d_k - steer_reward_lambda * |delta_k - delta_(k-1)|

  실행:
    python3 "DQN training steer reward.py"

결과는 DQN_reward_steer/steer1 폴더에 저장.
  - 엑셀 `Steering_angle_deg`: 타임스텝별 명령 조향각 [deg] (-40~40 근처 이산값).
  - `Steering_deltas_deg`: 직전 스텝 대비 조향 변화량 [deg].
  - 에피소드마다 **같은 플롯 창**에 궤적을 갱신해 진행 확인 (PNG 저장 없음). 서버/배치는 `--headless`.
"""

import argparse
import cubic_spline_planner
import gc
import math
import os
import pathlib
import pickle
import random
import sys
from typing import Optional

import numpy as np
import pandas as pd
import tensorflow as tf
from collections import deque

# 조향 이산 간격(도) 고정값.
DEG_STEP = 1.0


def _configure_tf_gpu_memory() -> None:
    """GPU 설정 (프로세스당 1회). memory_growth 로 필요한 만큼만 사용."""
    try:
        gpus = tf.config.list_physical_devices("GPU")
        if not gpus:
            return
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except (ValueError, RuntimeError):
                pass
    except Exception:
        pass


_configure_tf_gpu_memory()
from openpyxl import Workbook, load_workbook
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.models import Sequential

sys.path.append(str(pathlib.Path(__file__).parent.parent.parent))

gc.collect()

# ---------------------------------------------------------------------------
# 기본 하이퍼파라미터 (run_training 안에서도 동일 값 사용)
# ---------------------------------------------------------------------------
rho = 0.1
lamda = 0.99
# 조향 변화량 보상 패널티 계수(lambda_s). 단위: rad 기준.
# reward = -distance - steer_reward_lambda * abs(current_delta - previous_delta)
steer_reward_lambda = 0.5
eps_init = 0.1
eps_decay = 0.99
batch_siz = 64
n_episode = 1001
dt = 0.1
target_vel = 80 / 3.6
seed = 42
Kp = 0.2
ki = 0.1
kd = 0.1
t_up = 100
noise_Var = 1e-2  # 10^-2 = 0.01 (kinematic_bicycle_model 위치·자세 노이즈 분산 스케일)
L = 3

BASE_DIR = pathlib.Path(__file__).resolve().parent
# 결과 저장 루트 (steer1 폴더가 이 아래에 생성됨)
OUTPUT_DIR = BASE_DIR / "DQN_reward_steer"

# 알려진 간격(도) → 출력 폴더명 (DQN_steer 아래)
DEG_TO_FOLDER = {
    4.0: "steer4",
    2.0: "steer2",
    1.0: "steer1",
    0.5: "steer05",
    0.2: "steer02",
}


def folder_name_for_deg_step(deg_step: float) -> str:
    """조향 간격(도)에 대응하는 steer* 폴더 이름."""
    key = round(deg_step, 6)
    for k, name in DEG_TO_FOLDER.items():
        if abs(key - k) < 1e-6:
            return name
    # 미리 정의되지 않은 간격: steer_1p25 형태
    s = f"{deg_step:g}".replace(".", "p")
    return f"steer_{s}"


def build_steering_grids(deg_step_deg: float):
    """
    조향 이산값: -40° ~ +40° (끝점 포함), 간격 deg_step_deg.
    예: 1° → -40,-39,…,40 / 0.5° → -40,-39.5,…,40

    반환:
      angles_deg — 인덱스 i와 1:1 대응 [deg] (엑셀 저장)
      delta_rad — 동일 순서 [rad] (학습·차량 모델)
    """
    if deg_step_deg <= 0:
        raise ValueError("deg_step_deg must be positive")
    n = int(round(80.0 / deg_step_deg)) + 1
    angles_deg = [-40.0 + i * deg_step_deg for i in range(n)]
    angles_deg[0] = -40.0
    angles_deg[-1] = 40.0
    # 격자에 맞춰 반올림 (엑셀에 -39.499999 대신 -39.5 등)
    step = deg_step_deg
    rnd = 6 if step < 1 else 4
    angles_deg = [
        round(round(a / step) * step, rnd) for a in angles_deg
    ]
    angles_deg[0] = -40.0
    angles_deg[-1] = 40.0
    delta_rad = [math.radians(a) for a in angles_deg]
    return angles_deg, delta_rad


def _path_setup():
    """경로 생성 및 cx, cy, cyaw (스플라인)."""
    
    # hknu-a
    # x = [0.00, 36.40, 46.42, 15.65, -6.80, -22.83, -21.30, -10.87]
    # y = [0.00, 15.99, 3.94, -15.00, -32.12, -52.13, -70.80, -88.77]
    # ax = [-y_val for y_val in y]
    # ay = x
    
    # seoul-a
    # ax = [0.00, 14.55, 25.04, 30.96, 32.33, 31.51, 26.52, 26.65, 31.86, 38.11, 43.32, 47.85, 53.00, 57.60, 62.49, 69.55, 73.66, 74.46, 71.64, 63.67, 54.57, 49.91, 48.92, 48.42]
    # ay = [0.00, -1.23, -0.76, 2.24, 7.38, 14.73, 26.13, 32.78, 37.80, 38.08, 32.60, 30.69, 29.09, 23.87, 18.48, 19.18, 22.17, 28.04, 33.82, 43.44, 50.72, 58.83, 66.41, 73.09]

    # # 좌표를 오른쪽으로 45도 회전.
    # coordinates = np.array([ax, ay])
    # angle_degrees = 45
    # angle_radians = np.radians(angle_degrees)

    # # Define the rotation matrix for 45 degrees rotation to the right (clockwise)
    # rotation_matrix = np.array([[np.cos(angle_radians), np.sin(angle_radians)],
    #                             [-np.sin(angle_radians), np.cos(angle_radians)]])

    # # Apply the rotation matrix to the coordinates
    # rotated_coordinates = np.dot(rotation_matrix, coordinates)

    # # Extract the rotated coordinates
    # ax, ay = rotated_coordinates

    # ax = [0.00, -4.95, -7.70, -6.40, 0.71, 8.45, 15.66, 25.95, 32.69, 33.32, 27.94, 19.59, 13.63, 8.11, 7.98, 12.16, 21.38, 39.64]
    # ay = [0.00, 3.58, 7.51, 11.94, 20.23, 30.51, 30.94, 22.89, 15.75, 10.13, 2.15, -10.26, -18.48, -32.54, -39.73, -50.39, -64.11, -79.93]

    # 기본 실행 경로: seoul-a. 다른 경로를 쓰려면 아래 ax, ay만 교체하면 됩니다.
    ax = [0.00, 14.55, 25.04, 30.96, 32.33, 31.51, 26.52, 26.65, 31.86, 38.11, 43.32, 47.85, 53.00, 57.60, 62.49, 69.55, 73.66, 74.46, 71.64, 63.67, 54.57, 49.91, 48.92, 48.42]
    ay = [0.00, -1.23, -0.76, 2.24, 7.38, 14.73, 26.13, 32.78, 37.80, 38.08, 32.60, 30.69, 29.09, 23.87, 18.48, 19.18, 22.17, 28.04, 33.82, 43.44, 50.72, 58.83, 66.41, 73.09]

    # 좌표를 오른쪽으로 45도 회전.
    coordinates = np.array([ax, ay])
    angle_degrees = 45
    angle_radians = np.radians(angle_degrees)
    rotation_matrix = np.array([[np.cos(angle_radians), np.sin(angle_radians)],
                                [-np.sin(angle_radians), np.cos(angle_radians)]])
    rotated_coordinates = np.dot(rotation_matrix, coordinates)
    ax, ay = rotated_coordinates
    # hknu-a
    x = [0.00, 36.40, 46.42, 15.65, -6.80, -22.83, -21.30, -10.87]
    y = [0.00, 15.99, 3.94, -15.00, -32.12, -52.13, -70.80, -88.77]
    ax = [-y_val for y_val in y]
    ay = x
    cx, cy, cyaw,_,_ = cubic_spline_planner.calc_spline_course(ax, ay, ds=0.1)
    return cx, cy, cyaw


class States:
    def __init__(self):
        self.x = []
        self.y = []

    def append(self, state):
        self.x.append(state[0])
        self.y.append(state[1])


class kinematic_bicycle_model:
    def __init__(self, x=0.0, y=0.0, yaw=0.0, v=0.0, noiseVar=noise_Var, w=0):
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
        # beta = np.arctan(1 / 2 * np.tan(delta))
        beta=0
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


def make_tran_diff_dis(cx, cy, cyaw):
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

    return tran_diff_dis


def car_arr_dis(cx, cy, x, y):
    """차량 중심 (x,y) ~ 경로 종점 (cx[-1], cy[-1]) 유클리드 거리 [m]."""
    return float(np.hypot(x - float(cx[-1]), y - float(cy[-1])))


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


def deep_network(state_dim, action_dim):
    mlp = Sequential()
    mlp.add(Input(shape=(state_dim,)))
    mlp.add(Dense(32, activation="relu"))
    mlp.add(Dense(32, activation="relu"))
    mlp.add(Dense(action_dim, activation="linear"))
    mlp.compile(loss="mse", optimizer="Adam")
    return mlp


def run_training(
    deg_step_deg: float,
    base_dir: Optional[pathlib.Path] = None,
    show_plot: bool = True,
    save_image: bool = True,
):
    """
    단일 조향 이산 간격(도)에 대해 학습 1회 실행.
    """
    import matplotlib

    if show_plot:
        for _backend in (
            os.environ.get("MPLBACKEND"),
            "TkAgg",
            "Qt5Agg",
            "QtAgg",
        ):
            if not _backend:
                continue
            try:
                matplotlib.use(_backend, force=True)
                break
            except Exception:
                continue
    import matplotlib.pyplot as plt

    base_dir = base_dir or BASE_DIR
    sub = folder_name_for_deg_step(deg_step_deg)
    out_root = base_dir / sub
    out_root.mkdir(parents=True, exist_ok=True)
    weight_dir = out_root / "weight"
    buffer_dir = out_root / "buffer"
    weight_dir.mkdir(exist_ok=True)
    buffer_dir.mkdir(exist_ok=True)

    file_tag = f"DQN_{sub}_step{deg_step_deg:g}deg_steerRewardLam{steer_reward_lambda:g}"
    file_path = out_root / f"{file_tag}.xlsx"

    # 재실행 시 기존 결과 덮어쓰기 (엑셀·가중치·버퍼)
    if file_path.exists():
        file_path.unlink()
    for p in list(weight_dir.glob("*.h5")):
        try:
            p.unlink()
        except OSError:
            pass
    for p in list(buffer_dir.glob("*.pkl")):
        try:
            p.unlink()
        except OSError:
            pass

    Delta_deg, Delta = build_steering_grids(deg_step_deg)
    act_len = len(Delta)
    timestep = 500

    cx, cy, cyaw = _path_setup()
    tran_diff_dis = make_tran_diff_dis(cx, cy, cyaw)

    def RL_step_wrapped(action, ai, index, state_main, prev_delta):
        actions = [Delta[i] for i in range(act_len)]
        delta = actions[action]
        state_main.update_accel(ai, delta)
        new_state = [state_main.x, state_main.y, state_main.yaw]

        n_state_diff, base_reward, distance_c, arr_ind, theta_e = tran_diff_dis(state_main)

        # --------------------------------------------------
        # 조향 변화량 패널티 보상식
        # r_k = -d_k - lambda_s * |delta_k - delta_(k-1)|
        # delta 단위는 rad 입니다.
        # --------------------------------------------------
        steer_change = abs(delta - prev_delta)
        steer_change_penalty = steer_reward_lambda * steer_change
        reward = base_reward - steer_change_penalty

        arr_dis = car_arr_dis(cx, cy, state_main.x, state_main.y)
        # H-DQN과 동일: 타임아웃 또는 종점까지 거리 < 목표속도*dt (한 스텝 분량 근접)
        done = (index == timestep - 1) or (arr_dis < target_vel * dt)
        return (
            new_state,
            n_state_diff,
            reward,
            done,
            distance_c,
            theta_e,
            delta,
            steer_change,
            steer_change_penalty,
        )

    # random.seed(seed)
    # np.random.seed(seed)
    # tf.random.set_seed(seed)

    D = deque(maxlen=3000)
    model = deep_network(5, act_len)
    model_target = deep_network(5, act_len)

    State = States()
    target_n = 0

    def model_learning():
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
                target[i][action[i]] += rho * (
                    (reward[i] + lamda * np.amax(target1[i])) - target[i][action[i]]
                )
        model.fit(state_diff, target, batch_size=batch_siz, epochs=1, verbose=0)

    sheets = [
        "reward mean",
        "distance mean",
        "orientation error mean",
        "avg velocity mean",
        "total timestep",
        "Max Distance",
        "Max Orientaion",
        "steering delta mean",
        "steering delta max",
        "steering reward penalty mean",
        "steering reward penalty sum",
        "Steering_reward_penalty",
        "Lateral_Errors",
        "Steering_angle_deg",
        "Steering_deltas_deg",
        "x_coor_snap",
        "y_coor_snap",
    ]
    wb_new = Workbook()
    wb_new.active.title = sheets[0]
    for name in sheets[1:]:
        wb_new.create_sheet(title=name)
    wb_new.save(file_path)

    workbook = load_workbook(file_path)

    reward_sheet = workbook["reward mean"]
    distance_sheet = workbook["distance mean"]
    orientation_sheet = workbook["orientation error mean"]
    velocity_sheet = workbook["avg velocity mean"]
    timestep_sheet = workbook["total timestep"]
    max_distance_sheet = workbook["Max Distance"]
    max_orientation_sheet = workbook["Max Orientaion"]
    steer_delta_mean_sheet = workbook["steering delta mean"]
    steer_delta_max_sheet = workbook["steering delta max"]
    steer_penalty_mean_sheet = workbook["steering reward penalty mean"]
    steer_penalty_sum_sheet = workbook["steering reward penalty sum"]
    steer_penalty_sheet = workbook["Steering_reward_penalty"]
    error_sheet = workbook["Lateral_Errors"]
    steer_angle_sheet = workbook["Steering_angle_deg"]
    steer_delta_sheet = workbook["Steering_deltas_deg"]
    x_coor_sheet = workbook["x_coor_snap"]
    y_coor_sheet = workbook["y_coor_snap"]

    print(
        f"[{sub}] 조향 간격 {deg_step_deg:g}°, 행동 개수 act_len={act_len}, "
        f"steer_reward_lambda={steer_reward_lambda}, 저장 경로: {out_root}"
    )
    print(
        f"[{sub}] 조향 격자(도) 앞 5개: {Delta_deg[:5]} … 뒤 5개: {Delta_deg[-5:]}"
    )

    plot_fig = None
    plot_ax = None
    live_png = out_root / "live_trajectory.png"
    if show_plot:
        print(
            f"[plot] DISPLAY={os.environ.get('DISPLAY', '(없음)')} "
            f"MPLBACKEND={os.environ.get('MPLBACKEND', '(미설정)')} "
            f"→ matplotlib 백엔드={matplotlib.get_backend()}"
        )
        if matplotlib.get_backend().lower() == "agg":
            print(
                "[plot] 경고: Agg 백엔드라 창이 뜨지 않습니다. "
                "터미널에서 실행하거나: export MPLBACKEND=TkAgg, sudo apt install python3-tk"
            )
        plt.ion()
        # 창 번호·제목: 순차 실행은 sub·간격만, 병렬은 pid까지 달라서 창이 겹치지 않음
        _plot_num = f"DQN_{sub}_{deg_step_deg:g}deg_pid{os.getpid()}"
        _plot_title = f"DQN | {sub} | Δθ={deg_step_deg:g}° | pid={os.getpid()}"
        plot_fig, plot_ax = plt.subplots(figsize=(8, 6), num=_plot_num)
        try:
            mgr = plot_fig.canvas.manager
            if mgr is not None and hasattr(mgr, "set_window_title"):
                mgr.set_window_title(_plot_title)
        except Exception:
            pass
        plot_ax.set_title(_plot_title, fontsize=10)

    for i in range(1, n_episode):
        time_step = 0
        state_dqn = kinematic_bicycle_model(
            x=0.0, y=0.0, yaw=cyaw[0], v=10 / 3.6, noiseVar=noise_Var, w=0
        )
        total_reward = 0
        total_steer_penalty = 0
        total_dis = 0
        total_ori = 0
        total_vel = 0
        Max_d = [0]
        Max_o = [0]
        State.x = [state_dqn.x]
        State.y = [state_dqn.y]
        done = False
        error = 0
        integral = 0
        current_eps = eps_init * (eps_decay ** (i - 1))

        prev_steer_deg = 0.0
        prev_delta = 0.0  # [rad] 이전 타임스텝 조향각. 에피소드 시작은 0 rad로 설정.
        steer_delta_deg_list = []
        steer_cmd_deg_list = []
        steer_penalty_list = []

        for e in range(timestep):
            r = np.random.random()
            ai, error, integral = pid_control(
                Kp, ki, kd, target_vel, state_dqn.v, error, integral, dt
            )
            ai = accel_cut(ai)
            state_diff, _, _, _, _ = tran_diff_dis(state_dqn)

            if r < current_eps:
                a = np.random.randint(0, act_len)
            else:
                q = model.predict(np.reshape(state_diff, [1, 5]), verbose=0)
                a = np.argmax(q[0])

            delta_cmd = Delta[a]
            cmd_deg = Delta_deg[a]
            steer_cmd_deg_list.append(cmd_deg)
            steer_delta_deg_list.append(abs(cmd_deg - prev_steer_deg))
            prev_steer_deg = cmd_deg

            (
                new_state,
                new_state_diff,
                re,
                done,
                distance_c,
                theta_e,
                current_delta,
                steer_change_rad,
                steer_penalty,
            ) = RL_step_wrapped(a, ai, e, state_dqn, prev_delta)

            prev_delta = current_delta
            steer_penalty_list.append(steer_penalty)

            D.append((state_diff, a, re, new_state_diff, done))
            if len(D) > batch_siz:
                model_learning()

            state_diff = new_state_diff
            total_reward += re
            total_steer_penalty += steer_penalty
            total_dis += distance_c
            total_ori += abs(theta_e)
            Max_d.append(abs(distance_c))
            Max_o.append(abs(theta_e))
            total_vel += state_dqn.v
            time_step += 1
            target_n += 1

            if target_n % t_up == 0:
                model_target.set_weights(model.get_weights())

            if done:
                print(
                    f"[{sub}] {i}번째 에피소드 점수:",
                    total_reward,
                    " 거리 차:",
                    total_dis,
                    " total_orien:",
                    total_ori,
                    "[rad]",
                    " steering_penalty_sum:",
                    total_steer_penalty,
                )
                print(
                    "총 타임 스텝:",
                    time_step,
                    " 평균 속도:",
                    total_vel / time_step,
                    " [m/s]",
                )
                wpath = (
                    weight_dir
                    / f"{file_tag}_rho={rho}t_net={t_up}ep={i}.h5"
                )
                model.save(str(wpath))
                with open(
                    buffer_dir / f"{file_tag}_buffer_ep={i}.pkl",
                    "wb",
                ) as f:
                    pickle.dump(D, f)
                break

            State.append(new_state)

        

        # 엑셀용 조향 시퀀스는 스텝 수와 동일하게 유지 (pop 하지 않음)
        mean_steer_delta = (
            sum(steer_delta_deg_list) / len(steer_delta_deg_list)
            if steer_delta_deg_list
            else 0.0
        )
        max_steer_delta = max(steer_delta_deg_list) if steer_delta_deg_list else 0.0
        mean_steer_penalty = (
            sum(steer_penalty_list) / len(steer_penalty_list)
            if steer_penalty_list
            else 0.0
        )

        # 에피소드 종료 시: 생성한 Axes에 직접 그려야 창이 갱신됨 (plt.cla만 쓰면 다른 Figure에 그릴 수 있음)
        if show_plot and plot_ax is not None and plot_fig is not None:
            plot_ax.clear()
            plot_ax.plot(cx, cy, "k", label="course")
            plot_ax.plot(State.x, State.y, "-b", label="trajectory_st")
            plot_ax.axis("equal")
            plot_ax.grid(True)
            plot_ax.set_xlabel("X[m]")
            plot_ax.set_ylabel("Y[m]")
            plot_ax.set_title(
                f"{_plot_title} | ep {i} | steps {time_step}",
                fontsize=9,
            )
            plot_ax.legend(loc="upper right", fontsize=8)
            plot_fig.canvas.draw_idle()
            plot_fig.canvas.flush_events()
            plt.pause(0.001)
        elif not show_plot:
            fig_png, ax_png = plt.subplots(figsize=(8, 6))
            ax_png.plot(cx, cy, "k", label="course")
            ax_png.plot(State.x, State.y, "-b", label="trajectory_st")
            ax_png.axis("equal")
            ax_png.grid(True)
            ax_png.set_xlabel("X[m]")
            ax_png.set_ylabel("Y[m]")
            ax_png.set_title(f"{sub} Δθ={deg_step_deg:g}° ep{i}", fontsize=10)
            fig_png.savefig(live_png, dpi=120, bbox_inches="tight")
            plt.close(fig_png)

        rlist_save = pd.Series([sum(Max_d) / time_step])
        dList_save = pd.Series([sum(Max_d) / time_step])
        oList_save = pd.Series([sum(Max_o) / time_step])
        vList_save = pd.Series([total_vel / time_step])
        tList_save = pd.Series([time_step])
        MdList_save = pd.Series([max(Max_d)])
        MoList_save = pd.Series([max(Max_o)])
        sd_mean_save = pd.Series([mean_steer_delta])
        sd_max_save = pd.Series([max_steer_delta])
        sp_mean_save = pd.Series([mean_steer_penalty])
        sp_sum_save = pd.Series([total_steer_penalty])

        if save_image:
            reward_sheet.cell(row=1, column=i + 1, value=float(rlist_save.iloc[0]))
            distance_sheet.cell(row=1, column=i + 1, value=float(dList_save.iloc[0]))
            orientation_sheet.cell(row=1, column=i + 1, value=float(oList_save.iloc[0]))
            velocity_sheet.cell(row=1, column=i + 1, value=float(vList_save.iloc[0]))
            timestep_sheet.cell(row=1, column=i + 1, value=float(tList_save.iloc[0]))
            max_distance_sheet.cell(row=1, column=i + 1, value=float(MdList_save.iloc[0]))
            max_orientation_sheet.cell(row=1, column=i + 1, value=float(MoList_save.iloc[0]))
            steer_delta_mean_sheet.cell(row=1, column=i + 1, value=float(sd_mean_save.iloc[0]))
            steer_delta_max_sheet.cell(row=1, column=i + 1, value=float(sd_max_save.iloc[0]))
            steer_penalty_mean_sheet.cell(row=1, column=i + 1, value=float(sp_mean_save.iloc[0]))
            steer_penalty_sum_sheet.cell(row=1, column=i + 1, value=float(sp_sum_save.iloc[0]))

            new_row_index = error_sheet.max_row + 1
            for col, Lerror in enumerate(Max_d, start=1):
                error_sheet.cell(row=new_row_index, column=col, value=Lerror)
            for col, sang in enumerate(steer_cmd_deg_list, start=1):
                steer_angle_sheet.cell(row=new_row_index, column=col, value=sang)
            for col, sd in enumerate(steer_delta_deg_list, start=1):
                steer_delta_sheet.cell(row=new_row_index, column=col, value=sd)
            for col, sp in enumerate(steer_penalty_list, start=1):
                steer_penalty_sheet.cell(row=new_row_index, column=col, value=sp)
            for col, x in enumerate(State.x, start=1):
                x_coor_sheet.cell(row=new_row_index, column=col, value=x)
            for col, y in enumerate(State.y, start=1):
                y_coor_sheet.cell(row=new_row_index, column=col, value=y)

            workbook.save(file_path)

    if show_plot and plot_fig is not None:
        try:
            plt.close(plot_fig)
        except Exception:
            pass

    workbook.close()
    print(f"[{sub}] 학습 종료. 엑셀: {file_path}")


def parse_args():
    p = argparse.ArgumentParser(
        description="조향 각 이산 간격 1도 고정 DQN 학습."
    )
    p.add_argument(
        "--base-dir",
        type=str,
        default=str(OUTPUT_DIR),
        help=f"steer1 폴더가 생성될 기본 경로 (기본: {OUTPUT_DIR})",
    )
    p.add_argument(
        "--headless",
        action="store_true",
        help="디스플레이 없이 실행 (플롯 창 없음, Matplotlib Agg). 서버/SSH 권장.",
    )
    return p.parse_args()


def main():
    args = parse_args()
    # matplotlib이 처음 로드되기 전에 백엔드 지정 (플롯 창용)
    if args.headless:
        os.environ["MPLBACKEND"] = "Agg"
    else:
        os.environ.setdefault("MPLBACKEND", "TkAgg")
    show_plot = not args.headless
    base = pathlib.Path(args.base_dir).resolve()

    print(f"[run] deg_step = {DEG_STEP:g}° 시작")
    run_training(
        DEG_STEP,
        base,
        show_plot=show_plot,
        save_image=True,
    )
    print(f"[run] deg_step = {DEG_STEP:g}° 완료")


if __name__ == "__main__":
    main()