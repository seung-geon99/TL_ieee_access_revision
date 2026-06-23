# -*- coding: utf-8 -*-
"""
SAC preview actor 추론 전용 (ac_base_path_tracking_algorithm.py 환경과 동일).
DQN execution.py 구조를 참고. 학습된 actor .h5 만 로드.

경로는 DQN_steer/DQN training.py 의 _path_setup 과 동일 패턴(x, y -> ax, ay).

엑셀: 레퍼런스 웨이포인트(ax, ay), 추종 궤적(x,y), 속도, 횡방향 오차, 방향 오차, 조향각을
시트별로 분리 저장한다.
"""

from __future__ import annotations

import math
import os
import pathlib
import random
import re
import sys

import cubic_spline_planner
import numpy as np
import tensorflow as tf
from openpyxl import Workbook, load_workbook
from tensorflow.keras.models import load_model

# ---------------------------------------------------------------------------
# 실행 옵션 (학습 스크립트와 맞출 것)
# ---------------------------------------------------------------------------
show_animation = True
save_excel = True
n_trials = int(os.environ.get("SAC_EXEC_N_TRIALS", "500"))

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
RESULT_DIR = SCRIPT_DIR / "SAC_preview_result"
WEIGHT_DIR = RESULT_DIR / "weight"

ACTOR_PATH_ENV = "SAC_ACTOR_PATH"
OUTPUT_XLSX = RESULT_DIR / "SAC_preview_execution_log.xlsx"

dt = 0.1
target_vel = 80 / 3.6
seed = 42
Kp = 0.2
ki = 0.1
kd = 0.1
noise_Var = 1e-2

L = 3.0
timestep = 500
max_steer = np.radians(40.0)

#hknu-a
preview_dis = 1.0
preview_tp = 0.35
preview_arc_cap_m = 10.0

# seoul-b
preview_dis = 2.0  # 기준 전방 호 길이 [m] (ds 누적으로 인덱스 증가)
preview_tp = 0.35  # v에 곱하는 시간 스케일 [s] (기존 1.0 → 단축)
preview_arc_cap_m = 20.0  # 경로상으로 이 이상 앞은 보지 않음 [m]; None 이면 캡 없음

sys.path.append(str(pathlib.Path(__file__).parent.parent.parent))

import matplotlib

matplotlib.use("TkAgg" if show_animation else "Agg")
import matplotlib.pyplot as plt


class States:
    def __init__(self):
        self.x = []
        self.y = []

    def append(self, state):
        self.x.append(state[0])
        self.y.append(state[1])


class kinematic_bicycle_model:
    def __init__(self, x=0.0, y=0.0, yaw=0.0, v=0.0, noiseVar=0.0, w=0.0):
        self.x = x
        self.y = y
        self.yaw = yaw
        self.w = w
        self.v = v
        self.front_x = self.x + ((L / 2) * math.cos(self.yaw))
        self.front_y = self.y + ((L / 2) * math.sin(self.yaw))
        self.noiseVar = noiseVar
        self.delta = 0.0

    def update_accel(self, a, delta):
        self.error_x = np.random.normal(loc=0, scale=math.sqrt(self.noiseVar))
        self.error_y = np.random.normal(loc=0, scale=math.sqrt(self.noiseVar))

        beta = np.arctan(0.5 * np.tan(delta))
        self.v = limit_to_range(self.v + a * dt, 10 / 3.6, target_vel)

        self.x += self.v * math.cos(self.yaw + beta) * dt + self.error_x
        self.y += self.v * math.sin(self.yaw + beta) * dt + self.error_y

        self.error_theta = np.random.normal(
            loc=0, scale=math.sqrt(self.noiseVar / 10.0)
        )

        self.w = self.v / L * math.tan(delta) * np.cos(beta)
        self.yaw += self.w * dt + self.error_theta
        self.yaw = normalize_angle_st(self.yaw)

        self.delta = delta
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


# DQN_steer/DQN training.py _path_setup 과 동일 (hknu-a 스타일 변환)
x = [0.00, -4.95, -7.70, -6.40, 0.71, 8.45, 15.66, 25.95, 32.69, 33.32, 27.94, 19.59, 13.63, 8.11, 7.98, 12.16, 21.38, 39.64]
y = [0.00, 3.58, 7.51, 11.94, 20.23, 30.51, 30.94, 22.89, 15.75, 10.13, 2.15, -10.26, -18.48, -32.54, -39.73, -50.39, -64.11, -79.93]

ax = np.asarray([-y_val for y_val in y], dtype=np.float64)
ay = np.asarray(x, dtype=np.float64)



#seoul-b
ax = np.asarray([
    0.00, 6.72, 14.18, 19.61, 25.03, 27.61, 34.01, 39.61, 41.57, 39.41, 39.65,
    50.96, 61.84, 65.82, 70.00, 74.24, 78.42, 83.33, 83.69, 78.75, 79.99, 79.70,
], dtype=np.float64)
ay = np.asarray([
    0.00, -1.42, -0.41, 5.28, 10.97, 20.46, 25.06, 22.89, 17.73, 12.67, 7.27,
    -4.06, -12.32, -22.41, -27.01, -28.07, -26.71, -23.05, -17.29, -7.81, 7.59, 27.18,
], dtype=np.float64)
cx, cy, cyaw, _, _ = cubic_spline_planner.calc_spline_course(
    ax.tolist(), ay.tolist(), ds=0.1
)
cx = np.array(cx)
cy = np.array(cy)
cyaw = np.array(cyaw)


def build_curvature(cx_arr, cy_arr):
    dx = np.gradient(cx_arr)
    dy = np.gradient(cy_arr)
    ddx = np.gradient(dx)
    ddy = np.gradient(dy)
    denom = (dx * dx + dy * dy) ** 1.5 + 1e-8
    return (dx * ddy - dy * ddx) / denom


ck = build_curvature(cx, cy)


def nearest_index(px, py):
    rx = cx - px
    ry = cy - py
    d = np.hypot(rx, ry)
    ind = int(np.argmin(d))
    return ind, float(d[ind])


def signed_lateral_error(px, py, idx):
    dx = px - cx[idx]
    dy = py - cy[idx]
    normal_x = -math.sin(cyaw[idx])
    normal_y = math.cos(cyaw[idx])
    return dx * normal_x + dy * normal_y


def heading_error(yaw, idx):
    return normalize_angle_st(yaw - cyaw[idx])


def get_preview_indices(idx, v):
    ds = np.mean(np.hypot(np.diff(cx), np.diff(cy))) + 1e-8

    d0 = preview_dis + v * (0.5 * preview_tp)
    d1 = preview_dis + v * (1.5 * preview_tp)
    if preview_arc_cap_m is not None and preview_arc_cap_m > 0:
        d0 = min(d0, 0.35 * preview_arc_cap_m)
        d1 = min(d1, preview_arc_cap_m)

    i0 = idx + max(1, int(d0 / ds))
    i1 = idx + max(2, int(d1 / ds))

    i0 = min(i0, len(cx) - 1)
    i1 = min(i1, len(cx) - 1)

    if i1 <= i0:
        i1 = min(i0 + 5, len(cx) - 1)

    return np.arange(i0, i1 + 1)


def preview_state(state_main):
    idx, _ = nearest_index(state_main.x, state_main.y)

    ed = signed_lateral_error(state_main.x, state_main.y, idx)
    ealpha = heading_error(state_main.yaw, idx)
    c0 = ck[idx]

    p_idx = get_preview_indices(idx, state_main.v)

    taus = np.linspace(0.5 * preview_tp, 1.5 * preview_tp, len(p_idx))
    weights = np.exp(-taus)
    weights = weights / (np.sum(weights) + 1e-8)

    ealpha_list = []
    ep_list = []

    cp = np.sum(weights * ck[p_idx])

    for ii, tau in zip(p_idx, taus):
        ealpha_i = normalize_angle_st(state_main.yaw - cyaw[ii])
        dist_i = np.hypot(cx[ii] - state_main.x, cy[ii] - state_main.y)

        ep_i = (
            ed
            + dist_i * math.sin(ealpha_i)
            - 0.5 * state_main.w * tau
            + 0.5 * cp * (dist_i**2)
        )

        ealpha_list.append(ealpha_i)
        ep_list.append(ep_i)

    ealpha_list = np.array(ealpha_list)
    ep_list = np.array(ep_list)

    ealpha_bar = float(np.sum(weights * ealpha_list))
    ep_bar = float(np.sum(weights * ep_list))

    state_diff = [ep_bar, ed, state_main.w, ealpha_bar, c0, cp]
    return state_diff, idx, ed, ealpha


def accel_cut(aai):
    return 3 if aai >= 3 else aai


def pid_control(kp, ki, kd, target, current, last_error, integral, dt_s):
    error = target - current
    d_error = (error - last_error) / dt_s
    p_term = kp * error
    integral += ki * error * dt_s
    d_term = kd * d_error
    pid_output = p_term + integral + d_term
    return pid_output, error, integral


def car_arr_dis(cx_arr, cy_arr, px, py):
    return float(np.hypot(px - float(cx_arr[-1]), py - float(cy_arr[-1])))


def compute_reward(ed, ep_bar, ealpha_bar):
    return (
        1.0 * math.exp(-5.0 * (ep_bar**2))
        + 1.0 * math.exp(-(ealpha_bar**2))
        - 0.5 * abs(ed)
    )


def RL_step(action_scalar, ai, index, state_main):
    delta = float(np.clip(action_scalar, -1.0, 1.0)) * max_steer
    state_main.update_accel(ai, delta)

    new_state = [state_main.x, state_main.y, state_main.yaw]
    new_state_diff, _, ed, ealpha = preview_state(state_main)

    ep_bar = new_state_diff[0]
    ealpha_bar = new_state_diff[3]

    arr_dis = car_arr_dis(cx, cy, state_main.x, state_main.y)
    done = (index == timestep - 1) or (arr_dis < target_vel * dt)

    reward = compute_reward(ed, ep_bar, ealpha_bar)

    return new_state, new_state_diff, reward, done, ed, ealpha


def resolve_actor_path() -> pathlib.Path:
    env_p = os.environ.get(ACTOR_PATH_ENV, "").strip()
    if env_p:
        p = pathlib.Path(env_p)
        if p.is_file():
            return p.resolve()
        raise FileNotFoundError(f"{ACTOR_PATH_ENV}={env_p} 파일이 없습니다.")

    if not WEIGHT_DIR.is_dir():
        raise FileNotFoundError(f"가중치 폴더가 없습니다: {WEIGHT_DIR}")

    actors = list(WEIGHT_DIR.glob("SAC_preview_*_actor.h5"))
    if not actors:
        raise FileNotFoundError(
            f"{WEIGHT_DIR} 에 SAC_preview_*_actor.h5 가 없습니다. "
            f"또는 {ACTOR_PATH_ENV} 로 actor .h5 경로를 지정하세요."
        )

    def ep_key(path: pathlib.Path) -> int:
        m = re.search(r"ep=(\d+)", path.name)
        return int(m.group(1)) if m else -1

    return max(actors, key=ep_key)


def actor_deterministic_action(actor, state_diff):
    s = np.reshape(state_diff, [1, 6]).astype(np.float32)
    mu, _ = actor(s, training=False)
    return float(np.clip(mu.numpy()[0, 0], -1.0, 1.0))


def main():
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

    actor_path = resolve_actor_path()
    print(f"[SAC] actor 로드: {actor_path}")
    actor = load_model(str(actor_path), compile=False)

    State = States()

    sheet_names = [
        "reward mean",
        "distance mean",
        "orientation error mean",
        "avg velocity mean",
        "total timestep",
        "reference_path_ax",
        "reference_path_ay",
        "tracking_path_x",
        "tracking_path_y",
        "velocity_m_s",
        "lateral_error_m",
        "orientation_error_rad",
        "steering_angle_deg",
    ]

    if save_excel:
        if OUTPUT_XLSX.exists():
            OUTPUT_XLSX.unlink()
        wb = Workbook()
        wb.active.title = sheet_names[0]
        for name in sheet_names[1:]:
            wb.create_sheet(title=name)
        wb.save(OUTPUT_XLSX)

    workbook = load_workbook(OUTPUT_XLSX)
    sh = {n: workbook[n] for n in sheet_names}

    for col, val in enumerate(ax, start=1):
        sh["reference_path_ax"].cell(row=1, column=col, value=float(val))
    for col, val in enumerate(ay, start=1):
        sh["reference_path_ay"].cell(row=1, column=col, value=float(val))

    dis_trial = []

    for trial in range(n_trials):
        state_dqn = kinematic_bicycle_model(
            x=0.0, y=0.0, yaw=cyaw[0], v=10 / 3.6, noiseVar=noise_Var, w=0
        )
        total_reward = 0.0
        total_dis = 0.0
        total_ori = 0.0
        total_vel = 0.0
        Max_d = [0.0]
        Max_o = [0.0]
        State.x = [state_dqn.x]
        State.y = [state_dqn.y]

        error = 0.0
        integral = 0.0
        time_step = 0

        traj_x = []
        traj_y = []
        vel_list = []
        lat_list = []
        ori_list = []
        steer_deg_list = []

        state_diff, _, _, _ = preview_state(state_dqn)

        re = 0.0
        ed = 0.0
        theta_e = 0.0

        for e in range(timestep):
            ai, error, integral = pid_control(
                Kp, ki, kd, target_vel, state_dqn.v, error, integral, dt
            )
            ai = accel_cut(ai)

            a = actor_deterministic_action(actor, state_diff)

            new_state, new_state_diff, re, done, ed, theta_e = RL_step(
                a, ai, e, state_dqn
            )

            traj_x.append(float(state_dqn.x))
            traj_y.append(float(state_dqn.y))
            vel_list.append(float(state_dqn.v))
            lat_list.append(float(ed))
            ori_list.append(float(theta_e))
            steer_deg_list.append(float(np.degrees(state_dqn.delta)))

            state_diff = new_state_diff
            total_reward += re
            total_dis += abs(ed)
            total_ori += abs(theta_e)
            Max_d.append(abs(ed))
            Max_o.append(abs(theta_e))
            total_vel += state_dqn.v
            time_step += 1

            if done:
                print(
                    trial + 1,
                    "번째 트라이얼 점수:",
                    total_reward,
                    " 거리(횡오차 절댓값 누적):",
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

            State.append([state_dqn.x, state_dqn.y])

        total_reward -= re
        total_dis -= abs(ed)
        total_ori -= abs(theta_e)
        if time_step > 0:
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

        col = trial + 1
        if time_step > 0:
            dis_trial.append(sum(Max_d) / time_step)
            r_save = total_reward
            d_save = sum(Max_d) / time_step
            o_save = sum(Max_o) / time_step
            v_save = total_vel / time_step
            t_save = float(time_step)
        else:
            r_save = d_save = o_save = v_save = t_save = 0.0

        if save_excel:
            sh["reward mean"].cell(row=1, column=col, value=float(r_save))
            sh["distance mean"].cell(row=1, column=col, value=float(d_save))
            sh["orientation error mean"].cell(row=1, column=col, value=float(o_save))
            sh["avg velocity mean"].cell(row=1, column=col, value=float(v_save))
            sh["total timestep"].cell(row=1, column=col, value=float(t_save))

            row_base = trial + 2
            for c, val in enumerate(traj_x, start=1):
                sh["tracking_path_x"].cell(row=row_base, column=c, value=val)
            for c, val in enumerate(traj_y, start=1):
                sh["tracking_path_y"].cell(row=row_base, column=c, value=val)
            for c, val in enumerate(vel_list, start=1):
                sh["velocity_m_s"].cell(row=row_base, column=c, value=val)
            for c, val in enumerate(lat_list, start=1):
                sh["lateral_error_m"].cell(row=row_base, column=c, value=val)
            for c, val in enumerate(ori_list, start=1):
                sh["orientation_error_rad"].cell(row=row_base, column=c, value=val)
            for c, val in enumerate(steer_deg_list, start=1):
                sh["steering_angle_deg"].cell(row=row_base, column=c, value=val)

            workbook.save(OUTPUT_XLSX)

    if dis_trial:
        print(
            "평균 distance mean (|lateral error| 평균의 트라이얼 평균):",
            sum(dis_trial) / len(dis_trial),
        )

    workbook.close()
    print(f"엑셀 저장: {OUTPUT_XLSX}")


if __name__ == "__main__":
    main()
