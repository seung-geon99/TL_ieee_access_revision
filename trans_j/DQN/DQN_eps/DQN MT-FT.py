# -*- coding: utf-8 -*-
"""
DQN 미세 조정 (MT-FT): 사전 학습 신경망만 로드, 리플레이는 비운 상태에서 시작.

그리드 18개 (seoul-a / hknu-b × noiseVar 1e-1,1e-2,1e-3 × eps_init 0.1,0.05,0.2).
기본은 18개 전부 프로세스 풀에 제출(동시 개수는 GPU/CPU에 따라 상한). 순차는 --sequential.
seoul-a 웨이포인트는 시계 방향 45° 회전 후 스플라인.
기본(디스플레이 있음): 6×3 한 창에 18개 서브플롯으로 궤적 갱신. 끄려면 --no-dashboard 또는 --headless.

  기본:  python3 "DQN MT-FT.py"  → 18개 병렬 + 대시보드(디스플레이 있을 때)
  순차:  python3 "DQN MT-FT.py" --sequential
  서버:  python3 "DQN MT-FT.py" --headless
  VRAM:  python3 "DQN MT-FT.py" --gpu-memory-mib 2048
         python3 "DQN MT-FT.py" --gpu-mem-percent 8
  CPU:   python3 "DQN MT-FT.py" --cpu
         또는 DQN_USE_CPU=1 python3 "DQN MT-FT.py"

결과 엑셀: DQN_eps/finetune_results/ (파일명에 경로·noiseVar·eps·MT-FT 포함)
사전학습: DQN_steer/hknu(a)/steer1/weight … ep=1000.h5
"""

from __future__ import annotations

import argparse
import gc
import math
import multiprocessing
import os
import pathlib
import pickle
import random
import subprocess
import sys
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import queue as queue_module
from itertools import product
from typing import Any, Optional


def _early_force_cpu_if_requested() -> None:
    """TensorFlow import 전에 호출: GPU 숨김 → CPU만 사용."""
    if "--cpu" in sys.argv:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        return
    v = os.environ.get("DQN_USE_CPU", "").strip().lower()
    if v in ("1", "true", "yes", "on"):
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


_early_force_cpu_if_requested()

import cubic_spline_planner
import numpy as np
import pandas as pd
import tensorflow as tf
from collections import deque
from openpyxl import Workbook, load_workbook
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam

sys.path.append(str(pathlib.Path(__file__).parent.parent.parent))

gc.collect()

# ---------------------------------------------------------------------------
# 경로 / 사전학습
# ---------------------------------------------------------------------------
SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
OUT_RESULTS = SCRIPT_DIR / "finetune_results"
PRETRAIN_WEIGHT = pathlib.Path(
    "/media/yang/D/ubuntu/revision/trans_j/DQN/DQN_steer/hknu(a)/steer1/weight/"
    "DQN_steer1_step1deg_rho=0.1t_net=100ep=1000.h5"
)

rho = 0.05
lamda = 0.99
eps_decay = 0.99
batch_siz = 64
n_episode = 1000
dt = 0.1
target_vel = 80 / 3.6
seed = 42
Kp = 0.2
ki = 0.1
kd = 0.1
t_up = 100
L = 3
timestep = 500

NOISE_VARS = (1e-1, 1e-2, 1e-3)
EPS_INITS = (0.1, 0.05, 0.2)
PATH_KEYS = ("seoul-a", "hknu-b")

MODE_TAG = "MT-FT"


def _nvidia_total_vram_mib() -> Optional[int]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        )
        return int(out.strip().split("\n")[0])
    except Exception:
        return None


def _configure_tf_gpu_memory() -> None:
    try:
        gpus = tf.config.list_physical_devices("GPU")
        if not gpus:
            return
        limit_mb = os.environ.get("DQN_GPU_MEMORY_LIMIT_MB")
        if limit_mb and limit_mb.strip():
            lim = max(256, int(limit_mb.strip()))
            try:
                tf.config.experimental.set_virtual_device_configuration(
                    gpus[0],
                    [
                        tf.config.experimental.VirtualDeviceConfiguration(
                            memory_limit=lim
                        )
                    ],
                )
            except Exception:
                try:
                    tf.config.set_logical_device_configuration(
                        gpus[0],
                        [tf.config.LogicalDeviceConfiguration(memory_limit=lim)],
                    )
                except Exception:
                    for gpu in gpus:
                        try:
                            tf.config.experimental.set_memory_growth(gpu, True)
                        except (ValueError, RuntimeError):
                            pass
            return
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except (ValueError, RuntimeError):
                pass
    except Exception:
        pass


_configure_tf_gpu_memory()


def seoul_a_waypoints_rotate_cw45(ax, ay):
    """seoul-a 원시 웨이포인트를 시계 방향 45° 회전 (원 스크립트와 동일 행렬)."""
    coordinates = np.array([ax, ay], dtype=np.float64)
    angle_degrees = 45
    angle_radians = np.radians(angle_degrees)
    rotation_matrix = np.array(
        [
            [np.cos(angle_radians), np.sin(angle_radians)],
            [-np.sin(angle_radians), np.cos(angle_radians)],
        ]
    )
    rotated_coordinates = np.dot(rotation_matrix, coordinates)
    ax_r, ay_r = rotated_coordinates[0], rotated_coordinates[1]
    return ax_r.tolist(), ay_r.tolist()


def spline_for_path(path_key: str):
    if path_key == "seoul-a":
        ax = [
            0.00, 14.55, 25.04, 30.96, 32.33, 31.51, 26.52, 26.65, 31.86, 38.11,
            43.32, 47.85, 53.00, 57.60, 62.49, 69.55, 73.66, 74.46, 71.64, 63.67,
            54.57, 49.91, 48.92, 48.42,
        ]
        ay = [
            0.00, -1.23, -0.76, 2.24, 7.38, 14.73, 26.13, 32.78, 37.80, 38.08,
            32.60, 30.69, 29.09, 23.87, 18.48, 19.18, 22.17, 28.04, 33.82, 43.44,
            50.72, 58.83, 66.41, 73.09,
        ]
        ax, ay = seoul_a_waypoints_rotate_cw45(ax, ay)
    elif path_key == "hknu-b":
        x = [
            0.00, -4.95, -7.70, -6.40, 0.71, 8.45, 15.66, 25.95, 32.69, 33.32,
            27.94, 19.59, 13.63, 8.11, 7.98, 12.16, 21.38, 39.64,
        ]
        y = [
            0.00, 3.58, 7.51, 11.94, 20.23, 30.51, 30.94, 22.89, 15.75, 10.13,
            2.15, -10.26, -18.48, -32.54, -39.73, -50.39, -64.11, -79.93,
        ]
        ax = [-y_val for y_val in y]
        ay = x
    else:
        raise ValueError(path_key)

    cx, cy, cyaw, _, _ = cubic_spline_planner.calc_spline_course(ax, ay, ds=0.1)
    return np.array(cx), np.array(cy), np.array(cyaw)


def build_delta_grids():
    """steer1: 1° 간격 -40°~40° → 81개."""
    Delta_deg = [float(d - 40) for d in range(81)]
    Delta = [math.radians(d) for d in Delta_deg]
    return Delta_deg, Delta


def make_tran_diff_dis(cx, cy, cyaw):
    def tran_diff_dis(state_main):
        rx = np.array(cx) - state_main.front_x
        ry = np.array(cy) - state_main.front_y
        d_front = np.hypot(rx, ry)
        ind_f = int(np.argmin(d_front))
        xe = np.cos(state_main.yaw) * rx[ind_f] + np.sin(state_main.yaw) * ry[ind_f]
        ye = -np.sin(state_main.yaw) * rx[ind_f] + np.cos(state_main.yaw) * ry[ind_f]
        theta_e = normalize_angle_st(cyaw[ind_f] - state_main.yaw)
        n_state_diff = [xe, ye, theta_e, state_main.w, state_main.v / target_vel]
        rx2 = np.array(cx) - state_main.x
        ry2 = np.array(cy) - state_main.y
        d = np.hypot(rx2, ry2)
        ind = int(np.argmin(d))
        theta_error = normalize_angle_st(cyaw[ind] - state_main.yaw)
        distance_c = -d[ind]
        reward = -d[ind]
        return n_state_diff, reward, distance_c, ind, theta_error

    return tran_diff_dis


def car_arr_dis(cx, cy, x, y):
    return float(np.hypot(x - float(cx[-1]), y - float(cy[-1])))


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

    def update_accel(self, a, delta):
        self.error_x = np.random.normal(loc=0, scale=math.sqrt(self.noiseVar))
        self.error_y = np.random.normal(loc=0, scale=math.sqrt(self.noiseVar))
        beta = 0.0
        self.v = limit_to_range(self.v + a * dt, 10 / 3.6, target_vel)
        self.x += self.v * math.cos(self.yaw + beta) * dt + self.error_x
        self.y += self.v * math.sin(self.yaw + beta) * dt + self.error_y
        self.error_theta = np.random.normal(
            loc=0, scale=math.sqrt(self.noiseVar / 10.0)
        )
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


def accel_cut(aai):
    return 3 if aai >= 3 else aai


def pid_control(kp, ki, kd, target, current, last_error, integral, dt_s):
    error = target - current
    d_error = (error - last_error) / dt_s
    p_term = kp * error
    integral += ki * error * dt_s
    d_term = kd * d_error
    return p_term + integral + d_term, error, integral


def excel_basename(path_key: str, noise_var: float, eps_init: float) -> str:
    if noise_var == 0.1:
        nv = "1e-1"
    elif noise_var == 0.01:
        nv = "1e-2"
    elif noise_var == 0.001:
        nv = "1e-3"
    else:
        nv = str(noise_var).replace(".", "p")
    es = str(eps_init).replace(".", "p")
    return f"{MODE_TAG}_{path_key}_noiseVar{nv}_eps{es}.xlsx"


def _short_nv_eps(noise_var: float, eps_init: float) -> tuple[str, str]:
    if noise_var == 0.1:
        nv_s = "1e-1"
    elif noise_var == 0.01:
        nv_s = "1e-2"
    elif noise_var == 0.001:
        nv_s = "1e-3"
    else:
        nv_s = str(noise_var)
    es_s = str(eps_init)
    return nv_s, es_s


def run_finetune_job(
    path_key: str,
    noise_var: float,
    eps_init: float,
    show_plot: bool,
    save_image: bool,
    job_index: int = 0,
    dashboard_ax: Optional[Any] = None,
    progress_queue: Optional[Any] = None,
) -> None:
    import matplotlib

    use_dashboard_cell = dashboard_ax is not None
    use_progress_q = progress_queue is not None
    if use_progress_q:
        matplotlib.use("Agg")
    elif not show_plot and not use_dashboard_cell:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not PRETRAIN_WEIGHT.is_file():
        raise FileNotFoundError(f"사전학습 가중치 없음: {PRETRAIN_WEIGHT}")

    OUT_RESULTS.mkdir(parents=True, exist_ok=True)
    file_name = excel_basename(path_key, noise_var, eps_init)
    file_path = OUT_RESULTS / file_name

    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

    cx, cy, cyaw = spline_for_path(path_key)
    tran_diff_dis = make_tran_diff_dis(cx, cy, cyaw)
    Delta_deg, Delta = build_delta_grids()
    act_len = len(Delta)

    model = load_model(str(PRETRAIN_WEIGHT), compile=False)
    model.compile(loss="mse", optimizer=Adam())
    model_target = load_model(str(PRETRAIN_WEIGHT), compile=False)
    model_target.compile(loss="mse", optimizer=Adam())

    D = deque(maxlen=3000)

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

    def RL_step_wrapped(action, ai, index, state_main):
        delta = Delta[action]
        state_main.update_accel(ai, delta)
        new_state = [state_main.x, state_main.y, state_main.yaw]
        n_state_diff, reward, distance_c, _, theta_e = tran_diff_dis(state_main)
        arr_dis = car_arr_dis(cx, cy, state_main.x, state_main.y)
        done = (index == timestep - 1) or (arr_dis < target_vel * dt)
        return new_state, n_state_diff, reward, done, distance_c, theta_e

    if file_path.exists():
        file_path.unlink()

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
    error_sheet = workbook["Lateral_Errors"]
    steer_angle_sheet = workbook["Steering_angle_deg"]
    steer_delta_sheet = workbook["Steering_deltas_deg"]
    x_coor_sheet = workbook["x_coor_snap"]
    y_coor_sheet = workbook["y_coor_snap"]

    State = States()
    target_n = 0

    print(
        f"[{MODE_TAG}] 시작 path={path_key} noiseVar={noise_var} eps_init={eps_init} → {file_path}"
    )

    for i in range(1, n_episode + 1):
        time_step = 0
        state_dqn = kinematic_bicycle_model(
            x=0.0, y=0.0, yaw=float(cyaw[0]), v=10 / 3.6, noiseVar=noise_var, w=0
        )
        total_reward = 0.0
        total_dis = 0.0
        total_ori = 0.0
        total_vel = 0.0
        Max_d = [0.0]
        Max_o = [0.0]
        State.x = [state_dqn.x]
        State.y = [state_dqn.y]
        done = False
        error = 0.0
        integral = 0.0
        current_eps = eps_init * (eps_decay ** (i - 1))

        prev_steer_deg = 0.0
        steer_cmd_deg_list = []
        steer_delta_deg_list = []

        re = 0.0
        distance_c = 0.0
        theta_e = 0.0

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
                a = int(np.argmax(q[0]))

            cmd_deg = Delta_deg[a]
            steer_cmd_deg_list.append(cmd_deg)
            steer_delta_deg_list.append(abs(cmd_deg - prev_steer_deg))
            prev_steer_deg = cmd_deg

            new_state, new_state_diff, re, done, distance_c, theta_e = (
                RL_step_wrapped(a, ai, e, state_dqn)
            )

            D.append((state_diff, a, re, new_state_diff, done))
            if len(D) > batch_siz:
                model_learning()

            state_diff = new_state_diff
            total_reward += re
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
                    f"[{MODE_TAG}][{path_key}] ep {i} reward={total_reward} steps={time_step}"
                )
                break

            State.append(new_state)

        total_reward -= re
        total_dis -= distance_c
        total_ori -= abs(theta_e)
        if time_step > 0:
            Max_d.pop()
            Max_o.pop()
            total_vel -= state_dqn.v

        mean_steer_delta = (
            sum(steer_delta_deg_list) / len(steer_delta_deg_list)
            if steer_delta_deg_list
            else 0.0
        )
        max_steer_delta = (
            max(steer_delta_deg_list) if steer_delta_deg_list else 0.0
        )

        nv_s, es_s = _short_nv_eps(noise_var, eps_init)
        if use_dashboard_cell:
            dashboard_ax.clear()
            dashboard_ax.plot(cx, cy, "k", linewidth=0.6)
            dashboard_ax.plot(State.x, State.y, "-b", linewidth=0.6)
            dashboard_ax.axis("equal")
            dashboard_ax.grid(True, linewidth=0.25)
            dashboard_ax.set_title(
                f"{path_key} nv={nv_s} eps={es_s} ep{i}",
                fontsize=7,
            )
            dashboard_ax.tick_params(labelsize=5)
            fig_d = dashboard_ax.figure
            fig_d.canvas.draw_idle()
            fig_d.canvas.flush_events()
            plt.pause(0.02)
        elif use_progress_q:
            progress_queue.put(
                (
                    job_index,
                    np.asarray(cx, dtype=np.float32),
                    np.asarray(cy, dtype=np.float32),
                    list(State.x),
                    list(State.y),
                    i,
                    path_key,
                    noise_var,
                    eps_init,
                )
            )
        elif show_plot:
            plt.cla()
            plt.plot(cx, cy, "k", label="course")
            plt.plot(State.x, State.y, "-b", label="trajectory_st")
            plt.axis("equal")
            plt.grid(True)
            plt.xlabel("X[m]")
            plt.ylabel("Y[m]")
            plt.pause(0.00001)

        if time_step == 0:
            continue

        rlist_save = pd.Series([total_reward])
        dList_save = pd.Series([sum(Max_d) / time_step])
        oList_save = pd.Series([sum(Max_o) / time_step])
        vList_save = pd.Series([total_vel / time_step])
        tList_save = pd.Series([time_step])
        MdList_save = pd.Series([max(Max_d)])
        MoList_save = pd.Series([max(Max_o)])
        sd_mean_save = pd.Series([mean_steer_delta])
        sd_max_save = pd.Series([max_steer_delta])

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

            new_row_index = error_sheet.max_row + 1
            for col, Lerror in enumerate(Max_d, start=1):
                error_sheet.cell(row=new_row_index, column=col, value=Lerror)
            for col, sang in enumerate(steer_cmd_deg_list, start=1):
                steer_angle_sheet.cell(row=new_row_index, column=col, value=sang)
            for col, sd in enumerate(steer_delta_deg_list, start=1):
                steer_delta_sheet.cell(row=new_row_index, column=col, value=sd)
            for col, xv in enumerate(State.x, start=1):
                x_coor_sheet.cell(row=new_row_index, column=col, value=xv)
            for col, yv in enumerate(State.y, start=1):
                y_coor_sheet.cell(row=new_row_index, column=col, value=yv)

            workbook.save(file_path)

    workbook.close()
    print(f"[{MODE_TAG}] 완료 {file_path}")


def _worker_mt(args_tuple):
    job_index, path_key, noise_var, eps_init, save_img, progress_q = args_tuple
    run_finetune_job(
        path_key,
        noise_var,
        eps_init,
        show_plot=False,
        save_image=save_img,
        job_index=job_index,
        dashboard_ax=None,
        progress_queue=progress_q,
    )


def _apply_dashboard_msg(msg: tuple, axes_flat: list) -> None:
    (
        job_index,
        cx,
        cy,
        sx,
        sy,
        ep_i,
        path_key,
        noise_var,
        eps_init,
    ) = msg
    ax = axes_flat[job_index]
    ax.clear()
    ax.plot(cx, cy, "k", linewidth=0.6)
    ax.plot(sx, sy, "-b", linewidth=0.6)
    ax.axis("equal")
    ax.grid(True, linewidth=0.25)
    nv_s, es_s = _short_nv_eps(noise_var, eps_init)
    ax.set_title(f"{path_key} nv={nv_s} eps={es_s} ep{ep_i}", fontsize=7)
    ax.tick_params(labelsize=5)


def _drain_progress_queue(q: Any, axes_flat: list) -> int:
    n = 0
    while True:
        try:
            msg = q.get_nowait()
        except queue_module.Empty:
            break
        _apply_dashboard_msg(msg, axes_flat)
        n += 1
    return n


def _flush_dashboard_canvas(axes_flat: list, plt_mod: Any) -> None:
    if not axes_flat:
        return
    fig = axes_flat[0].figure
    fig.canvas.draw_idle()
    fig.canvas.flush_events()
    plt_mod.pause(0.02)


def _open_dashboard_figure():
    import matplotlib

    matplotlib.use(os.environ.get("MPLBACKEND", "TkAgg"), force=True)
    import matplotlib.pyplot as plt

    plt.ion()
    fig, axes = plt.subplots(
        6,
        3,
        figsize=(16, 24),
        num=f"{MODE_TAG}_dashboard_18",
    )
    fig.suptitle(
        f"{MODE_TAG} — 18 runs (L->R, T->B: path x noiseVar x eps)",
        fontsize=11,
    )
    axes_flat = list(axes.ravel())
    for ax in axes_flat:
        ax.set_aspect("equal", adjustable="box")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.canvas.draw()
    plt.show(block=False)
    return fig, axes_flat, plt


def _apply_parallel_worker_vram_limit(
    gpu_memory_mib: Optional[int],
    gpu_mem_percent: Optional[float],
) -> bool:
    """
    spawn 워커가 모듈 import 시 읽는 DQN_GPU_MEMORY_LIMIT_MB 설정.
    반환: 종료 후 환경변수를 지워도 되는지(True=이 스크립트가 설정함).
    """
    if gpu_memory_mib is not None and gpu_mem_percent is not None:
        print("[parallel] --gpu-memory-mib 가 --gpu-mem-percent 보다 우선합니다.")
    if gpu_memory_mib is not None:
        lim = max(256, int(gpu_memory_mib))
        os.environ["DQN_GPU_MEMORY_LIMIT_MB"] = str(lim)
        print(f"[parallel] 워커당 GPU 메모리 상한 {lim} MiB (--gpu-memory-mib)")
        return True
    if gpu_mem_percent is not None:
        total_mib = _nvidia_total_vram_mib()
        if total_mib:
            lim = max(256, int(total_mib * float(gpu_mem_percent) / 100.0))
            os.environ["DQN_GPU_MEMORY_LIMIT_MB"] = str(lim)
            print(
                f"[parallel] 워커당 GPU 메모리 상한 약 {lim} MiB "
                f"(전체 {total_mib} MiB의 {gpu_mem_percent:g}%)"
            )
            return True
        print(
            "[parallel] 경고: nvidia-smi 로 VRAM 크기를 알 수 없어 "
            "--gpu-mem-percent 적용 생략"
        )
        return False
    pre = os.environ.get("DQN_GPU_MEMORY_LIMIT_MB", "").strip()
    if pre:
        print(
            f"[parallel] 환경변수 DQN_GPU_MEMORY_LIMIT_MB={pre} MiB 를 워커에 그대로 사용"
        )
    return False


def resolve_max_parallel(n_jobs: int, explicit: Optional[int]) -> int:
    if explicit is not None:
        return max(1, min(int(explicit), n_jobs))
    env = os.environ.get("DQN_MAX_PARALLEL")
    if env is not None and env.strip() != "":
        return max(1, min(int(env), n_jobs))
    # 기본: 작업 개수만큼 전부 동시 실행(18). GPU VRAM 부족 시 --max-parallel N 또는 DQN_MAX_PARALLEL=N
    return n_jobs


def parse_args():
    p = argparse.ArgumentParser(description=f"{MODE_TAG} 18그리드 DQN 미세조정")
    p.add_argument(
        "--sequential",
        action="store_true",
        help="18개를 한 프로세스에서 순차 실행 (기본: 병렬 풀)",
    )
    p.add_argument(
        "--max-parallel",
        type=int,
        default=None,
        metavar="N",
        help="동시 프로세스 상한 (미지정 시 작업 수=18 전부 동시, OOM 나면 예: 4)",
    )
    p.add_argument(
        "--cpu",
        action="store_true",
        help="GPU 미사용, TensorFlow CPU만 (CUDA_VISIBLE_DEVICES=-1)",
    )
    p.add_argument("--headless", action="store_true", help="플롯 끔 (Agg)")
    p.add_argument(
        "--gpu-memory-mib",
        type=int,
        default=None,
        metavar="MiB",
        help="병렬 워커(프로세스)당 GPU 메모리 상한 [MiB]. --gpu-mem-percent 보다 우선.",
    )
    p.add_argument(
        "--gpu-mem-percent",
        type=float,
        default=None,
        metavar="P",
        help="병렬 워커당 전체 VRAM 대비 %% 상한 (예: 10). MiB 지정이 없을 때만 사용.",
    )
    p.add_argument(
        "--no-dashboard",
        action="store_true",
        help="18패널 통합 플롯 끄고(순차 시) 예전처럼 한 창만 갱신",
    )
    return p.parse_args()


def main():
    args = parse_args()
    if args.cpu:
        print("[cpu] TensorFlow CPU 실행 (GPU 비활성)")
    save_image = True
    jobs = list(product(PATH_KEYS, NOISE_VARS, EPS_INITS))
    OUT_RESULTS.mkdir(parents=True, exist_ok=True)

    use_parallel = not args.sequential
    use_dashboard = (not args.headless) and (not args.no_dashboard)
    show_plot_legacy = (not args.headless) and (not use_dashboard)

    if use_dashboard:
        os.environ.setdefault("MPLBACKEND", "TkAgg")

    if use_parallel:
        max_w = resolve_max_parallel(len(jobs), args.max_parallel)
        has_gpu = bool(tf.config.list_physical_devices("GPU"))
        if has_gpu:
            clear_gpu_limit_env = _apply_parallel_worker_vram_limit(
                args.gpu_memory_mib,
                args.gpu_mem_percent,
            )
        else:
            clear_gpu_limit_env = False
            if args.gpu_memory_mib is not None or args.gpu_mem_percent is not None:
                print(
                    "[parallel] CPU 전용: --gpu-memory-mib / --gpu-mem-percent 는 적용되지 않음"
                )
        print(
            f"[parallel] {MODE_TAG} 총 {len(jobs)}개 작업 제출, 동시 최대 {max_w} 프로세스"
        )
        ctx = multiprocessing.get_context("spawn")
        # spawn 워커에 Queue를 넘기려면 Manager().Queue() (ctx.Queue는 pickle 불가)
        manager: Optional[Any] = None
        progress_q = None
        if use_dashboard:
            manager = multiprocessing.Manager()
            progress_q = manager.Queue()
        payloads = [
            (idx, pk, nv, ep, save_image, progress_q)
            for idx, (pk, nv, ep) in enumerate(jobs)
        ]
        dash_plt = None
        axes_flat = None
        if use_dashboard:
            _, axes_flat, dash_plt = _open_dashboard_figure()
        try:
            with ProcessPoolExecutor(max_workers=max_w, mp_context=ctx) as ex:
                pending = {ex.submit(_worker_mt, p) for p in payloads}
                while pending:
                    if use_dashboard and progress_q is not None and axes_flat is not None:
                        _drain_progress_queue(progress_q, axes_flat)
                        _flush_dashboard_canvas(axes_flat, dash_plt)
                    done, _ = wait(pending, timeout=0.05, return_when=FIRST_COMPLETED)
                    for fut in done:
                        pending.discard(fut)
                        fut.result()
                    if use_dashboard and progress_q is not None and axes_flat is not None:
                        _drain_progress_queue(progress_q, axes_flat)
                        _flush_dashboard_canvas(axes_flat, dash_plt)
            if use_dashboard and progress_q is not None and axes_flat is not None:
                while _drain_progress_queue(progress_q, axes_flat) > 0:
                    _flush_dashboard_canvas(axes_flat, dash_plt)
                _flush_dashboard_canvas(axes_flat, dash_plt)
        finally:
            if manager is not None:
                manager.shutdown()
        if clear_gpu_limit_env and "DQN_GPU_MEMORY_LIMIT_MB" in os.environ:
            del os.environ["DQN_GPU_MEMORY_LIMIT_MB"]
        print("[parallel] 18개 작업 전체 종료.")
        if use_dashboard and dash_plt is not None:
            print("[dashboard] 창을 닫으면 종료합니다.")
            dash_plt.ioff()
            dash_plt.show(block=True)
        return

    if use_dashboard:
        _, axes_flat, plt_dash = _open_dashboard_figure()
        for idx, (pk, nv, ep) in enumerate(jobs, start=1):
            print(f"[{idx}/{len(jobs)}] {pk} nv={nv} eps={ep}")
            run_finetune_job(
                pk,
                nv,
                ep,
                show_plot=False,
                save_image=save_image,
                job_index=idx - 1,
                dashboard_ax=axes_flat[idx - 1],
            )
        print("[dashboard] 창을 닫으면 종료합니다.")
        plt_dash.ioff()
        plt_dash.show(block=True)
        return

    for idx, (pk, nv, ep) in enumerate(jobs, start=1):
        print(f"[{idx}/{len(jobs)}] {pk} nv={nv} eps={ep}")
        run_finetune_job(pk, nv, ep, show_plot_legacy, save_image)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
