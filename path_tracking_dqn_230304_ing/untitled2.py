# -*- coding: utf-8 -*-
"""
Created on Tue May  7 12:45:22 2024

@author: user
"""

import pickle
from collections import deque

# deque 객체 생성
my_deque = deque(['a', 'b', 'c'])

# deque 객체의 데이터를 파일에 저장
with open("D:\ysg\dqn/deque_data.pkl", 'wb') as f:
    pickle.dump(my_deque, f)
#"D:\ysg\dqn\tracking_DQN_image_kinematic bicycle_mdp_aa\240508_new_model_rho=0.1t_net=100_alter5_H-DQN_v2_noise=0.0\reward_save\D_h.pkl"
# 파일에서 데이터를 불러와서 새로운 deque 객체 생성
with open("D:/ysg/dqn/tracking_DQN_image_kinematic bicycle_mdp_aa/240508_new_model_rho=0.1t_net=100_alter5_H-DQN_v2_noise=0.0/reward_save/D_l.pkl", 'rb') as f:
    loaded_deque = pickle.load(f)

# 불러온 deque 객체 확인
print("불러온 Deque:", loaded_deque)