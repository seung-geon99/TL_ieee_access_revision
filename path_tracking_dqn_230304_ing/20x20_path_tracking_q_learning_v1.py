# -*- coding: utf-8 -*-
"""
Created on Wed Feb 22 10:30:42 2023

@author: tmdrj
"""

# -*- coding: utf-8 -*-
"""
Created on Tue Feb 21 18:52:04 2023

@author: tmdrj
"""

# -*- coding: utf-8 -*-
"""
Created on Sun Feb 19 19:02:17 2023

@author: tmdrj
"""
import numpy as np
import random
import matplotlib.pyplot as plt
import math

eps=0.9
eps_decay=0.999

path=np.array(   [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                  [0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                  [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                  [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                  [0, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                  [0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                  [0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1],
                  [0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
                  [1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0],
                  [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]])

"""
#0->L, 1->D, 2->R, 3->U
"""
path_index=[[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
            [20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39],
            [40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59],
            [60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79],
            [80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99],
            [100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119],
            [120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139],
            [140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159],
            [160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179],
            [180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199],
            [200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219],
            [220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239],
            [240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255, 256, 257, 258, 259],
            [260, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270, 271, 272, 273, 274, 275, 276, 277, 278, 279],
            [280, 281, 282, 283, 284, 285, 286, 287, 288, 289, 290, 291, 292, 293, 294, 295, 296, 297, 298, 299],
            [300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312, 313, 314, 315, 316, 317, 318, 319],
            [320, 321, 322, 323, 324, 325, 326, 327, 328, 329, 330, 331, 332, 333, 334, 335, 336, 337, 338, 339],
            [340, 341, 342, 343, 344, 345, 346, 347, 348, 349, 350, 351, 352, 353, 354, 355, 356, 357, 358, 359],
            [360, 361, 362, 363, 364, 365, 366, 367, 368, 369, 370, 371, 372, 373, 374, 375, 376, 377, 378, 379],
            [380, 381, 382, 383, 384, 385, 386, 387, 388, 389, 390, 391, 392, 393, 394, 395, 396, 397, 398, 399]]


 

path_coor=(path == 1).nonzero()
 
cy=path_coor[0]
cx=path_coor[1]

"""
[(3, 3), (3, 4), (3, 5), (3, 6), (3, 7), (4, 3), (4, 7), (5, 3), (5, 7), (6, 1), (6, 2), (6, 3), (6, 7), (7, 1), 
 (7, 7), (8, 1), (8, 7), (8, 8), (8, 17), (8, 18), (8, 19), (9, 1), (9, 8), (9, 17), (10, 0), (10, 1), (10, 8), (10, 15), 
 (10, 16), (10, 17), (11, 8), (11, 15), (12, 8), (12, 15), (13, 8), (13, 12), (13, 13), (13, 14), (13, 15), (14, 8), (14, 12), 
 (15, 8), (15, 12), (16, 8), (16, 12), (17, 8), (17, 9), (17, 10), (17, 11), (17, 12)]

"""

a=[]

for i in range(0,20):
    a.append((0,i))
 
b=[]

for i in range(0,20):
    b.append((i,0))

c=[]

for i in range(0,20):
    c.append((i,19))

d=[]

for i in range(0,20):
    d.append((19,i))


Q = np.zeros([400, 4])# 에이전트의 상태 100개 / action 4개
num_episodes = 10000

rList=[]
NUM=[]

def rargmax(vector):
    m = np.amax(vector) # action들 중 가장 값이 높은 값의 인덱스 리턴 - 같은 값이 있다면 랜덤.
    
    # np.nonzero(vector == m) - 조건을 참으로 만들어주는 요소들의 인덱스가 리턴.
    indices = np.nonzero(vector == m)[0] # np.nonzero(True/False vector) => find the maximum 
    return random.choice(indices) # Random selection
# action: 0->L, 1->D, 2->R, 3->U --> 위 함수로 여러 스테이트의 action들 중 가장 큰 값의 위치를 찾고 action을 함.

def change(state,move):
    State=tuple([x+y for x,y in zip(state, move)])
        
    return State


def Cal_MSE(state): # 현 상태에서 경로 중 가장 가까운 점 까지와의 mse 계산
     
    #close point and distance calculate
    dx = [state[1] - icx for icx in cx]
    dy = [state[0] - icy for icy in cy]
    d = np.hypot(dx, dy)
    ind = np.argmin(d)
    
    A = cx[ind] - state[1]    # x-Coordinate Difference
    B = cy[ind] - state[0]    # y-Coordinate Difference
    Distance = math.sqrt((A * A) + (B * B))
    
    return Distance


def RL_step(state,action):
  
  # 현 상태가 map의 끝 부분에 있을 때 map을 넘으면 제자리에 위치
  #(0,0),(0,1)..,2,..20
  if (state in a) and action==3: 
    new_state = state
    reward=-Cal_MSE(new_state)
  
  elif (state in b) and action==0:
    new_state = state
    reward=-Cal_MSE(new_state)
  
   
  elif (state in c) and action==2:
    new_state = state
    reward=-Cal_MSE(new_state)
  
  
  elif (state in d) and action==1:
    new_state = state
    reward=-Cal_MSE(new_state)
    
  # 현 상태가 map의 끝 부분에 있지 않을 때 action에 따른 new_state update.
  else:
      if action==3:
          new_state = change(state,(-1,0))
          reward=-Cal_MSE(new_state)
      
      elif action==0:
              new_state = change(state,(0,-1))
              reward=-Cal_MSE(new_state)
          
      elif action==2:
              new_state = change(state,(0,+1))
              reward=-Cal_MSE(new_state)
              
      elif action==1:
              new_state = change(state,(+1,0))
              reward=-Cal_MSE(new_state)
                     
  #도착(new_state == 59) 하면 학습 종료     
  if new_state == (8,19):
      reward=1
       
  return new_state, reward

 
for i in range(num_episodes):
  state = (12,0) #start state
  total_reward = 0
  done = None
  k=0 
  print(i,"번------")
  NUM.append(i)
  for k in range(100):
    
      
    #탐사형 정책
    r=np.random.random()
    eps=max(0.01, eps*eps_decay) # 엡시론을 조금씩 줄여나감
    if(r<eps):
        action=np.random.randint(0,4)# 랜덤 정책
    action = rargmax(Q[path_index[state[0]][state[1]],:]) # 해당 state에 따라 쌓인 보상이 가장 높은 action 출력
    new_state, reward = RL_step(state, action) # RL_step으로 다음 state와 보상 출력
    
    #Q[state, action] =Q[state, action]+ 0.9*(reward + 1*np.max(Q[new_state, :])-Q[state, action]) --- 학습률 = 0.9 / 할인율 = 1
    
    Q[path_index[state[0]][state[1]], action] = reward +np.max(Q[path_index[new_state[0]][new_state[1]], :]) # q_function update
    
     
    total_reward += reward
    state = new_state
    print(state)
    k+=1
    
      
              
  rList.append(total_reward/100) #  한 에피소드 마다 보상 저장.
  
  
print(Q)

#plt.plot(range(len(rList)),rList,'-r')
plt.plot(NUM,rList,'-b')
plt.xlabel('num_episodes')
plt.ylabel('rList')
plt.show()
