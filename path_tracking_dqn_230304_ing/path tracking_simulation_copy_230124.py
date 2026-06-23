# -*- coding: utf-8 -*-
"""
Created on Fri Dec 30 20:17:49 2022

@author: tmdrj
"""
import numpy as np
import math
import matplotlib.pyplot as plt
import sys
import pathlib
sys.path.append(str(pathlib.Path(__file__).parent.parent.parent))
import cubic_spline_planner

#data save library
import pandas as pd
import os

# pure_pursuit_Parameters  
k_pp = 0.35  # look forward gain_pp / 0.1
Lfc_pp = 2.0  # [m] look-ahead distance_pp / 2.0
Kp_pp = 1.0  # speed proportional gain_pp / 1.0
dt_pp = 0.1  # [s] time tick_pp / 0.1
target_speed_PP=50 # km/h

# stanley_Parameters
k_st = 0.5  # control gain / 0.5
Kp_st = 1.0  # speed proportional gain / 1.0
dt_st = 0.1  # [s] time difference / 0.1 
max_steer = np.radians(20.0)  # [rad] max steering angle / 25
target_speed_ST=50 # km/h

#model parameters
WB = 3.0  # [m] wheel base of vehicle / 3.0
WR = 0.64 # [m] wheel radius / 0.64
FrontWD = 1.5 # [m] front Wheel Dist / 1.5
RearWD = 1.5 # [m] rear Wheel Dist / 1.5
noise_Var = 0

 

show_animation_pp = False
show_animation_mse_pp = False
save_data_pp = False
show_animation_st = True
show_animation_mse_st = True
save_data_st = False

class State_bicycle_pp:

    def __init__(self, x=0.0, y=0.0, yaw=0.0, v=0.0):
        self.x = x
        self.y = y
        self.yaw = yaw
        self.v = v
        self.rear_x = self.x - ((WB / 2) * math.cos(self.yaw))
        self.rear_y = self.y - ((WB / 2) * math.sin(self.yaw))

    def update_pp(self, a, delta):
        self.x += self.v * math.cos(self.yaw) * dt_pp
        self.y += self.v * math.sin(self.yaw) * dt_pp
        self.yaw += self.v /WB* math.tan(delta) * dt_pp
        self.v += a * dt_pp
        self.rear_x = self.x - ((WB / 2) * math.cos(self.yaw))
        self.rear_y = self.y - ((WB / 2) * math.sin(self.yaw))

    def calc_distance(self, point_x, point_y):
        dx = self.rear_x - point_x
        dy = self.rear_y - point_y
        return math.hypot(dx, dy)



#differential drive model pure pursuit    
class State_diffdrive_pp:
    
    

    def __init__(self, x=0.0, y=0.0, yaw=0.0, v=0.0,wl=0,wr=0):
        self.x = x
        self.y = y
        self.v = v
        self.yaw = yaw
        self.wl = wl
        self.wr = wr
        self.rear_x = self.x - ((WB / 2) * math.cos(self.yaw))
        self.rear_y = self.y - ((WB / 2) * math.sin(self.yaw))
        
    def update_pp(self, a, delta):
       

        self.x += self.v * math.cos(self.yaw) * dt_pp
        self.y += self.v * math.sin(self.yaw) * dt_pp
        
        #inverse
        self.wl = (self.v- math.tan(delta)/2)/WR
        self.wr = (self.v+ math.tan(delta)/2)/WR
        
        #forward
        self.v =0.5*WR*(self.wl+self.wr)+a * dt_pp
        
        self.yaw += (self.wr-self.wl)*WR/ WB 
        
        #rear
        self.rear_x = self.x - ((WB / 2) * math.cos(self.yaw))
        self.rear_y = self.y - ((WB / 2) * math.sin(self.yaw))

    def calc_distance(self, point_x, point_y):
        dx = self.rear_x - point_x
        dy = self.rear_y - point_y
        return math.hypot(dx, dy)
    
class State_fourwheel_pp:
    

    def __init__(self, x=0.0, y=0.0, yaw=0.0, v=0.0,vx=0,vy=0,noiseVar=0.0,ws=0,sa=0,phi=0,vWheel=0):
        self.x = x
        self.y = y
        self.yaw = yaw
        self.vWheel=vWheel
        
        self.v = v
        self.vx = vx
        self.vy = vy
        
        self.noiseVar=noiseVar
        
        
        self.ws = ws
        self.sa = sa
        self.phi = phi
        
        self.rear_x = self.x - ((WB / 2) * math.cos(self.yaw))
        self.rear_y = self.y - ((WB / 2) * math.sin(self.yaw))
        
 
        
 #
    def update_pp(self, a, delta):
        self.x += (self.vx * math.cos(self.yaw)-self.vy*math.sin(self.yaw)) * dt_pp
        self.y += (self.vx * math.sin(self.yaw)+self.vy*math.cos(self.yaw)) * dt_pp
        
        #inverse
        self.phi = math.atan2(math.tan(delta)/WB*(FrontWD+RearWD),self.v)
        self.vWheel = self.v/math.cos(self.phi)
        self.ws = np.array([self.vWheel/WR,self.vWheel/WR]) #wheel speeds
        self.sa = np.array([self.phi,-self.phi]) #steer angle
        
        #noise
        self.error=np.random.normal(loc=0,scale=math.sqrt(self.noiseVar))
        
        #forward
        self.v += a * dt_st
        self.vx = 0.5*WR*(self.ws[0]*math.cos(self.sa[0])+self.ws[1]*math.cos(self.sa[1]))+ self.error* dt_st
        self.vy = 0.5*WR*(self.ws[0]*math.sin(self.sa[0])+self.ws[1]*math.sin(self.sa[1]))+ self.error* dt_st
        self.w=(self.ws[0]*math.sin(self.sa[0])-self.ws[1]*math.sin(self.sa[1]))*WR/(FrontWD+RearWD) + self.error* dt_st 
        self.yaw += self.w 
           
        #rear
        self.rear_x = self.x - ((WB / 2) * math.cos(self.yaw))
        self.rear_y = self.y - ((WB / 2) * math.sin(self.yaw))

    def calc_distance(self, point_x, point_y):
        dx = self.rear_x - point_x
        dy = self.rear_y - point_y
        return math.hypot(dx, dy)


class State_bicycle_st(object):

    def __init__(self, x=0.0, y=0.0, yaw=0.0, v=0.0):
        """Instantiate the object."""
         
        self.x = x
        self.y = y
        self.yaw = yaw
        self.v = v
        self.front_x = self.x + (WB * np.cos(self.yaw))
        self.front_y = self.y + (WB * np.sin(self.yaw))

    def update_st(self, a, delta):
        """
        Update the state of the vehicle.
        Stanley Control uses bicycle model.
        :param acceleration: (float) Acceleration
        :param delta: (float) Steering
        """
        delta = np.clip(delta, -max_steer, max_steer)

        self.x += self.v * np.cos(self.yaw) * dt_st
        self.y += self.v * np.sin(self.yaw) * dt_st
        
        self.yaw += self.v / WB * np.tan(delta) * dt_st
        self.yaw = normalize_angle_st(self.yaw)
        self.v += a * dt_st
        
        self.front_x = self.x + ((WB) * math.cos(self.yaw))
        self.front_y = self.y + ((WB) * math.sin(self.yaw))
        
        
        
class State_diffdrive_st(object):

    def __init__(self, x=0.0, y=0.0, yaw=0.0, v=0.0,wl=0,wr=0):
         
        self.x = x
        self.y = y
        self.v = v
        self.yaw = yaw
        self.wl = wl
        self.wr = wr
        self.front_x = self.x + ((WB) * math.cos(self.yaw))
        self.front_y = self.y + ((WB) * math.sin(self.yaw))

    def update_st(self, a, delta):
        
        delta = np.clip(delta, -max_steer, max_steer)
        
        self.x += self.v * np.cos(self.yaw) * dt_st
        self.y += self.v * np.sin(self.yaw) * dt_st
        
        #inverse
        self.wl = (self.v- np.tan(delta)/2)/WR
        self.wr = (self.v+ np.tan(delta)/2)/WR 
        
        #forward
        self.v =0.5*WR*(self.wl+self.wr)+a * dt_st
        self.yaw += (self.wr-self.wl)*WR/WB 
        self.yaw = normalize_angle_st(self.yaw)
        
        #front
        self.front_x = self.x + ((WB) * math.cos(self.yaw))
        self.front_y = self.y + ((WB) * math.sin(self.yaw))
        
        
        
class State_fourwheel_st(object):
 
    def __init__(self, x=0.0, y=0.0, yaw=0.0, v=0.0,vx=0,vy=0,noiseVar=0.0,ws=0,sa=0,phi=0,vWheel=0):
        self.x = x
        self.y = y
        self.yaw = yaw
        self.vWheel=vWheel
        
        self.v = v
        self.vx = vx
        self.vy = vy
        
        self.noiseVar=noiseVar
         
        
        self.ws = ws
        self.sa = sa
        self.phi = phi
        
        self.front_x = self.x + ((WB) * math.cos(self.yaw))
        self.front_y = self.y + ((WB) * math.sin(self.yaw))

    def update_st(self, a, delta):
         
         
        delta = np.clip(delta, -max_steer, max_steer)

        self.x += (self.vx * math.cos(self.yaw)-self.vy*math.sin(self.yaw)) * dt_st
        self.y += (self.vx * math.sin(self.yaw)+self.vy*math.cos(self.yaw)) * dt_st
        
        #inverse
        #self.phi = math.atan2(math.tan(delta)/WB*(FrontWD+RearWD),self.v)
        self.phi = math.atan2(math.tan(delta)/(WB)*(FrontWD+RearWD),self.v)
        self.vWheel = self.v/math.cos(self.phi)
        self.ws = np.array([self.vWheel/WR,self.vWheel/WR])
        self.sa = np.array([self.phi,-self.phi])
        
        #noise
        self.error=np.random.normal(loc=0,scale=math.sqrt(self.noiseVar))
        
        #forward
        self.v += a * dt_st
        self.vx = 0.5*WR*(self.ws[0]*math.cos(self.sa[0])+self.ws[1]*math.cos(self.sa[1]))+ self.error* dt_st
        self.vy = 0.5*WR*(self.ws[0]*math.sin(self.sa[0])+self.ws[1]*math.sin(self.sa[1]))+ self.error* dt_st
        self.w=(self.ws[0]*math.sin(self.sa[0])-self.ws[1]*math.sin(self.sa[1]))*WR/(FrontWD+RearWD) + self.error* dt_st 
        self.yaw += self.w
        self.yaw = normalize_angle_st(self.yaw)
        
        self.front_x = self.x + ((WB) * math.cos(self.yaw))
        self.front_y = self.y + ((WB) * math.sin(self.yaw))
        
        
        
     
#states save
class States:

    def __init__(self):
        self.x = []
        self.y = []
        self.yaw = []
        self.v = []
        self.t = []
         

    def append(self, t, state):
        self.x.append(state.x)
        self.y.append(state.y)
        self.yaw.append(state.yaw)
        self.v.append(state.v)
        self.t.append(t)
         

    
def proportional_control(kp,target, current):
    a = kp * (target - current)

    return a

def stanley_control(state, cx, cy, cyaw, last_target_idx):
    """
    Stanley steering control.
    :param state: (State object)
    :param cx: ([float])
    :param cy: ([float])
    :param cyaw: ([float])
    :param last_target_idx: (int)
    :return: (float, int)
    """
    current_target_idx, error_front_axle = calc_target_index_st(state, cx, cy)

    if last_target_idx >= current_target_idx:
        current_target_idx = last_target_idx

    # theta_e corrects the heading error
    theta_e = normalize_angle_st(cyaw[current_target_idx] - state.yaw)
    # theta_d corrects the cross track error
    theta_d = np.arctan2(k_st * error_front_axle, state.v)
    # Steering control
    delta = theta_e + theta_d

    return delta, current_target_idx


def normalize_angle_st(angle):
    """
    Normalize an angle to [-pi, pi].
    :param angle: (float)
    :return: (float) Angle in radian in [-pi, pi]
    """
    while angle > np.pi:
        angle -= 2.0 * np.pi

    while angle < -np.pi:
        angle += 2.0 * np.pi

    return angle

def calc_target_index_st(state, cx, cy):
    """
    Compute index in the trajectory list of the target.
    :param state: (State object)
    :param cx: [float]
    :param cy: [float]
    :return: (int, float)
    """
    # Calc front axle position
    # Search nearest point index
    dx = [state.front_x - icx for icx in cx]
    dy = [state.front_y - icy for icy in cy]
    d = np.hypot(dx, dy)
    target_idx = np.argmin(d)

    # Project RMS error onto front axle vector
    front_axle_vec = [-np.cos(state.yaw + np.pi / 2),
                      -np.sin(state.yaw + np.pi / 2)]
    error_front_axle = np.dot([dx[target_idx], dy[target_idx]], front_axle_vec)

    return target_idx, error_front_axle

def calc_arrival_index(state, cx, cy):
     
    # Calc front axle position
    # Search nearest point index
    dx = [state.x - icx for icx in cx]
    dy = [state.y - icy for icy in cy]
    d = np.hypot(dx, dy)
    arrival_idx = np.argmin(d)


    return arrival_idx

def arrival_index(state, cx, cy, last_idx):
 
    current_idx = calc_arrival_index(state, cx, cy)

    if last_idx >= current_idx:
        current_idx = last_idx

    return current_idx


class TargetCourse_pp:

    def __init__(self, cx, cy):
        self.cx = cx
        self.cy = cy
        self.old_nearest_point_index = None

    def search_target_index(self, state):

        # To speed up nearest point search, doing it at only first time.
        if self.old_nearest_point_index is None:
            # search nearest point index
            dx = [state.rear_x - icx for icx in self.cx]
            dy = [state.rear_y - icy for icy in self.cy]
            d = np.hypot(dx, dy)
            ind = np.argmin(d)
            self.old_nearest_point_index = ind
        else:
            ind = self.old_nearest_point_index
            distance_this_index = state.calc_distance(self.cx[ind],
                                                      self.cy[ind])
            try:
                while True:
                    distance_next_index = state.calc_distance(self.cx[ind + 1],
                                                              self.cy[ind + 1])
                    if distance_this_index < distance_next_index:
                        break
                    ind = ind + 1 if (ind + 1) < len(self.cx) else ind
                    distance_this_index = distance_next_index
                self.old_nearest_point_index = ind
                
            except (IndexError):
                distance_next_index = state.calc_distance(self.cx[ind],
                                                          self.cy[ind])
                
        Lf = k_pp * state.v + Lfc_pp  # update look ahead distance

        # search look ahead target point index
        while Lf > state.calc_distance(self.cx[ind], self.cy[ind]):
            if (ind + 1) >= len(self.cx):
                break  # not exceed goal
            ind += 1

        return ind, Lf


def pure_pursuit_steer_control(state, trajectory, pind):
    ind, Lf = trajectory.search_target_index(state)

    if pind >= ind:
        ind = pind

    if ind < len(trajectory.cx):
        tx = trajectory.cx[ind]
        ty = trajectory.cy[ind]
    else:  # toward goal
        tx = trajectory.cx[-1]
        ty = trajectory.cy[-1]
        ind = len(trajectory.cx) - 1

    alpha = math.atan2(ty - state.rear_y, tx - state.rear_x) - state.yaw

    delta = math.atan2(2.0 *WB* math.sin(alpha) / Lf, 1.0)

    return delta, ind


def search_target_ind_MSE(cx,cy,x,y):
    #close point and distance calculate
    dx = [x - icx for icx in cx]
    dy = [y - icy for icy in cy]
    d = np.hypot(dx, dy)
    ind = np.argmin(d)
    
    a = cx[ind] - x    # x-Coordinate Difference
    b = cy[ind] - y    # y-Coordinate Difference
    MSE = (a * a) + (b * b)
    
    return ind, MSE

xxx=[]
yyy=[]
def main():
    #  target course
    ax = [0.0, 20.0, 50.0, 80.0, 100.0]
    ay = [3.0, 10.0, -30.0, 40.0, -30.0]
     
    
    cx, cy, cyaw = cubic_spline_planner.calc_spline_course(
        ax, ay, ds=0.1)
    
    #-------------stanley--------------
    target_speed_st = target_speed_ST / 3.6  # [m/s]

     

    # st_Initial state
    state_st = State_bicycle_st(x=-0.0, y=3.0, yaw=np.radians(10.0), v=0.0)

    last_idx = len(cx)-1
    time_st = 0.0
    states_st = States()
    states_st.append(time_st, state_st)
    target_idx, _ = calc_target_index_st(state_st, cx, cy)
    
    arrival_idx_st= calc_arrival_index(state_st, cx, cy) 
    
    #------------pure_pursuit----------------
    target_speed_pp = target_speed_PP / 3.6  # [m/s]

    max_simulation_time = 100.0  # max simulation time

    # pp_initial state
    state_pp = State_fourwheel_pp(x=-0.0, y=3.0, yaw=np.radians(10.0), v=0.0,noiseVar=noise_Var)
     
    time_pp = 0.0
    states_pp = States()
    states_pp.append(time_pp, state_pp)
    target_course = TargetCourse_pp(cx, cy)
    target_ind, _ = target_course.search_target_index(state_pp)
    
    arrival_idx_pp= calc_arrival_index(state_pp, cx, cy)
    
    #time save
    distance_time_pp=[]
    distance_time_st=[]
    
    while (max_simulation_time >= time_pp) and (last_idx > arrival_idx_pp):
          #pure pursuit
        if (last_idx > arrival_idx_pp) :
              
               
              ai_pp = proportional_control(Kp_pp, target_speed_pp, state_pp.v)
              di_pp, target_ind = pure_pursuit_steer_control(state_pp, target_course, target_ind)
              
              arrival_idx_pp=arrival_index(state_pp, cx, cy, arrival_idx_pp)
              
              #pp_states_update
              state_pp.update_pp(ai_pp, di_pp)  # Control vehicle
              time_pp += dt_pp
              distance_time_pp.append(time_pp)
              states_pp.append(time_pp, state_pp)   

        
        if show_animation_pp:
             plt.cla()
             plt.figure(1)
              
             plt.gcf().canvas.mpl_connect('key_release_event',
                     lambda event: [exit(0) if event.key == 'escape' else None])
             
             plt.plot(cx, cy,"k", label="course")
             plt.plot(states_pp.x, states_pp.y, "-r", label="trajectory_pp")
             plt.plot(cx[target_ind], cy[target_ind], "xg", label="target_pp")
             plt.annotate(str(round(state_pp.v * 3.6)) + "[km/h]:",
                          (cx[target_ind]+2,cy[target_ind]+2))
             
             plt.axis("equal")
             plt.grid(True)
             plt.legend(["path","pure_pursuit","target_index"])
             plt.xlabel('X-coordinate')
             plt.ylabel('Y-coordinate')
             plt.pause(0.001)
             
    while (max_simulation_time>=time_st) and (last_idx > arrival_idx_st):
       
        
       #stanley
       if (last_idx > arrival_idx_st) :
           
            
           ai_st = proportional_control(Kp_st,target_speed_st, state_st.v)
           di_st, target_idx = stanley_control(state_st, cx, cy, cyaw, target_idx)
           
           arrival_idx_st=arrival_index(state_st, cx, cy, arrival_idx_st)
           
           #stanley_update
           state_st.update_st(ai_st, di_st)
           time_st += dt_st
           distance_time_st.append(time_st)
           states_st.append(time_st, state_st)
            
           
           
       if show_animation_st:  # pragma: no cover
           plt.cla()
           plt.figure(1)
                # for stopping simulation with the esc key.
           plt.gcf().canvas.mpl_connect('key_release_event',
                        lambda event: [exit(0) if event.key == 'escape' else None])
                
           plt.plot(cx, cy,"k", label="course")
                
           plt.plot(states_st.x, states_st.y, "-b", label="trajectory_st")
                
                
           plt.plot(cx[target_idx], cy[target_idx], "xg", label="target_st")
           plt.annotate(str(round(state_st.v * 3.6)) + "[km/h]",
                              (cx[target_idx]+2,cy[target_idx]+2))
                
           plt.axis("equal")
           plt.grid(True)
           plt.legend(["path","stanley","target_index"])
           plt.xlabel('X-coordinate')
           plt.ylabel('Y-coordinate')
           plt.pause(0.001)                      
 
    #mse plot
    MSE_pp=[] 
    MSE_st=[]
    MSE_time_pp_plt=[]
    MSE_time_st_plt=[]
    xxx.append(states_st.x)
    yyy.append(states_st.y) 
    if show_animation_mse_pp:
        #MSE calculate     
        for i in range(1, len(states_pp.x)):
            index_pp,mse_pp=search_target_ind_MSE(cx,cy,states_pp.x[i-1],states_pp.y[i-1])
            MSE_pp.append(mse_pp)    
            MSE_time_pp_plt.append(distance_time_pp[i-1])
        
        #show pure pursuit_image
        plt.figure("Distance Error")
        plt.plot(MSE_time_pp_plt, MSE_pp,"-r", label="trajectory_pp")
        
        pp_title=str(state_pp).split('_')
        plt.title("pp_model :" + pp_title[5])
         
        plt.grid(True)
        plt.xlabel('Time_step[s]')
        plt.ylabel('MSE')
        plt.show()
    
    
    if show_animation_mse_st:
        #MSE calculate     
        for j in range(1, len(states_st.x)):    
            index_st,mse_st=search_target_ind_MSE(cx,cy,states_st.x[j-1],states_st.y[j-1])
            MSE_st.append(mse_st)        
            MSE_time_st_plt.append(distance_time_st[j-1])
        
        #show pure pursuit_image
        plt.figure("Distance Error")
        plt.plot(MSE_time_st_plt, MSE_st,"-b", label="trajectory_st")
 
        st_title=str(state_st).split('_')
        plt.title("st_model :" + st_title[5])
         
        plt.grid(True)
        plt.xlabel('Time_step[s]')
        plt.ylabel('MSE')
        plt.show()
           
        
    
    print(len(states_st.x))  
    #data save
    if save_data_st == True:
         
        x_coordinate_st = pd.DataFrame([states_st.x])
        
        y_coordinate_st = pd.DataFrame([states_st.y])
        
        time_st = pd.DataFrame([states_st.t])
        
        MSE_data_st = pd.DataFrame([MSE_st])
        
        control_gain_st = pd.DataFrame([k_st])
        

        # 엑셀 파일  덮어 쓰기_stanley
        download_path = r'C:/Users/tmdrj/Desktop/aipSources/stanley_data_save_speed='+str(round(target_speed_st*3.6))+'_noiseVar='+str(state_st.noiseVar)

        # 폴더가 있는지 확인 후 없다면 폴더 생성
        if os.path.isdir(download_path) == False:
            os.mkdir(download_path)
            
        with pd.ExcelWriter('C:/Users/tmdrj/Desktop/aipSources/stanley_data_save_speed='+str(round(target_speed_st*3.6))+'_noiseVar='+str(state_st.noiseVar)+'/control gain = '+str(k_st)+', noiseVar = '+str(state_st.noiseVar)+'.xlsx') as writer:
            x_coordinate_st.to_excel(writer, sheet_name='x_coordinate')
            y_coordinate_st.to_excel(writer, sheet_name='y_coordinate')
            time_st.to_excel(writer, sheet_name='time')
            MSE_data_st.to_excel(writer, sheet_name='MSE_data')
            control_gain_st.to_excel(writer, sheet_name='control-gain')
            
            
    if save_data_pp == True:
             
        x_coordinate_pp = pd.DataFrame([states_pp.x])
            
        y_coordinate_pp = pd.DataFrame([states_pp.y])
            
        time_pp = pd.DataFrame([states_pp.t])
            
        MSE_data_pp = pd.DataFrame([MSE_pp])
            
        k_pure_pursuit_pp = pd.DataFrame([k_pp])
            

        # 엑셀 파일  덮어 쓰기_pure pursuit
        download_path = r'C:/Users/tmdrj/Desktop/aipSources/pure_pursuit_data_save_speed='+str(round(target_speed_pp*3.6))+'_noiseVar='+str(state_pp.noiseVar)

        # 폴더가 있는지 확인 후 없다면 폴더 생성
        if os.path.isdir(download_path) == False:
            os.mkdir(download_path)
            
        with pd.ExcelWriter('C:/Users/tmdrj/Desktop/aipSources/pure_pursuit_data_save_speed='+str(round(target_speed_pp*3.6))+'_noiseVar='+str(state_pp.noiseVar)+'/k_pp = '+str(k_pp)+', noiseVar = '+str(state_pp.noiseVar)+'.xlsx') as writer:
            x_coordinate_pp.to_excel(writer, sheet_name='x_coordinate')
            y_coordinate_pp.to_excel(writer, sheet_name='y_coordinate')
            time_pp.to_excel(writer, sheet_name='time')
            MSE_data_pp.to_excel(writer, sheet_name='MSE_data')
            k_pure_pursuit_pp.to_excel(writer, sheet_name='k_pp')
            
        
    
    
if __name__ == '__main__':
    main()
#-------------------------
        
  
        

