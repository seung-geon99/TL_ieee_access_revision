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

# pure_pursuit_Parameters
k_pp = 0.1  # look forward gain_pp / 0.1
Lfc_pp = 2.0  # [m] look-ahead distance_pp / 2.0
Kp_pp = 1.0  # speed proportional gain_pp / 1.0
dt_pp = 0.1  # [s] time tick_pp / 0.1
WB_pp = 2.9  # [m] wheel base of vehicle_pp / 2.9
WR_pp = 0.58

 
# stanley_Parameters
k_st = 0.5  # control gain / 0.5
Kp_st = 1.0  # speed proportional gain / 1.0
dt_st = 0.1  # [s] time difference / 0.1 
WB_st = 2.9  # [m] Wheel base of vehicle / 2.9
WR_st = 0.58
max_steer = np.radians(30.0)  # [rad] max steering angle / 30

 
show_animation = True


class State_pp:

    def __init__(self, x=0.0, y=0.0, yaw=0.0, v=0.0):
        self.x = x
        self.y = y
        self.yaw = yaw
        self.v = v
        self.rear_x = self.x - ((WB_pp / 2) * math.cos(self.yaw))
        self.rear_y = self.y - ((WB_pp / 2) * math.sin(self.yaw))

    def update_pp(self, a, delta):
        self.x += self.v * math.cos(self.yaw) * dt_pp
        self.y += self.v * math.sin(self.yaw) * dt_pp
        self.yaw += self.v * math.tan(delta) * dt_pp
        self.v += a * dt_pp
        self.rear_x = self.x - ((WB_pp / 2) * math.cos(self.yaw))
        self.rear_y = self.y - ((WB_pp / 2) * math.sin(self.yaw))

    def calc_distance(self, point_x, point_y):
        dx = self.rear_x - point_x
        dy = self.rear_y - point_y
        return math.hypot(dx, dy)



#differential drive model pure pursuit    
class State_diff_model_pp:

    def __init__(self, x=0.0, y=0.0, yaw=0.0, v=0.0,wl=0,wr=0):
        self.x = x
        self.y = y
        self.v = v
        self.yaw = yaw
        self.wl = wl
        self.wr = wr
        self.rear_x = self.x - ((WB_pp / 2) * math.cos(self.yaw))
        self.rear_y = self.y - ((WB_pp / 2) * math.sin(self.yaw))

    def update_pp(self, a, delta):
        self.x += self.v * math.cos(self.yaw) * dt_pp
        self.y += self.v * math.sin(self.yaw) * dt_pp
        
        #inverse
        self.wl = (self.v- math.tan(delta)*WB_pp/2)/WR_pp
        self.wr = (self.v+ math.tan(delta)*WB_pp/2)/WR_pp 
        
        #forward
        self.v =0.5*WR_pp*(self.wl+self.wr)+a * dt_pp
        self.yaw += (self.wr-self.wl)*WR_pp/ WB_pp 
        
        #rear
        self.rear_x = self.x - ((WB_pp / 2) * math.cos(self.yaw))
        self.rear_y = self.y - ((WB_pp / 2) * math.sin(self.yaw))

    def calc_distance(self, point_x, point_y):
        dx = self.rear_x - point_x
        dy = self.rear_y - point_y
        return math.hypot(dx, dy)


class State_st(object):

    def __init__(self, x=0.0, y=0.0, yaw=0.0, v=0.0):
        """Instantiate the object."""
        super(State_st, self).__init__()
        self.x = x
        self.y = y
        self.yaw = yaw
        self.v = v
        self.front_x = self.x + ((WB_st) * math.cos(self.yaw))
        self.front_y = self.y + ((WB_st) * math.sin(self.yaw))

    def update_st(self, acceleration, delta):
        """
        Update the state of the vehicle.
        Stanley Control uses bicycle model.
        :param acceleration: (float) Acceleration
        :param delta: (float) Steering
        """
        delta = np.clip(delta, -max_steer, max_steer)

        self.x += self.v * np.cos(self.yaw) * dt_st
        self.y += self.v * np.sin(self.yaw) * dt_st
        
        self.yaw += self.v / WB_st * np.tan(delta) * dt_st
        self.yaw = normalize_angle_st(self.yaw)
        self.v += acceleration * dt_st
        
        self.front_x = self.x + ((WB_st) * math.cos(self.yaw))
        self.front_y = self.y + ((WB_st) * math.sin(self.yaw))
        
        
        
class State_diff_model_st:

    def __init__(self, x=0.0, y=0.0, yaw=0.0, v=0.0,wl=0,wr=0):
         
        self.x = x
        self.y = y
        self.v = v
        self.yaw = yaw
        self.wl = wl
        self.wr = wr
        self.front_x = self.x + ((WB_st) * math.cos(self.yaw))
        self.front_y = self.y + ((WB_st) * math.sin(self.yaw))

    def update_st(self, acceleration, delta):
        
        delta = np.clip(delta, -max_steer, max_steer)
        
        self.x += self.v * np.cos(self.yaw) * dt_st
        self.y += self.v * np.sin(self.yaw) * dt_st
        
        #inverse
        self.wl = (self.v- np.tan(delta)/2)/WR_st
        self.wr = (self.v+ np.tan(delta)/2)/WR_st 
        
        #forward
        self.v =0.5*WR_st*(self.wl+self.wr)+acceleration * dt_st
        self.yaw += (self.wr-self.wl)*WR_st/ WB_st 
        self.yaw = normalize_angle_st(self.yaw)
        
        #front
        self.front_x = self.x + ((WB_st) * math.cos(self.yaw))
        self.front_y = self.y + ((WB_st) * math.sin(self.yaw))
  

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

    delta = math.atan2(2.0 * math.sin(alpha) / Lf, 1.0)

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


def main():
    #  target course
    ax = [0.0, 80.0, 200.0, 320.0, 400.0]
    ay = [0.0, 40.0, -120.0, 160.0, -120.0]
     
    
    cx, cy, cyaw, ck, s = cubic_spline_planner.calc_spline_course(
        ax, ay, ds=0.1)
    
    #-------------stanley--------------
    target_speed_st = 100.0 / 3.6  # [m/s]

     

    # st_Initial state
    state_st = State_diff_model_st(x=-0.0, y=5.0, yaw=np.radians(30.0), v=0.0)

    last_idx = len(cx)-1
    time_st = 0.0
    states_st = States()
    states_st.append(time_st, state_st)
    target_idx, _ = calc_target_index_st(state_st, cx, cy)
    
    
    #------------pure_pursuit----------------
    target_speed_pp = 100.0 / 3.6  # [m/s]

    max_simulation_time = 100.0  # max simulation time

    # pp_initial state
    state_pp = State_diff_model_pp(x=-0.0, y=-3.0, yaw=0.0, v=0.0)
     
    time_pp = 0.0
    states_pp = States()
    states_pp.append(time_pp, state_pp)
    target_course = TargetCourse_pp(cx, cy)
    target_ind, _ = target_course.search_target_index(state_pp)
    
    #time save
    distance_time_pp=[]
    distance_time_st=[]
    while (max_simulation_time >= time_pp or max_simulation_time>=time_st) and (last_idx > target_ind or last_idx > target_idx):
        
             
        #stanley
        if(target_idx<last_idx):

            ai_st = proportional_control(Kp_st,target_speed_st, state_st.v)
            di_st, target_idx = stanley_control(state_st, cx, cy, cyaw, target_idx)
            
            #stanley_update
            state_st.update_st(ai_st, di_st)
            time_st += dt_st
            distance_time_st.append(time_st)
            states_st.append(time_st, state_st)

        #pure pursuit
        if(target_ind<last_idx):
            ai_pp = proportional_control(Kp_pp, target_speed_pp, state_pp.v)
            di_pp, target_ind = pure_pursuit_steer_control(state_pp, target_course, target_ind)
            
            
            #pp_states_update
            state_pp.update_pp(ai_pp, di_pp)  # Control vehicle
            time_pp += dt_pp
            distance_time_pp.append(time_pp)
            states_pp.append(time_pp, state_pp)
            
    

        
        
        if show_animation:  # pragma: no cover
            plt.cla()
            plt.figure(1)
            # for stopping simulation with the esc key.
            plt.gcf().canvas.mpl_connect('key_release_event',
                    lambda event: [exit(0) if event.key == 'escape' else None])
            
            plt.plot(cx, cy,"k", label="course")
            
            plt.plot(states_st.x, states_st.y, "-b", label="trajectory_st")
            plt.plot(states_pp.x, states_pp.y, "-r", label="trajectory_pp")
            
            
            plt.plot(cx[target_idx], cy[target_idx], "xg", label="target_st")
            plt.annotate(str(round(state_st.v * 3.6)) + "[km/h]",
                         (cx[target_idx]+2,cy[target_idx]+2))
            
            plt.plot(cx[target_ind], cy[target_ind], "xg", label="target_pp")
            plt.annotate(str(round(state_pp.v * 3.6)) + "[km/h]:",
                         (cx[target_ind]+2,cy[target_ind]+2))
            
            plt.axis("equal")
            plt.grid(True)
            plt.legend(["path","stanley","pure_pursuit","target_index"])
            #plt.title("pp_Speed[km/h]:" + str(state_pp.v * 3.6)[:4],loc="left")
            #plt.title("st_Speed[km/h]:" + str(state_st.v * 3.6)[:4],loc="right")
            plt.xlabel('X-coordinate')
            plt.ylabel('Y-coordinate')
            plt.pause(0.001)
        

    #mse plot
    MSE_pp=[] 
    MSE_st=[]
    MSE_time_pp_plt=[]
    MSE_time_st_plt=[]
    
    
    #MSE calculate     
    for i in range(1, len(states_pp.x)):
        index_pp,mse_pp=search_target_ind_MSE(cx,cy,states_pp.x[i-1],states_pp.y[i-1])
        MSE_pp.append(mse_pp)    
        MSE_time_pp_plt.append(distance_time_pp[i-1])
        
        
        
    for j in range(1, len(states_st.x)):    
        index_st,mse_st=search_target_ind_MSE(cx,cy,states_st.x[j-1],states_st.y[j-1])
        MSE_st.append(mse_st)        
        MSE_time_st_plt.append(distance_time_st[j-1])
        
        
    #MSE graph show 
    if show_animation: 
        plt.figure("Distance Error")
        plt.plot(MSE_time_pp_plt, MSE_pp,"-r", label="trajectory_pp")
        plt.plot(MSE_time_st_plt, MSE_st,"-b", label="trajectory_st")
        plt.legend(["pure_pursuit","stanley"])
        print(len(MSE_pp),len(MSE_st))
        print(len(states_pp.x),len(states_st.x))
         
        plt.title("MSE")
        plt.grid(True)
        plt.xlabel('Time_step[s]')
        plt.ylabel('distance_error')
        plt.show()
        
    
    
if __name__ == '__main__':
    main()
#-------------------------
        
  
        

