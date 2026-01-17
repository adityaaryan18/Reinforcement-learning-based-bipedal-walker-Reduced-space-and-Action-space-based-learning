import numpy as np
from utils.trajectory_generator import FootTrajectoryGenerator, ALIPMBasedComTrajectoryGenerator
import matplotlib.pyplot as plt
# Sample parameters
dt = 0.08
step_time = 0.5    #step frequency is 2 Hz or ummm 50 ms
foot_clearance = 0.05 
start_pos = np.array([0.0, 0.0, 0.0]) #instead of FK setting initial position I am setting it at 0,0,0
start_vel = np.array([0.0, 0.0, 0.0]) #similarly, setting starting velocity
end_vel = np.array([0.0, 0.0, 0.0]) 
action = (0.2, 0.1, 0.0)
terrain_slope = np.radians(5.0)

# Initializing trajectory generator
ftg = FootTrajectoryGenerator(dt=dt)
ftg.reset_trajectory(start_pos,action,start_vel,end_vel,step_time,foot_clearance)
#bexoz after step time a new trajectory should be obtained 


posx=[]
posy=[]
posz=[]
tim=[]
while ftg.t < ftg.T:
    pos, vel, acc = ftg.get_trajectory()
    print(f"Time {ftg.t:.2f}: Pos {pos}, Vel {vel}, Acc {acc}")
    posx.append(pos[0])
    posy.append(pos[1])
    posz.append(pos[2])
    tim.append(ftg.t)


plt.figure()
plt.plot(tim, posx)
plt.figure()
plt.plot(tim, posy)
plt.figure()
plt.plot(tim, posz)


plt.show()