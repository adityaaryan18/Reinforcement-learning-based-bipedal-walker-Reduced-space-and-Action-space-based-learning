import matplotlib.pyplot as plt
import numpy as np
import os
import sys
cwd = os.getcwd()
sys.path.append(cwd)

exp_dir = os.getcwd() 
folder_path = os.path.abspath(exp_dir)
filename = 'biped_data.txt'
file_path = os.path.join(folder_path,filename)
data = np.loadtxt(file_path)
time                = data[:,0]
lfoot_ref_pos_x     = data[:,1]
lfoot_ref_pos_y     = data[:,2]
lfoot_ref_pos_z     = data[:,3]
rfoot_ref_pos_x     = data[:,4]
rfoot_ref_pos_y     = data[:,5]
rfoot_ref_pos_z     = data[:,6]


# User-defined desired values (constants)
desired_vel_x = 0.4  # Desired COM velocity in X (m/s)
desired_vel_y = 0.0  # Desired COM velocity in Y (m/s)
desired_vel_z = 0.0  # Desired COM velocity in Z (m/s)

desired_roll = 0.0   # Desired torso roll (rad)
desired_pitch = 0.0  # Desired torso pitch (rad)
desired_yaw = 0.0    # Desired torso yaw (rad)

# Plot 1: COM Position
plt.figure()  

#THIS IS REFERENCE FOOT POSITION


plt.plot(time, lfoot_ref_pos_x, label='Left foot reference position in x', color='red')
plt.xlabel('Time (s)')
plt.ylabel('Position (m)')
plt.title('L foot x')
plt.legend()
plt.grid()


plt.plot(time, lfoot_ref_pos_y, label='Left foot reference position in y', color='blue')
plt.xlabel('Time (s)')
plt.ylabel('Position (m)')
plt.title('L foot y')
plt.legend()
plt.grid()


plt.plot(time, lfoot_ref_pos_z, label='Left foot reference position in z', color='green')
plt.xlabel('Time (s)')
plt.ylabel('Position (m)')
plt.title('Left Foot')
plt.legend()
plt.grid()


plt.figure()
plt.plot(time, rfoot_ref_pos_x, label='Right foot reference position in x', color='yellow')
plt.xlabel('Time (s)')
plt.ylabel('Position (m)')
plt.title('r foot x')
plt.legend()
plt.grid()


plt.plot(time, rfoot_ref_pos_y, label='Right foot reference position in y', color='pink')
plt.xlabel('Time (s)')
plt.ylabel('Position (m)')
plt.title('r foot y')
plt.legend()
plt.grid()


plt.plot(time, rfoot_ref_pos_z, label='Right foot reference position in z', color='purple')
plt.xlabel('Time (s)')
plt.ylabel('Position (m)')
plt.title('Right foot')
plt.legend()
plt.grid()
plt.tight_layout()

# plt.subplot(1, 3, 1)
# plt.plot(time, com_pos_x, label='COM X', color='blue')
# plt.plot(time, com_ref_x, label='com_ref_x', color='purple')
# plt.xlabel('Time (s)')
# plt.ylabel('Position (m)')
# plt.title('COM Position X')
# plt.legend()
# plt.grid()

# # 2. COM Position Y
# plt.subplot(1, 3, 2)
# plt.plot(time, com_pos_y, label='COM Y', color='green')
# plt.plot(time, com_ref_y, label='com_ref_y', color='purple')
# plt.xlabel('Time (s)')
# plt.ylabel('Position (m)')
# plt.title('COM Position Y')
# plt.legend()
# plt.grid()

# # 3. COM Position Z
# plt.subplot(1, 3, 3)
# plt.plot(time, com_pos_z, label='COM Z', color='red')
# plt.plot(time, com_ref_z, label='com_ref_z', color='purple')
# plt.xlabel('Time (s)')
# plt.ylabel('Position (m)')
# plt.title('COM Position Z')
# plt.legend()
# plt.grid()

# plt.tight_layout()

# # Plot 2: COM Velocity with Desired Values
# plt.figure(2, figsize=(15, 5))  

# # 1. COM Velocity X
# plt.subplot(1, 3, 1)
# plt.plot(time, com_vel_x, label='COM Vel X', color='blue')
# plt.plot(time, com_ref_vx, label='COM ref Vel X', color='purple')
# plt.axhline(y=desired_vel_x, color='blue', linestyle='--', label='Desired Vel X')
# plt.xlabel('Time (s)')
# plt.ylabel('Velocity (m/s)')
# plt.title('COM Velocity X')
# plt.legend()
# plt.grid()

# # 2. COM Velocity Y
# plt.subplot(1, 3, 2)
# plt.plot(time, com_vel_y, label='COM Vel Y', color='green')
# plt.plot(time, com_ref_vy, label='COM ref Vel Y', color='purple')
# plt.axhline(y=desired_vel_y, color='green', linestyle='--', label='Desired Vel Y')
# plt.xlabel('Time (s)')
# plt.ylabel('Velocity (m/s)')
# plt.title('COM Velocity Y')
# plt.legend()
# plt.grid()

# # 3. COM Velocity Z
# plt.subplot(1, 3, 3)
# plt.plot(time, com_vel_z, label='COM Vel Z', color='red')
# plt.plot(time, com_ref_vz, label='COM ref Vel Z', color='purple')
# plt.axhline(y=desired_vel_z, color='red', linestyle='--', label='Desired Vel Z')
# plt.xlabel('Time (s)')
# plt.ylabel('Velocity (m/s)')
# plt.title('COM Velocity Z')
# plt.legend()
# plt.grid()

# plt.tight_layout()

# # Plot 3: Torso Orientation with Desired Values
# plt.figure(3, figsize=(15, 5))  

# # 1. Torso Roll
# plt.subplot(1, 3, 1)
# plt.plot(time, torso_roll, label='Torso Roll', color='purple')
# plt.axhline(y=desired_roll, color='purple', linestyle='--', label='Desired Roll')
# plt.xlabel('Time (s)')
# plt.ylabel('Angle (rad)')
# plt.title('Torso Roll')
# plt.legend()
# plt.grid()

# # 2. Torso Pitch
# plt.subplot(1, 3, 2)
# plt.plot(time, torso_pitch, label='Torso Pitch', color='orange')
# plt.axhline(y=desired_pitch, color='orange', linestyle='--', label='Desired Pitch')
# plt.xlabel('Time (s)')
# plt.ylabel('Angle (rad)')
# plt.title('Torso Pitch')
# plt.legend()
# plt.grid()

# # 3. Torso Yaw
# plt.subplot(1, 3, 3)
# plt.plot(time, torso_yaw, label='Torso Yaw', color='brown')
# plt.axhline(y=desired_yaw, color='brown', linestyle='--', label='Desired Yaw')
# plt.xlabel('Time (s)')
# plt.ylabel('Angle (rad)')
# plt.title('Torso Yaw')
# plt.legend()
# plt.grid()

# plt.tight_layout()

# # Plot 4: Swing leg torque
# plt.figure(4, figsize=(15, 5))  

# # 1. sw_tor_hip
# plt.subplot(1, 3, 1)
# plt.plot(time, sw_tor_hip, label='sw_tor_hip', color='purple')
# plt.xlabel('Time (s)')
# plt.title('sw_tor_hip(abduction adduction) [Nm]')
# plt.legend()
# plt.grid()

# # 2. sw_tor_thigh
# plt.subplot(1, 3, 2)
# plt.plot(time, sw_tor_thigh, label='sw_tor_thigh', color='purple')
# plt.xlabel('Time (s)')
# plt.title('sw_tor_thigh(felxion extension) [Nm]')
# plt.legend()
# plt.grid()

# # 3. sw_tor_shank
# plt.subplot(1, 3, 3)
# plt.plot(time, sw_tor_shank, label='sw_tor_shank', color='purple')
# plt.xlabel('Time (s)')
# plt.title('sw_tor_shank(felxion extension) [Nm]')
# plt.legend()
# plt.grid()

# plt.tight_layout()

# # Plot 5: Stance leg torque
# plt.figure(5, figsize=(15, 5))  

# # 1. st_tor_hip
# plt.subplot(1, 3, 1)
# plt.plot(time, st_tor_hip, label='st_tor_hip', color='purple')
# plt.xlabel('Time (s)')
# plt.title('st_tor_hip(abduction adduction) [Nm]')
# plt.legend()
# plt.grid()

# # 2. st_tor_thigh
# plt.subplot(1, 3, 2)
# plt.plot(time, st_tor_thigh, label='st_tor_thigh', color='purple')
# plt.xlabel('Time (s)')
# plt.title('st_tor_thigh(felxion extension) [Nm]')
# plt.legend()
# plt.grid()

# # 3. st_tor_shank
# plt.subplot(1, 3, 3)
# plt.plot(time, st_tor_shank, label='st_tor_shank', color='purple')
# plt.xlabel('Time (s)')
# plt.title('st_tor_shank(felxion extension) [Nm]')
# plt.legend()
# plt.grid()

# plt.tight_layout()

# # Plot 6: Swing foot Position
# plt.figure(6, figsize=(15, 5))  

# # 1. Swing foot Position X
# plt.subplot(1, 3, 1)
# plt.plot(time, swfoot_x, label='swfoot_x', color='blue')
# plt.plot(time, sw_foot_ref_pos_x, label='sw_foot_ref_pos_x', color='purple')
# plt.xlabel('Time (s)')
# plt.ylabel('Position (m)')
# plt.title('Swing foot Position X')
# plt.legend()
# plt.grid()

# # 2. Swing foot Position Y
# plt.subplot(1, 3, 2)
# plt.plot(time, swfoot_y, label='swfoot_y', color='blue')
# plt.plot(time, sw_foot_ref_pos_y, label='sw_foot_ref_pos_y', color='purple')
# plt.xlabel('Time (s)')
# plt.ylabel('Position (m)')
# plt.title('Swing foot Position Y')
# plt.legend()
# plt.grid()

# # 2. Swing foot Position Z
# plt.subplot(1, 3, 3)
# plt.plot(time, swfoot_z, label='swfoot_z', color='blue')
# plt.plot(time, sw_foot_ref_pos_z, label='sw_foot_ref_pos_z', color='purple')
# plt.xlabel('Time (s)')
# plt.ylabel('Position (m)')
# plt.title('Swing foot Position Z')
# plt.legend()
# plt.grid()

# plt.tight_layout()

# # Plot 7: Stance foot Position
# plt.figure(7, figsize=(15, 5))  

# # 1. Stance foot Position X
# plt.subplot(1, 3, 1)
# plt.plot(time, stfoot_x, label='stfoot_x', color='blue')
# plt.xlabel('Time (s)')
# plt.ylabel('Position (m)')
# plt.title('Stance foot Position X')
# plt.legend()
# plt.grid()

# # 2. Stance foot Position Y
# plt.subplot(1, 3, 2)
# plt.plot(time, stfoot_y, label='stfoot_y', color='blue')
# plt.xlabel('Time (s)')
# plt.ylabel('Position (m)')
# plt.title('Stance foot Position Y')
# plt.legend()
# plt.grid()

# # 3. Stance foot Position Z
# plt.subplot(1, 3, 3)
# plt.plot(time, stfoot_z, label='stfoot_z', color='blue')
# plt.xlabel('Time (s)')
# plt.ylabel('Position (m)')
# plt.title('Stance foot Position Z')
# plt.legend()
# plt.grid()

# plt.tight_layout()

# # Plot 8: Actions from high level control
# plt.figure(8, figsize=(15, 5))  

# # 1. step forward
# plt.subplot(1, 3, 1)
# plt.plot(time, fp_x, label='fp_x', color='blue')
# plt.xlabel('Time (s)')
# plt.ylabel('Position (m)')
# plt.title('Step forward action from high control')
# plt.legend()
# plt.grid()

# # 2. step lateral
# plt.subplot(1, 3, 2)
# plt.plot(time, fp_y, label='fp_y', color='blue')
# plt.xlabel('Time (s)')
# plt.ylabel('Position (m)')
# plt.title('Step lateral action from high control')
# plt.legend()
# plt.grid()

# # 3. step forward
# plt.subplot(1, 3, 3)
# plt.plot(time, fp_t, label='fp_t', color='blue')
# plt.xlabel('Time (s)')
# plt.ylabel('Time (s)')
# plt.title('Step time action from high control')
# plt.legend()
# plt.grid()

# plt.tight_layout()

# # Plot 9: plane motion
# plt.figure(9, figsize=(15, 5))  

# # 1. sagittal
# plt.subplot(1,3,1)
# plt.plot(lfoot_pos_x,lfoot_pos_z,'b',linewidth=2)
# plt.plot(rfoot_pos_x,rfoot_pos_z,'r',linewidth=2)
# plt.plot(com_pos_x,com_pos_z,'k',linewidth=2)
# plt.legend(['lfoot','rfoot','com'])
# plt.xlabel('X [m]')
# plt.ylabel('Z [m]')
# plt.legend(['lfoot','rfoot','com'])
# plt.title('Sagittal plane (x-z) motion')
# plt.grid(True)

# # 2. frontal
# plt.subplot(1,3,2)
# plt.plot(lfoot_pos_y,lfoot_pos_z,'b',linewidth=2)
# plt.plot(rfoot_pos_y,rfoot_pos_z,'r',linewidth=2)
# plt.plot(com_pos_y,com_pos_z,'k',linewidth=2)
# plt.legend(['lfoot','rfoot','com'])
# plt.xlabel('Y [m]')
# plt.ylabel('Z [m]')
# plt.legend(['lfoot','rfoot','com'])
# plt.title('Frontal plane (y-z) motion')
# plt.grid(True)

# # 3. x-y
# plt.subplot(1,3,3)
# plt.plot(lfoot_pos_x,lfoot_pos_y,'b',linewidth=2)
# plt.plot(rfoot_pos_x,rfoot_pos_y,'r',linewidth=2)
# plt.plot(com_pos_x,com_pos_y,'k',linewidth=2)
# plt.legend(['lfoot','rfoot','com'])
# plt.xlabel('X [m]')
# plt.ylabel('Y [m]')
# plt.legend(['lfoot','rfoot','com'])
# plt.title('x-y plane motion')
# plt.grid(True)


# # Plot 10: position vs time
# plt.figure(10, figsize=(15, 5))  

# # 1. x
# plt.subplot(1,3,1)
# plt.plot(time,lfoot_pos_x,'b',linewidth=2)
# plt.plot(time,rfoot_pos_x,'r',linewidth=2)
# plt.plot(time,com_pos_x,'k',linewidth=2)
# plt.legend(['lfoot','rfoot','com'])
# plt.xlabel('Time [s]')
# plt.ylabel('X [m]')
# plt.legend(['lfoot','rfoot','com'])
# plt.title('X vs t')
# plt.grid(True)

# # 1. y
# plt.subplot(1,3,2)
# plt.plot(time,lfoot_pos_y,'b',linewidth=2)
# plt.plot(time,rfoot_pos_y,'r',linewidth=2)
# plt.plot(time,com_pos_y,'k',linewidth=2)
# plt.legend(['lfoot','rfoot','com'])
# plt.xlabel('Time [s]')
# plt.ylabel('Y [m]')
# plt.legend(['lfoot','rfoot','com'])
# plt.title('Y vs t')
# plt.grid(True)

# 3. z
# plt.subplot(1,3,3)
# plt.plot(time,lfoot_pos_z,'b',linewidth=2)
# plt.plot(time,rfoot_pos_z,'r',linewidth=2)
# plt.plot(time,com_pos_z,'k',linewidth=2)
# plt.legend(['lfoot','rfoot','com'])
# plt.xlabel('Time [s]')
# plt.ylabel('Z [m]')
# plt.legend(['lfoot','rfoot','com'])
# plt.title('Z vs t')
# plt.grid(True)

plt.tight_layout()

# Show all plots simultaneously
plt.show(block=False)

# Keep the script running until all plot windows are closed
plt.show()
