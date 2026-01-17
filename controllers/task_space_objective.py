import numpy as np
import qpSWIFT as qp
import casadi as ca

class FootPositionTask():
    def __init__(self,env,w=50,Kp=800,Kd=20,Kd_contact=20,foot='left'):
        self.env = env
        self.Kp  = Kp*np.diag([1,1,1])
        self.Kd  = Kd*np.diag([1,1,1])
        self.Kd_contact = Kd_contact*np.diag([1,1,1])
        self.Q    = w*np.eye(3)
        self.foot = foot
    
    def get_cost(self,foot_pos_ref=np.zeros(3,),foot_vel_ref=np.zeros(3,),foot_acc_ref=np.zeros(3,),mode='track'): # modes are track and damp
        '''
        Return H and g cost matrix of the form 0.5*X'@H@X + g'@X
        '''
        J,Jdotqdot = self.env.get_foot_pjac(self.foot)
        foot_pos,foot_vel = self.env.get_foot_pos_vel(self.foot)
        if mode == 'track':
            cmd_task_dyn = foot_acc_ref + self.Kp @ (foot_pos_ref - foot_pos) + self.Kd @(foot_vel_ref - foot_vel)
        if mode == 'damp':
            cmd_task_dyn = -self.Kd_contact@(foot_vel - foot_vel_ref)
        H = J.T@self.Q@J
        g = -J.T@self.Q.T@(cmd_task_dyn - Jdotqdot)
        return H,g
    
class LinearMomentumTask():
    def __init__(self,env,w=50,Kp=16000,Kd=4000):
        self.env = env
        self.Kp  = Kp*np.diag([0,0,1])
        self.Kd  = Kd*np.diag([0,0,1])
        self.Q = w*np.eye(3)
    
    def get_cost(self,com_pos_ref,com_vel_ref,com_acc_ref):
        J,Jdotqdot = self.env.get_com_gen_pjac()
        com_pos,com_vel = self.env.get_com_pos_vel()
        cmd_task_dyn = com_acc_ref + self.Kp@(com_pos_ref-com_pos) + self.Kd@(com_vel_ref-com_vel)
        H = J.T@self.Q@J
        g = -J.T@self.Q.T@(cmd_task_dyn - Jdotqdot)
        return H,g
    
class TorsoOrientationTask():
    def __init__(self,env,w=50,Kp=1600,Kd=80):
        self.env = env
        self.Kp  = Kp*np.diag([1,1,1])
        self.Kd  = Kd*np.diag([1,1,1])
        self.Q = w*np.eye(3)
        
    def get_cost(self,torso_euler_ori_ref,torso_w_ref,torso_wdot_ref):
        J,Jdotqdot = self.env.get_torso_com_jacobian()
        torso_euler_ori = self.env.torso_euler_ori
        torso_w = self.env.torso_w
        cmd_task_dyn = torso_wdot_ref + self.Kp @ (torso_euler_ori_ref - torso_euler_ori) + self.Kd @(torso_w_ref - torso_w)
        H = J.T@self.Q@J
        g = (-J.T@self.Q.T)@(cmd_task_dyn - Jdotqdot)
        return H,g
    
class JointTrackingTask(): 
    def __init__(self,env,w=0.5,Kp=100,Kd=10):
        self.env = env
        self.nu = self.env.nu #6
        self.nv = self.env.nv #12
        self.Kp = Kp*np.eye(self.nv)
        self.Kd = Kd*np.eye(self.nv)
        self.Q = w*np.eye(self.nv) 
        self.Kp[0:6,0:6] = np.zeros((6,6)) # floating base related entries made 0
        self.Kd[0:6,0:6] = np.zeros((6,6)) # floating base related entries made 0
        self.Q[0:6,0:6]  = np.zeros((6,6)) # floating base related entries made 0      
    
    def get_cost(self,qpos_des,qvel_des):
        #data.qpos have 13 entries, starting 7 (3+4) are floating base related
        #data.qvel have 12 entries, starting 6 (3+3) are floating base related
        qpos = np.array([*np.zeros(6),*self.env.data.qpos[-self.nu:]]) #not considering floating base related entries
        qpos_des = np.array([*np.zeros(6),*qpos_des[-self.nu:]])
        qvel = self.env.data.qvel
        cmd_task_dyn = self.Kp@(qpos_des-qpos) + self.Kd@(qvel_des - qvel) 
        H = self.Q
        g = -self.Q.T@cmd_task_dyn
        return H, g
