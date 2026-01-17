import numpy as np
import math
from scipy.linalg import expm

class FootTrajectoryGenerator():
    def __init__(self,dt):
        self.t = 0
        self.dt = dt
        self._coeff_x = np.zeros((4,)) # 3rd order poly
        self._coeff_y = np.zeros((4,)) # 3rd order poly
        self._coeff_z = np.zeros((6,)) # 5th order poly
        
    def reset_trajectory(self,start_pos,end_pos,start_vel,end_vel,step_time,foot_clearance):
        self.start_pos = start_pos
        self.end_pos   = end_pos
        self.max_clearance = foot_clearance
        x0,y0,z0 = start_pos[0],start_pos[1],start_pos[2]
        vx0,vy0,vz0 = start_vel[0],start_vel[1],start_vel[2]       
        xT,yT,zT = end_pos[0],end_pos[1],end_pos[2]
        vxT, vyT, vzT = end_vel[0],end_vel[1],end_vel[2]

        zM = max(z0,zT) + foot_clearance
        self.zM = zM
        self._coeff_x = self._compute_3rd_order_polynomial_coeff_xy(r0=x0,
                                                                    rT=xT,
                                                                    rdot0=vx0,
                                                                    rdotT=vxT,
                                                                    T=step_time)
        self._coeff_y = self._compute_3rd_order_polynomial_coeff_xy(r0=y0,
                                                                    rT=yT,
                                                                    rdot0=vy0,
                                                                    rdotT=vyT,
                                                                    T=step_time)
        self._coeff_z = self._compute_5th_order_polynomial_coeff_z(r0=z0,
                                                                   rT=zT,
                                                                   rM=zM,
                                                                   rdot0=vz0,
                                                                   rdotT=vzT,
                                                                   rdotM=0,
                                                                   T=step_time)
        self.t = 0
        self.T = step_time
    
    def get_trajectory(self):
        if self.t>=self.T:
            self.t = self.T

        x = self._coeff_x[0] + self._coeff_x[1]*self.t + self._coeff_x[2]*self.t**2 + self._coeff_x[3]*self.t**3 
        y = self._coeff_y[0] + self._coeff_y[1]*self.t + self._coeff_y[2]*self.t**2 + self._coeff_y[3]*self.t**3 
        z = self._coeff_z[0] + self._coeff_z[1]*self.t + self._coeff_z[2]*self.t**2 + self._coeff_z[3]*self.t**3 + self._coeff_z[4]*self.t**4 + self._coeff_z[5]*self.t**5
        vx = self._coeff_x[1] + 2*self._coeff_x[2]*self.t + 3*self._coeff_x[3]*self.t**2
        vy = self._coeff_y[1] + 2*self._coeff_y[2]*self.t + 3*self._coeff_y[3]*self.t**2
        vz = self._coeff_z[1] + 2*self._coeff_z[2]*self.t + 3*self._coeff_z[3]*self.t**2 + 4*self._coeff_z[4]*self.t**3 + 5*self._coeff_z[5]*self.t**4
        ax = 2*self._coeff_x[2] + 6*self._coeff_x[3]*self.t
        ay = 2*self._coeff_y[2] + 6*self._coeff_z[3]*self.t
        az = 2*self._coeff_z[2] + 6*self._coeff_z[3]*self.t + 12*self._coeff_z[4]*self.t**2 + 20*self._coeff_z[5]*self.t**3
        pos_t = np.array([x,y,z])
        vel_t = np.array([vx,vy,vz])
        acc_t = np.array([ax,ay,az]) 
    
        self.t += self.dt
        print(f"Get trajectory at t={self.t:.4f}s: pos={pos_t}, vel={vel_t}, acc={acc_t}")
        return pos_t, vel_t, acc_t 
        
    def _compute_3rd_order_polynomial_coeff_xy(self,r0,rT,rdot0,rdotT,T):
        A = np.array([[1,0,0,0],[1, T, T**2, T**3],[0,1,0,0],[0,1,2*T,3*T**2]])
        b = np.array([r0,rT,rdot0,rdotT])
        invA = np.linalg.inv(A)
        poly_coeff = invA.dot(b)
        return poly_coeff
    
    def _compute_5th_order_polynomial_coeff_z(self,r0,rT,rM,rdot0,rdotT,rdotM,T):
        midT = T/2
        A = np.array([[1,0,0,0,0,0], 
                      [1, T, T**2, T**3, T**4,T**5],
                      [1, midT, midT**2, midT**3, midT**4,midT**5],
                      [0,1,0,0,0,0],
                      [0,1,2*T,3*T**2,4*T**3,5*T**4],
                      [0,1,2*midT,3*midT**2,4*midT**3,5*midT**4]])
        b = np.array([r0,rT,rM,rdot0,rdotT,rdotM])
        invA = np.linalg.pinv(A)
        poly_coeff = invA.dot(b)
        return poly_coeff

class ALIPMBasedComTrajectoryGenerator():
    def __init__(self,env,dt):
        self.env        = env
        self.dt         = dt
        self.t          = 0
        self.g          = 9.81
        self.com_pos    = np.zeros((3,))
        self.com_vel    = np.zeros((3,))
        self.com_acc    = np.zeros((3,))
        self.mass       = self.env.total_mass

    def init_trajectory(self,init_com_pos,init_com_vel,support_foot_pos):
        self.init_com_pos = init_com_pos
        self.init_com_vel = init_com_vel
        x       = init_com_pos[0] - support_foot_pos[0] 
        y       = init_com_pos[1] - support_foot_pos[1]
        Lx      = -self.mass*self.init_com_pos[2]*init_com_vel[1]
        Ly      =  self.mass*self.init_com_pos[2]*init_com_vel[0]
        self.s0 = np.array([x, y, Lx, Ly])
        self.p0 = support_foot_pos
        self.t  = 0
        self.com_height = init_com_pos[2]
        self.omega = math.sqrt(self.g/self.com_height)

    def get_trajectory(self):
        t = self.t
        A = np.zeros((4,4))
        A[0][3] = 1/(self.mass*self.com_height)
        A[1][2] = -1/(self.mass*self.com_height)
        A[2][1] = -self.mass*self.g
        A[3][0] = self.mass*self.g
        Abar    = np.eye(4) + (A * t) + ((1/2) * (A * t) @ (A * t)) + ((1/6) * (A * t) @ (A * t) @ (A * t)) + ((1/24) * (A * t) @ (A * t) @ (A * t) @ (A * t))
        s1      = Abar@self.s0 #wrt stance feet
        x_t     = s1[0] + self.p0[0] 
        y_t     = s1[1] + self.p0[1]
        vx_t    =  s1[3]/(self.mass*self.com_height)
        vy_t    = -s1[2]/(self.mass*self.com_height)
        com_pos_t = np.array([x_t,y_t,self.com_height]) #in world frame
        com_vel_t = np.array([vx_t,vy_t,0])
        com_acc_x = (self.omega**2)*s1[0]
        com_acc_t = np.zeros((3,))
        com_acc_t[0] = com_acc_x
        self.t += self.dt
        return com_pos_t,com_vel_t,com_acc_t