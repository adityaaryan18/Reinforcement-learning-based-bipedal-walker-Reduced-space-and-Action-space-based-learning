import numpy as np
import qpSWIFT as qp
import casadi as ca

class WholeBodyController():
    def __init__(self,env,args):
        self.env = env
        self.nv = self.env.nv
        self.nu = self.env.nu
        self.torq_weights = args['joint_torque_control_cost']
        self.force_weights = args['force_control_cost']
        
        self.torq_min = np.array([-1000,-1000,-1000,-1000,-1000,-1000])
        self.torq_max = np.array([1000,1000,1000,1000,1000,1000])
        
        self.num_force = 1 #represent 1 leg
        self.n_qp = self.nv + self.nu + 6 # default [qddot(nv,1),tau(nu,1),F_l(Fx,Fy,Fz), F_r]
        self.R_tau = self.torq_weights*np.eye(self.nu)

    def get_joint_torque_cost(self):
        H_tau = self.R_tau
        g_tau = np.zeros(self.nu,)
        return H_tau, g_tau
    
    def get_force_cost(self,num_force):
        self.R_force = self.force_weights*np.eye(3*num_force)
        H_force = self.R_force
        g_force = np.zeros(3*num_force,)
        return H_force,g_force
    
    def get_eq_constraints(self,contact_flag):
        """
        H: mass matrix 12x12
        tau: actuated torques 6x1
        f: ground reaction forces fx, fy, fz
        """
        lfoot_pjac = self.env.lfoot_pjac_full #foot pos jac 3x12
        rfoot_pjac = self.env.rfoot_pjac_full
        J_r = np.empty((0,self.nv)) 
        J_l = np.empty((0,self.nv)) 

        lfoot_contact = contact_flag['left']
        rfoot_contact = contact_flag['right']

        if rfoot_contact:
            J_r = np.concatenate((J_r,rfoot_pjac),axis=0)

        if lfoot_contact:
            J_l = np.concatenate((J_l,lfoot_pjac),axis=0)

        J = np.vstack((J_r,J_l))

        H = self.env.H
        C = -1*self.env.C
        S = self.env.act_sel_matrix
        A = np.hstack((H, -S.T, -J.T)) 
        b = C.flatten()
        return A,b
    
    def get_ineq_constraints(self):
        '''
        Encodes GX<=h
        '''
        '''
        push off force constraints: 
        -mu*fz <= fx <= mu*fz
        -mu*fz <= fy <= mu*fz
        0 <= fz <= f_z_max
        torue constraints:
        tau_min <= tau <= tau_max
        ''' 

        n_force_ineq = 5 #2 for fx, 2 for fy and 1 for fz (no fzmax constraint defined for now) 
        n_ineq = 2*self.nu + n_force_ineq*self.num_force
        G = np.empty((0,self.n_qp)) #n_qp = nv+nu+6 (#f=3*2)
        h = np.empty((0,))

        # add joint torque limits -tau_min <= tau <= tau_max
        G_tau = np.zeros((2*self.nu,self.n_qp))
        G_tau[0:self.nu,self.nv:self.nv+self.nu] = np.eye(self.nu)
        G_tau[self.nu:2*self.nu,self.nv:self.nv+self.nu] = -np.eye(self.nu)
        h_tau = np.hstack([self.torq_max,-self.torq_min]).reshape(2*self.nu)
        G = np.concatenate((G,G_tau),axis=0)
        h = np.concatenate((h,h_tau)) 

        # add force friction cone constraints
        mu = self.env.friction_coeffs[0]

        ineq = np.array([
            #fx    fy     fz
            [-1,    0,   -mu],
            [1,    0,   -mu],
            [0,   -1,   -mu],
            [0,    1,   -mu],
            [0,    0,    -1],
        ])

        if self.num_force == 1:
            G_force = np.zeros((n_force_ineq, self.n_qp))    
            G_force[:,self.nu+self.nv:self.n_qp] = ineq
            h_force = np.zeros(n_force_ineq,)

        if self.num_force == 2:
            G_force = np.zeros((n_force_ineq*self.num_force, self.n_qp))    
            G_force[0:n_force_ineq,self.nv+self.nu:self.nv+self.nu+3] = ineq
            G_force[n_force_ineq:n_force_ineq*self.num_force,self.nv+self.nu+3:self.n_qp]    = ineq
            h_force = np.zeros(n_force_ineq*self.num_force,)
        G = np.concatenate((G,G_force),axis=0)
        h = np.concatenate((h,h_force)) 

        return G,h
    
    def get_action(self,H_qddot,g_qddot,contact_flag):

        lfoot_contact = int(contact_flag['left'])
        rfoot_contact = int(contact_flag['right'])

        self.num_force = 0

        self.num_force = 0
        self.n_qp = self.nu + self.nv + 3*lfoot_contact + 3*rfoot_contact # fx, fy, fz force in each foot
        self.num_force = lfoot_contact + rfoot_contact

        H_qddot = H_qddot
        g_qddot = g_qddot

        H_tau,g_tau     = self.get_joint_torque_cost()
        H_force,g_force = self.get_force_cost(self.num_force)

        H_qp = np.zeros((self.n_qp,self.n_qp))
        g_qp = np.zeros(self.n_qp,)
        
        H_qp[0:self.nv,0:self.nv] = H_qddot
        H_qp[self.nv:self.nv+self.nu,self.nv:self.nv+self.nu] = H_tau
        H_qp[self.nv+self.nu:self.n_qp,self.nv+self.nu:self.n_qp] = H_force
        
        g_qp[0:self.nv] = g_qddot
        g_qp[self.nv:self.nv+self.nu] = g_tau
        g_qp[self.nu+self.nv:self.n_qp] = g_force

        A, b = self.get_eq_constraints(contact_flag)
        G, h = self.get_ineq_constraints()

        #solve qp using qpswift
        result = qp.run(g_qp,h,H_qp,G,A,b, opts={'MAXITER':199,'VERBOSE':0,'OUTPUT':1})
        solution = np.array(result['sol'])

        q_ddot, tau, ftot = solution[:self.nv], solution[self.nv:self.nv+self.nu], solution[self.nv+self.nu:]
        f = np.zeros((6,))
        if lfoot_contact and not rfoot_contact:
            # left force comes from QP and right force is 0
            f[0:3] = ftot
        if rfoot_contact and not lfoot_contact:
            f[3:6] = ftot
        if lfoot_contact and rfoot_contact:
            f = ftot

        return q_ddot, tau, f # returns qddot, tau, f(fleft_force,fright_force)