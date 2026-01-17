from inspect import istraceback
import numpy as np
import math
import mujoco as mj
import mujoco_viewer
import os

class BipedEnv():
        
    class BodyIndex():
        
        LEFT_HIP_JOINT_SITE     = 0
        LEFT_FOOT_SITE          = 1
        RIGHT_HIP_JOINT_SITE    = 2
        RIGHT_FOOT_SITE         = 3

        TORSO                   = 1
        LEFT_HIP                = 2
        LEFT_THIGH              = 3
        LEFT_SHANK              = 4
        RIGHT_HIP               = 5
        RIGHT_THIGH             = 6
        RIGHT_SHANK             = 7
        

        i_st                     = 1
        i_end                    = 7

    class JointDOF_ADR():

        LHIP    = 6
        LTHIGH  = 7
        LSHANK  = 8

        RHIP    = 9
        RTHIGH  = 10
        RSHANK  = 11

    class QPOS_ADR():

        LHIP    = 7
        LTHIGH  = 8
        LSHANK  = 9

        RHIP    = 10
        RTHIGH  = 11
        RSHANK  = 12


    def __init__(self,args):
        self.is_render      = args['is_render']
        self.xml_file       = args['xml_file']
        xml_directory       = os.getcwd() + "/env"
        self.xml_path       = os.path.join(xml_directory,self.xml_file)
        self.cam_azi        = args['cam_azi']
        self.cam_ele        = args['cam_ele']
        self.cam_dist       = args['cam_dist']
        self.mass =args['mass']
        self._mj_init()             # initialize mujoco data structures
        self.is_alive       = True

        self.nv             = self.model.nv
        self.nq             = self.model.nq
        self.nu             = self.model.nu


        # From here starts environment variables used for control and analysis

        self.lfoot_pjac_full     = np.zeros((3, self.model.nv))
        self.rfoot_pjac_full     = np.zeros((3, self.model.nv))

        self.lfoot_pjac     = np.zeros((3, 3)) #related to only three joints: hip, thigh and knee
        self.rfoot_pjac     = np.zeros((3, 3))
        
        self.lfoot_pjacdot  = np.zeros((3, self.model.nv))
        self.rfoot_pjacdot  = np.zeros((3, self.model.nv))

        self.torso_com_rjac    = np.zeros((3, self.model.nv))
        self.torso_com_rjacdot = np.zeros((3, self.model.nv))

        self.jac_init_flag = True
        self.lfoot_pjac_prev  = np.zeros((3, self.model.nv))
        self.rfoot_pjac_prev  = np.zeros((3, self.model.nv))

        self.torso_com_rjac_prev = np.zeros((3,self.model.nv))

        A = np.empty((3,0))
        for i in range(1,self.model.nbody): 
            A = np.concatenate((A,np.diag([self.model.body_mass[i],self.model.body_mass[i],self.model.body_mass[i]])),axis=1)
        self.centroidal_mass_matrix = A # computed only once at initialization as it is constant
        
        self.lfoot_pos      = np.zeros(3,)  
        self.lfoot_vel      = np.zeros(3,) 
        self.rfoot_pos      = np.zeros(3,) 
        self.rfoot_vel      = np.zeros(3,)

        self.lhip_joint_pos  = np.zeros(3,)
        self.rhip_joint_pos  = np.zeros(3,)

        self.lfoot_contact_flag = True
        self.rfoot_contact_flag = True

        self.torso_pos      = None
        self.torso_xpos     = None
        self.torso_ypos     = None
        self.torso_zpos     = None
        self.torso_ori_q    = None

        self.torso_euler_ori    = None
        self.torso_roll         = None
        self.torso_roll_rate    = None
        self.torso_pitch        = None
        self.torso_pitch_rate   = None
        self.torso_yaw          = None
        self.torso_yaw_rate     = None

        self.torso_vel          = None
        self.torso_w            = None
        
        self.com_pos = None
        self.com_vel = None

        self.H = np.zeros((self.model.nv,self.model.nv))
        self.C = np.zeros((self.model.nv,1))

        self.act_sel_matrix = np.zeros((self.model.nu,self.model.nv))
        self.act_sel_matrix[:,6:] = np.identity(self.model.nu)

        self.ltree_begin = self.JointDOF_ADR.LHIP
        self.rtree_begin = self.JointDOF_ADR.RHIP

        self.ltree_end = self.JointDOF_ADR.LSHANK
        self.rtree_end = self.JointDOF_ADR.RSHANK

        self.ltree_H = np.zeros((3,3))
        self.rtree_H = np.zeros((3,3))
        self.ltree_C = np.zeros((3,))
        self.rtree_C = np.zeros((3,))

        self.lfootR = np.zeros((3,3))
        self.rfootR = np.zeros((3,3))
        
        self.right_foot_offset_from_hip_x = 0.035
        self.right_foot_offset_from_hip_y = -0.0599
        self.left_foot_offset_from_hip_x = 0.035
        self.left_foot_offset_from_hip_y = 0.0599
        self.right_hip_offset_from_torso = np.array([0.0, -0.0636, 0.0])
        self.left_hip_offset_from_torso = np.array([0.0, 0.0636, 0.0])

        self.com_stack_pjac = None
        self.com_stack_pjacdot = None
        self.com_stack_pjac_prev = None
        

        
        mj.mj_forward(self.model,self.data)
        # update robot states at initialization
        self.update_robot_states()
        
        # robot physical parameters relevant for control
        self.torso_mass    = self.model.body_mass[self.BodyIndex.TORSO]
        self.hip_mass    = self.model.body_mass[self.BodyIndex.RIGHT_HIP]+self.model.body_mass[self.BodyIndex.LEFT_HIP]
        self.thigh_mass  = self.model.body_mass[self.BodyIndex.RIGHT_THIGH] + self.model.body_mass[self.BodyIndex.LEFT_THIGH]
        self.shank_mass  = self.model.body_mass[self.BodyIndex.RIGHT_SHANK] + self.model.body_mass[self.BodyIndex.LEFT_SHANK]
        self.total_mass  = self.torso_mass+self.hip_mass + self.thigh_mass + self.shank_mass   

        self.friction_coeffs = [self.model.geom_friction[7][0], self.model.geom_friction[4][0]] # Right and Left shank (foot)
        # print(self.friction_coeffs)
        


    def tilt_gravity_field(self,angle):
        self.model.opt.gravity[0] =  9.8 * np.sin(angle*math.pi/180)
        self.model.opt.gravity[2] = -9.8 * np.cos(angle*math.pi/180) 
        self.gravity     = np.linalg.norm(self.model.opt.gravity)


    def set_leg_configuration(self,leg,hip_q = 0,thigh_q = 0,shank_q=0):
        if leg == 'left':
            self.data.qpos[self.QPOS_ADR.LHIP] = hip_q
            self.data.qpos[self.QPOS_ADR.LTHIGH] = thigh_q
            self.data.qpos[self.QPOS_ADR.LSHANK] = shank_q
        if leg == 'right':
            self.data.qpos[self.QPOS_ADR.RHIP] = hip_q
            self.data.qpos[self.QPOS_ADR.RTHIGH] = thigh_q
            self.data.qpos[self.QPOS_ADR.RSHANK] = shank_q

        mj.mj_forward(self.model,self.data)
        self.update_robot_states() 

    def update_robot_states(self):
        # print(self.data.qpos)
        # print("****")
        self._compute_jacobians()
        self.update_foot_states()
        self.update_contact_flag()
        self.update_eom_parameters()

        self.torso_pos = self.data.qpos[0:3]#xpos[self.BodyIndex.TORSO]
        
        self.lhip_joint_pos = self.data.site_xpos[self.BodyIndex.LEFT_HIP_JOINT_SITE]
        self.rhip_joint_pos = self.data.site_xpos[self.BodyIndex.RIGHT_HIP_JOINT_SITE]
        

        self.com_pos = self.data.subtree_com[0]
        mj.mj_subtreeVel(self.model,self.data)
        self.com_vel = self.data.subtree_linvel[0]

        torso_ori_q             = self.data.xquat[self.BodyIndex.TORSO]
        self.torso_ori_q        = torso_ori_q
        self.torso_w            = self.data.qvel[3:6]#self.data.cvel[self.BodyIndex.TORSO,0:3]
        self.torso_euler_ori    = quat2euler(torso_ori_q)
        self.torso_roll         = self.torso_euler_ori[0]
        self.torso_roll_rate    = self.torso_w[0]
        self.torso_pitch        = self.torso_euler_ori[1]
        self.torso_pitch_rate   = self.torso_w[1]
        self.torso_yaw          = self.torso_euler_ori[2]
        self.torso_yaw_rate     = self.torso_w[2]

        self.torso_vel          = self.data.qvel[0:3]#cvel[self.BodyIndex.TORSO,3:6]

        self.lfootR = self.data.ximat[self.BodyIndex.LEFT_SHANK].reshape((3,3))
        self.rfootR = self.data.ximat[self.BodyIndex.RIGHT_SHANK].reshape((3,3))
        

    def update_cntrl(self,rtree_torq,ltree_torq):
        self.data.ctrl[0:3] = ltree_torq
        self.data.ctrl[3:6] = rtree_torq

    def step(self,rtree_torq=np.zeros((3,)),ltree_torq=np.zeros((3,))):
        self.update_cntrl(rtree_torq,ltree_torq)
        mj.mj_step(self.model,self.data)
        if self.is_render:
            self.render()
        self.update_robot_states()
        self.check_if_alive()

    def set_state(self,state):
        # sets robot states qpos and qvel
        qpos = state[0]
        qvel = state[1]
        self.data.qpos = qpos
        self.data.qvel = qvel
        
    def check_if_alive(self):
        self.is_alive = True if (self.torso_pos[2] > 0.25 and self.torso_pos[2] < 1.25) else False
        #self.is_alive = self.is_alive and self.viewer.is_alive

    def _compute_jacobians(self):
        mj.mj_jacSite(self.model, self.data, self.lfoot_pjac_full, None, self.BodyIndex.LEFT_FOOT_SITE)
        mj.mj_jacSite(self.model, self.data, self.rfoot_pjac_full, None, self.BodyIndex.RIGHT_FOOT_SITE)
        mj.mj_jacBody(self.model, self.data,None, self.torso_com_rjac, self.BodyIndex.TORSO)
        
        J = np.empty((0,self.model.nv))
        J_body = np.zeros((3, self.model.nv))
        for i in range(1,self.model.nbody):
            mj.mj_jacBody(self.model, self.data,J_body, None, i)
            J = np.concatenate((J,J_body),axis=0)
        self.com_stack_pjac = J
        
        if self.jac_init_flag:
            self.lfoot_pjac_prev = self.lfoot_pjac_full
            self.rfoot_pjac_prev = self.rfoot_pjac_full
            self.com_stack_pjac_prev = self.com_stack_pjac
            self.torso_com_rjac_prev   = self.torso_com_rjac
            self.jac_init_flag = False

        self.lfoot_pjacdot = (self.lfoot_pjac_full - self.lfoot_pjac_prev)/self.model.opt.timestep
        self.rfoot_pjacdot = (self.rfoot_pjac_full - self.rfoot_pjac_prev)/self.model.opt.timestep
        self.com_stack_pjacdot = (self.com_stack_pjac - self.com_stack_pjac_prev)/self.model.opt.timestep
        self.torso_com_rjacdot = (self.torso_com_rjac - self.torso_com_rjac_prev)/self.model.opt.timestep

        self.lfoot_pjac_prev = self.lfoot_pjac_full
        self.rfoot_pjac_prev = self.rfoot_pjac_full
        self.com_stack_pjac_prev   = self.com_stack_pjac
        self.torso_com_rjac_prev   = self.torso_com_rjac

    
    def update_foot_states(self):
        self.lfoot_pjac[:,0] = self.lfoot_pjac_full[:,self.JointDOF_ADR.LHIP]
        self.lfoot_pjac[:,1] = self.lfoot_pjac_full[:,self.JointDOF_ADR.LTHIGH]
        self.lfoot_pjac[:,2] = self.lfoot_pjac_full[:,self.JointDOF_ADR.LSHANK]
        self.rfoot_pjac[:,0] = self.rfoot_pjac_full[:,self.JointDOF_ADR.RHIP]
        self.rfoot_pjac[:,1] = self.rfoot_pjac_full[:,self.JointDOF_ADR.RTHIGH]
        self.rfoot_pjac[:,2] = self.rfoot_pjac_full[:,self.JointDOF_ADR.RSHANK]
        lqdot = self.data.qvel[self.JointDOF_ADR.LHIP : self.JointDOF_ADR.LSHANK+1]
        rqdot = self.data.qvel[self.JointDOF_ADR.RHIP : self.JointDOF_ADR.RSHANK+1]
        self.lfoot_pos = self.data.site_xpos[self.BodyIndex.LEFT_FOOT_SITE]
        self.rfoot_pos = self.data.site_xpos[self.BodyIndex.RIGHT_FOOT_SITE]
        self.lfoot_vel = self.lfoot_pjac_full @ self.data.qvel #self.lfoot_pjac@lqdot
        self.rfoot_vel = self.rfoot_pjac_full @ self.data.qvel#self.rfoot_pjac@rqdot
        # print(self.rfoot_pos[2] )

    def get_foot_pjac(self,foot):
        if foot == 'left':
            J = self.lfoot_pjac_full
            Jdotqdot = self.lfoot_pjacdot@self.data.qvel
        if foot == 'right':
            J = self.rfoot_pjac_full
            Jdotqdot = self.rfoot_pjacdot@self.data.qvel 
        return J,Jdotqdot
    
    def get_com_gen_pjac(self): #for linear momentum task
        A = self.centroidal_mass_matrix
        J = self.com_stack_pjac
        Jdot = self.com_stack_pjacdot
        gen_com_pjac = A@J
        gen_com_pjacdotqdot = A@ Jdot @ self.data.qvel
        return gen_com_pjac,gen_com_pjacdotqdot
    
    def get_torso_com_jacobian(self): #for torso orientation task
        J = self.torso_com_rjac
        Jdotqdot = self.torso_com_rjacdot @ self.data.qvel
        return J,Jdotqdot
    
    def get_foot_pos_vel(self,foot):
        if foot == 'left':
            pos = self.lfoot_pos
            vel = self.lfoot_vel
        if foot == 'right':
            pos = self.rfoot_pos
            vel = self.rfoot_vel
        return pos,vel 
    
    def get_com_pos_vel(self):
        return self.com_pos,self.com_vel

    def update_contact_flag(self):
        self.lfoot_contact_flag = self.lfoot_pos[2]<0.02
        self.rfoot_contact_flag = self.rfoot_pos[2]<0.02
        #print(self.lfoot_contact_flag)

    def update_eom_parameters(self):
        mj.mj_fullM(self.model, self.H, self.data.qM)
        self.C = self.data.qfrc_bias
        # print(self.C)
        self.ltree_H[0,0] = self.H[self.JointDOF_ADR.LHIP,self.JointDOF_ADR.LHIP]
        self.ltree_H[0,1] = self.H[self.JointDOF_ADR.LHIP,self.JointDOF_ADR.LTHIGH]
        self.ltree_H[0,2] = self.H[self.JointDOF_ADR.LHIP,self.JointDOF_ADR.LSHANK]
        self.ltree_H[1,0] = self.H[self.JointDOF_ADR.LTHIGH,self.JointDOF_ADR.LHIP]
        self.ltree_H[1,1] = self.H[self.JointDOF_ADR.LTHIGH,self.JointDOF_ADR.LTHIGH]
        self.ltree_H[1,2] = self.H[self.JointDOF_ADR.LTHIGH,self.JointDOF_ADR.LSHANK]
        self.ltree_H[2,0] = self.H[self.JointDOF_ADR.LSHANK,self.JointDOF_ADR.LHIP]
        self.ltree_H[2,1] = self.H[self.JointDOF_ADR.LSHANK,self.JointDOF_ADR.LTHIGH]
        self.ltree_H[2,2] = self.H[self.JointDOF_ADR.LSHANK,self.JointDOF_ADR.LSHANK]
     
        self.rtree_H[0,0] = self.H[self.JointDOF_ADR.RHIP,self.JointDOF_ADR.RHIP]
        self.rtree_H[0,1] = self.H[self.JointDOF_ADR.RHIP,self.JointDOF_ADR.RTHIGH]
        self.rtree_H[0,2] = self.H[self.JointDOF_ADR.RHIP,self.JointDOF_ADR.RSHANK]
        self.rtree_H[1,0] = self.H[self.JointDOF_ADR.RTHIGH,self.JointDOF_ADR.RHIP]
        self.rtree_H[1,1] = self.H[self.JointDOF_ADR.RTHIGH,self.JointDOF_ADR.RTHIGH]
        self.rtree_H[1,2] = self.H[self.JointDOF_ADR.RTHIGH,self.JointDOF_ADR.RSHANK]
        self.rtree_H[2,0] = self.H[self.JointDOF_ADR.RSHANK,self.JointDOF_ADR.RHIP]
        self.rtree_H[2,1] = self.H[self.JointDOF_ADR.RSHANK,self.JointDOF_ADR.RTHIGH]
        self.rtree_H[2,2] = self.H[self.JointDOF_ADR.RSHANK,self.JointDOF_ADR.RSHANK]
        
        self.ltree_C[0] = self.C[self.JointDOF_ADR.LHIP]
        self.ltree_C[1] = self.C[self.JointDOF_ADR.LTHIGH]
        self.ltree_C[2] = self.C[self.JointDOF_ADR.LSHANK]
        
        self.rtree_C[0] = self.C[self.JointDOF_ADR.RHIP]
        self.rtree_C[1] = self.C[self.JointDOF_ADR.RTHIGH]
        self.rtree_C[2] = self.C[self.JointDOF_ADR.RSHANK]

    def calculate_inertia(self):

        inertia_tensor = np.array([[ 1.50462643e-02, -3.41743410e-06,  6.74817017e-04],
                    [-3.41743410e-06,  2.33169545e-02,  1.24575202e-06],
                    [ 6.74817017e-04,  1.24575202e-06,  1.26692838e-02]])

        return inertia_tensor

    def _mj_init(self):
        self.model = mj.MjModel.from_xml_path(self.xml_path)    
        self.data = mj.MjData(self.model) 
        self.viewer = mujoco_viewer.MujocoViewer(self.model, self.data,hide_menus=True)
        self.viewer.cam.azimuth = self.cam_azi
        self.viewer.cam.elevation = self.cam_ele
        self.viewer.cam.distance =  self.cam_dist

    def render(self):
        self.viewer.render()

    def stop(self):
        if self.viewer.is_alive:
            self.viewer.close()

import numpy as np
from scipy.spatial.transform import Rotation as R

def quat2euler(quat):
    _quat = np.concatenate([quat[1:], quat[:1]])
    r = R.from_quat(_quat)
    euler = r.as_euler('xyz', degrees=False)
    return euler
