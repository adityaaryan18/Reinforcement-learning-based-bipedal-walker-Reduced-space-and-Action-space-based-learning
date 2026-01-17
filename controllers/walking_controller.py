import numpy as np
from controllers.task_space_objective import *
from controllers.joint_level_controller import WholeBodyController
from utils.trajectory_generator import FootTrajectoryGenerator, ALIPMBasedComTrajectoryGenerator
from utils.utils import RobotFixedPointState
from DataLogger import Logger

      
class WalkingController():
    def __init__(self,env,args):
        self.env                            = env
        self.args                           = args
        self.joint_cntrl_timestep           = args['joint_cntrl_timestep']
        self.high_cntrl_timestep            = args['high_cntrl_timestep'] 
        self.walk_mode                      = args['walk_mode']
        self.once_per_step_high_ctrl_flag   = args['once_per_step_high_ctrl_flag']
        self.step_height                    = args['step_height']
        self.des_com_height                 = args['des_com_height']
        self.log_enable                     = args['log_enable']
        self.joint_control_counter=0

        self.foot_traj_handle = FootTrajectoryGenerator(dt=self.joint_cntrl_timestep)
        self.com_traj_handle  = ALIPMBasedComTrajectoryGenerator(env, dt=self.joint_cntrl_timestep)
        
        self.lfoot_pos_task      = FootPositionTask(env=env,
                                                    w  = args['foot_position_task_weight'],
                                                    Kp = args['Kp_foot_pos_track'],
                                                    Kd = args['Kd_foot_pos_track'],
                                                    Kd_contact=args['Kd_foot_vel_damp'],
                                                    foot='left')
        
        self.rfoot_pos_task      = FootPositionTask(env=env,
                                                    w  = args['foot_position_task_weight'],
                                                    Kp = args['Kp_foot_pos_track'],
                                                    Kd = args['Kd_foot_pos_track'],
                                                    Kd_contact=args['Kd_foot_vel_damp'],
                                                    foot='right')
        
        self.lin_mom_task        = LinearMomentumTask(env=env,
                                                      w=args['lin_mom_task_weight'],
                                                      Kp = args['Kp_com'],
                                                      Kd = args['Kd_com']
                                                      )
        
        self.torso_task         = TorsoOrientationTask(env=env,
                                                         w=args['torso_ori_task_weight'],
                                                         Kp = args['Kp_torso'],
                                                         Kd = args['Kd_torso']
                                                         )
        
        self.joint_task          = JointTrackingTask(env=env,
                                                     w = args['joint_tracking_weight'],
                                                     Kp = args['Kp_q'],
                                                     Kd = args['Kd_q']
                                                     )
        
        self.des_joint_q, self.des_joint_qdot = RobotFixedPointState()
        
        self.low_control         = WholeBodyController(env,args)
        self.logger              = Logger()
        
        self.dt                             = env.model.opt.timestep
        self.fsm_state                      = 'DS'
        self.swing_leg                      = 'left'
        self.support_leg                    = 'right'
        self.stance_leg                     = 'right'
        self.ss_time                        = 0
        self.ss_init                        = False
        self.min_ss_time_dur                = 0.05
        self.time                           = 0
        self.num_steps                      = 0 
        self.ds_timeout                     = True
        self.ds_init                        = False
        self.ds_time                        = 0.0
        self.high_con_comp_flag             = False
        self.max_ds_time_dur                = 0.01

        # log and transaction variables
        self.rtree_torq = np.zeros((3,))
        self.ltree_torq = np.zeros((3,))
        self.fp_x       = 0
        self.fp_y       = 0
        self.fp_t       = 0
        self.sw_foot_ref_pos = np.zeros((3,))
        self.sw_foot_ref_vel = np.zeros((3,))
        self.sw_foot_ref_acc = np.zeros((3,))
        self.com_pos_ref = np.zeros((3,))
        self.com_vel_ref = np.zeros((3,)) 
        self.com_acc_ref = np.zeros((3,))
        self.sw_foot_pos = np.zeros((3,))
        self.sw_foot_vel = np.zeros((3,))
        self.st_foot_pos = np.zeros((3,))
        self.st_foot_vel = np.zeros((3,))
    
    def get_action(self):
        #self.run_fsm()
        #if self.fsm_state =='SS':
            #self.get_high_control_action(action)
        self.get_low_control_action()
        self._log_data()
        self.time += self.dt
        return self.rtree_torq,self.ltree_torq 

    def run_fsm(self):    
        #checking for transitions
        if (self.fsm_state == 'DS' and self.ds_timeout): # switch to SS phase
            self.fsm_state = 'SS'
            self.ss_init = True
            self.ds_init = False
            self.ss_time = 0
            self.ds_time = 0
            self.ds_timeout = False

        if (self.fsm_state == 'SS' and self._is_both_leg_in_contact() and self.ss_time > self.min_ss_time_dur):  # switch to DS phase
            self.fsm_state = 'DS'
            self.ss_init = False
            self.ds_init = True
            self.ss_time = 0    
            self.ds_timeout = False
            self.num_steps += 1
         

        if (self.fsm_state == 'SS'):
            if self.ss_init:
                self.ss_init = False
                self.high_con_comp_flag = True
                self.joint_control_counter = self.joint_cntrl_timestep/self.dt
                self.high_control_counter    = self.high_cntrl_timestep/self.dt
                if self.swing_leg =='right':
                    self.swing_leg = 'left'
                elif self.swing_leg == 'left':
                    self.swing_leg = 'right'
                self.support_leg = 'right' if self.swing_leg == 'left' else 'left'
                self.stance_leg  = self.support_leg
                self.swing_trajectory_init = True
            self.ss_time += self.dt

        if self.fsm_state == 'DS':
            if self.ds_init: 
                self.ds_time = 0
                self.support_leg = self.swing_leg                
                self.ds_init = False
                
            if self.ds_time >= self.max_ds_time_dur: 
                self.ds_timeout = True  

            self.ds_time += self.dt

    def _is_both_leg_in_contact(self):
        return self.env.lfoot_contact_flag and self.env.rfoot_contact_flag
    
    def get_high_control_action(self, action):
        #execute_high_control = (self.high_control_counter == (self.high_cntrl_timestep / self.dt))
        #if self.high_con_comp_flag and execute_high_control:
            #self.high_control_counter = 0
            #if self.once_per_step_high_ctrl_flag:
                #self.high_con_comp_flag = False 

            com_pos, com_vel = self.env.com_pos, self.env.com_vel

            if self.stance_leg == 'left':
                st_foot_pos = self.env.lfoot_pos
                print('stance leg left', self.env.lfoot_pos)
                leg = 0
            else: 
              st_foot_pos = self.env.rfoot_pos
              print('stance leg right', self.env.rfoot_pos)
              leg = 1

            step_length_forward = action[0]
            step_length_lateral = action[1]
            step_time = 0.2 

            self.fp_x = step_length_forward
            self.fp_y = step_length_lateral
            self.fp_t = step_time
            print('step length forward', step_length_forward, 'step length lateral', step_length_lateral, 'step time', step_time)


            if self.swing_leg == 'left':
              sw_foot_pos = self.env.lfoot_pos
              sw_foot_vel = self.env.lfoot_vel
              print('swing leg',self.swing_leg, 'foot pos', sw_foot_pos, 'foot vel', sw_foot_vel)
            else:
              sw_foot_pos = self.env.rfoot_pos
              sw_foot_vel = self.env.rfoot_vel
              print('swing leg',self.swing_leg, 'foot pos', sw_foot_pos, 'foot vel', sw_foot_vel)

            print(self.swing_leg, 'foot pos', sw_foot_pos, 'foot vel', sw_foot_vel)
            start_pos = sw_foot_pos
            start_vel = sw_foot_vel
            end_pos = np.array([st_foot_pos[0] + step_length_forward,
                               st_foot_pos[1] + step_length_lateral,
                                0]) 
            end_vel = np.array([0.0, 0.0, -0.0])
            foot_clearance = self.step_height
            start_acc = np.array([0.0, 0.0, 0.0])
            end_acc = np.array([0.0, 0.0, -0.0])

            self.foot_traj_handle.reset_trajectory(start_pos,
                                                        end_pos,
                                                        start_vel,
                                                        end_vel,
                                                        step_time-self.ss_time,
                                                        foot_clearance)
            # reset com trajectory
            com_pos, com_vel = self.env.com_pos, self.env.com_vel
            if self.stance_leg == 'left':
                support_foot_pos = self.env.lfoot_pos
            if self.stance_leg == 'right':
                support_foot_pos = self.env.rfoot_pos
            self.com_traj_handle.init_trajectory(init_com_pos=com_pos,
                                                init_com_vel=com_vel,
                                                support_foot_pos=support_foot_pos)

        #self.high_control_counter += 1


    def get_low_control_action(self):
        #execute_joint_control = (self.joint_control_counter == (self.joint_cntrl_timestep/self.dt))
        #if execute_joint_control:
            contact_flag = {}
            if self.swing_leg == 'left':
                contact_flag['left'] = False
                contact_flag['right'] = True
            else:
                contact_flag['left'] = True
                contact_flag['right'] = False

            # get des com trajectory
            if self.walk_mode == 'alipm':
                com_pos_ref, com_vel_ref, com_acc_ref = self.com_traj_handle.get_trajectory()
                com_pos_ref[2] = self.des_com_height

            #get des foot trajectory
            rfoot_pos, lfoot_pos = self.env.rfoot_pos, self.env.lfoot_pos
            sw_foot_ref_pos,sw_foot_ref_vel,sw_foot_ref_acc = self.foot_traj_handle.get_trajectory()
            rfoot_mode = 'track'
            lfoot_mode = 'track'
            if self.swing_leg == 'left':
                rfoot_mode = 'damp'
                lfoot_mode = 'track'
                lfoot_pos_ref, lfoot_vel_ref, lfoot_acc_ref = sw_foot_ref_pos,sw_foot_ref_vel,sw_foot_ref_acc
                rfoot_pos_ref, rfoot_vel_ref, rfoot_acc_ref = np.array([0,rfoot_pos[1],0]), np.zeros(3,), np.zeros(3,)
            else:
                rfoot_mode = 'track'
                lfoot_mode = 'damp'
                rfoot_pos_ref, rfoot_vel_ref, rfoot_acc_ref = sw_foot_ref_pos,sw_foot_ref_vel,sw_foot_ref_acc
                lfoot_pos_ref, lfoot_vel_ref, lfoot_acc_ref = np.array([0,lfoot_pos[1],0]), np.zeros(3,), np.zeros(3,)

            # torso des trajectory
            torso_eulerref, torso_wref, torso_wdot_ref = np.zeros(3,), np.zeros(3,), np.zeros(3,) #try pitch = 0.3 if 0 is not good

            self.sw_foot_ref_pos = sw_foot_ref_pos
            self.sw_foot_ref_vel = sw_foot_ref_vel
            self.sw_foot_ref_acc = sw_foot_ref_acc
            
            self.com_pos_ref     = com_pos_ref
            self.com_vel_ref     = com_vel_ref
            self.com_acc_ref     = com_acc_ref

            H_rfoot_pos_task,g_rfoot_pos_task = self.rfoot_pos_task.get_cost(foot_pos_ref=rfoot_pos_ref,
                                                                             foot_vel_ref=rfoot_vel_ref,
                                                                             foot_acc_ref=0*rfoot_acc_ref,
                                                                             mode=rfoot_mode)
            
            H_lfoot_pos_task,g_lfoot_pos_task = self.lfoot_pos_task.get_cost(foot_pos_ref=lfoot_pos_ref,
                                                                             foot_vel_ref=lfoot_vel_ref,
                                                                             foot_acc_ref=0*lfoot_acc_ref,
                                                                             mode=lfoot_mode)
            
            H_lin_mom, g_lin_mom = self.lin_mom_task.get_cost(com_pos_ref=com_pos_ref,
                                                              com_vel_ref=com_vel_ref,
                                                              com_acc_ref=com_acc_ref)  

            H_torso, g_torso = self.torso_task.get_cost(torso_euler_ori_ref=torso_eulerref,
                                                           torso_w_ref=torso_wref,
                                                           torso_wdot_ref=torso_wdot_ref)
            
            H_joint,g_joint    = self.joint_task.get_cost(qpos_des=self.des_joint_q,
                                                          qvel_des = self.des_joint_qdot)
            
            H_qddot = H_rfoot_pos_task \
                        + H_lfoot_pos_task \
                        + H_lin_mom \
                        + H_torso \
                        + H_joint
        
            g_qddot = g_rfoot_pos_task \
                        + g_lfoot_pos_task \
                        + g_lin_mom \
                        + g_torso \
                        + g_joint
            
            self.qddot_des,self.tau_des,self.f_des = self.low_control.get_action(H_qddot=H_qddot,
                                                                                g_qddot=g_qddot,
                                                                                contact_flag=contact_flag)
            
            # compute joint commands for each leg
        
            J_l = self.env.lfoot_pjac #(3x3), this is not pjac_full (3xnv)
            J_r = self.env.lfoot_pjac #(3x3)

            
            self.ltree_torq = J_l.T @ (-self.f_des[:3]) + self.tau_des[:3]
            self.rtree_torq = J_r.T @ (-self.f_des[3:]) + self.tau_des[3:]
            
            self.joint_control_counter += 1 


    def _log_data(self):
        fsm_state = 1 if self.fsm_state == 'DS' else 0
        if self.swing_leg == 'left':
            self.sw_foot_pos = self.env.lfoot_pos 
            self.st_foot_pos = self.env.rfoot_pos
            self.sw_foot_vel = self.env.lfoot_vel
            self.sw_tor = self.ltree_torq
            self.st_tor = self.rtree_torq
            
        if self.swing_leg == 'right':
            self.sw_foot_pos = self.env.rfoot_pos 
            self.st_foot_pos = self.env.lfoot_pos
            self.sw_foot_vel = self.env.rfoot_vel
            self.sw_tor = self.rtree_torq
            self.st_tor = self.ltree_torq
                  
        if self.log_enable:
            data = {
                'Swing_leg': self.swing_leg,
                'time'      : self.time,
                'fsm_state' : fsm_state,
                
                'sw_foot_ref_pos_x' : self.sw_foot_ref_pos[0],
                'sw_foot_ref_pos_y' : self.sw_foot_ref_pos[1],
                'sw_foot_ref_pos_z' : self.sw_foot_ref_pos[2],
                
                'swfoot_x' : self.sw_foot_pos[0],
                'swfoot_y' : self.sw_foot_pos[1],
                'swfoot_z' : self.sw_foot_pos[2],

                'stfoot_x' : self.st_foot_pos[0],
                'stfoot_y' : self.st_foot_pos[1],
                'stfoot_z' : self.st_foot_pos[2],

                'com_ref_x'   : self.com_pos_ref[0],
                'com_ref_y'   : self.com_pos_ref[1],
                'com_ref_z'   : self.com_pos_ref[2],
                'com_ref_vx'  : self.com_vel_ref[0],
                'com_ref_vy'  : self.com_vel_ref[1],
                'com_ref_vz'  : self.com_vel_ref[2],
                
                'com_pos_x'          : self.env.com_pos[0],
                'com_pos_y'          : self.env.com_pos[1],
                'com_pos_z'          : self.env.com_pos[2],
                'com_vel_x'          : self.env.com_vel[0],
                'com_vel_y'          : self.env.com_vel[1],
                'com_vel_z'          : self.env.com_vel[2],

                'sw_tor_hip'        : self.sw_tor[0],
                'sw_tor_thigh'      : self.sw_tor[1],
                'sw_tor_shank'      : self.sw_tor[2],

                'st_tor_hip'        : self.st_tor[0],
                'st_tor_thigh'      : self.st_tor[1],
                'st_tor_shank'      : self.st_tor[2],

                'torso_roll'            : self.env.torso_roll,
                'torso_pitch'           : self.env.torso_pitch,
                'torso_yaw'             : self.env.torso_yaw,

                'fp_x'              : self.fp_x,
                'fp_y'              : self.fp_y,
                'fp_t'              : self.fp_t,

                'lfoot_pos_x' : self.env.lfoot_pos[0],
                'lfoot_pos_y' : self.env.lfoot_pos[1],
                'lfoot_pos_z' : self.env.lfoot_pos[2],
                'rfoot_pos_x' : self.env.rfoot_pos[0],
                'rfoot_pos_y' : self.env.rfoot_pos[1],
                'rfoot_pos_z' : self.env.rfoot_pos[2],
                
                }
            self.logger.log_data(**data)