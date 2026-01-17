from typing import Any, SupportsFloat
import numpy as np #type: ignore
import math
import gymnasium as gym # type: ignore
from gymnasium import spaces # type: ignore
from env.biped_env import BipedEnv
from controllers.task_space_objective import *
from utils.utils import RobotFixedPointState
from controllers.walking_controller import *
from utils.trajectory_generator import *
from controllers.walking_controller import *

class BipedRLEnv(gym.Env):
    def __init__(self, args):
        self.args = args
        self.env = BipedEnv(args)
        self.dt =  args['joint_cntrl_timestep'] 
        self.stance_leg = 'left'
        self.swing_leg = 'right'

        self.time = 0

        self.logger              = Logger()

        q, qdot = RobotFixedPointState()
        self.env.set_state((q, qdot))

        self.des_joint_q = q
        self.des_joint_qdot = qdot

        self.step_time                  = args['step_time']
        self.desired_forward_velocity   = args['desired_forward_velocity']
        self.desired_lateral_velocity   = args['desired_lateral_velocity']
        self.terrain_slope              = args['terrain_slope']
        self.step_height                = args['step_height']
        self.com_height                 = args['des_com_height']

        if self.stance_leg == 'left':
            self.action_space = spaces.Box(
                low=np.array([-0.3, 0, -0.5, -0.1], dtype=np.float32),
                high=np.array([0.3, args['hip_width']/2 + 0.2, 0.5, 0.2], dtype=np.float32)
            )
        if self.stance_leg == 'right':
            self.action_space = spaces.Box(
                low=np.array([-0.3, -(args['hip_width']/2 + 0.2), -0.5, -0.1], dtype=np.float32),
                high=np.array([0.3, 0, 0.5, 0.2], dtype=np.float32)
            )
        self.observation_space = spaces.Box(
            low=np.array([-np.inf]*9, dtype=np.float32),
            high=np.array([np.inf]*9, dtype=np.float32)
        )

        self.lfoot_pos_task      = FootPositionTask(env=self.env,
                                                    w  = args['foot_position_task_weight'],
                                                    Kp = args['Kp_foot_pos_track'],
                                                    Kd = args['Kd_foot_pos_track'],
                                                    Kd_contact=args['Kd_foot_vel_damp'],
                                                    foot='left')
        
        self.rfoot_pos_task      = FootPositionTask(env=self.env,
                                                    w  = args['foot_position_task_weight'],
                                                    Kp = args['Kp_foot_pos_track'],
                                                    Kd = args['Kd_foot_pos_track'],
                                                    Kd_contact=args['Kd_foot_vel_damp'],
                                                    foot='right')
        
        self.lin_mom_task        = LinearMomentumTask(env=self.env,
                                                      w=args['lin_mom_task_weight'],
                                                      Kp = args['Kp_com'],
                                                      Kd = args['Kd_com']
                                                      )
        
        self.torso_task         = TorsoOrientationTask(env=self.env,
                                                         w=args['torso_ori_task_weight'],
                                                         Kp = args['Kp_torso'],
                                                         Kd = args['Kd_torso']
                                                         )
        
        self.joint_task          = JointTrackingTask(env=self.env,
                                                     w = args['joint_tracking_weight'],
                                                     Kp = args['Kp_q'],
                                                     Kd = args['Kd_q']
                                                     )
        
        self.traj_handle         = FootTrajectoryGenerator(dt = self.dt)
        
        self.rtree_torq = np.zeros((3,))
        self.ltree_torq = np.zeros((3,))

        self.low_control         = WholeBodyController(self.env,args)
    
    def step(self, action):
        t = 0
        p_sw_x, p_sw_y, q_phi, hd = action

        rfoot_pos_ref, rfoot_vel_ref, rfoot_acc_ref = np.zeros((3,)), np.zeros((3,)), np.zeros((3,))
        lfoot_pos_ref, lfoot_vel_ref, lfoot_acc_ref = np.zeros((3,)), np.zeros((3,)), np.zeros((3,))
        com_pos_ref, com_vel_ref, com_acc_ref = np.zeros((3,)), np.zeros((3,)), np.zeros((3,))
        torso_euler_ref, torso_rate_ref, torso_angacc_ref = np.zeros((3,)), np.zeros((3,)), np.zeros((3,))
        sw_foot_pos_inr, sw_foot_vel_inr = np.zeros((3,)), np.zeros((3,))
        st_foot_pos_inr, st_foot_vel_inr = np.zeros((3,)), np.zeros((3,))

        if self.swing_leg == 'left':
            sw_foot_pos_inr = self.env.lfoot_pos
            sw_foot_vel_inr = self.env.lfoot_vel
            st_foot_pos_inr = self.env.rfoot_pos
            st_foot_vel_inr = self.env.rfoot_vel
        else:
            sw_foot_pos_inr = self.env.rfoot_pos
            sw_foot_vel_inr = self.env.rfoot_vel
            st_foot_pos_inr = self.env.lfoot_pos
            st_foot_vel_inr = self.env.lfoot_vel
        

        print("Swing foot position in inertial frame:", sw_foot_pos_inr)
        print("Swing foot velocity in inertial frame:", sw_foot_vel_inr)

        self.traj_handle.reset_trajectory(
            start_pos=sw_foot_pos_inr,
            end_pos=np.array([p_sw_x, p_sw_y, 0]),
            start_vel=sw_foot_vel_inr,
            end_vel=np.zeros((3,)),
            step_time=self.step_time,
            foot_clearance=self.step_height
        )

        print("Starting control loop...")

        # at least once
        while self.env.is_alive:
            #sw_foot_pos_inr, sw_foot_vel_inr, sw_foot_acc_inr = self.traj_handle.get_trajectory()

            contact_flag = {}
            if self.swing_leg == 'left':
                contact_flag['left'] = False
                contact_flag['right'] = True
                print("Swing foot position in inertial frame:", self.env.lfoot_pos)
                print('------------')
                print("Stance foot position in inertial frame:", self.env.rfoot_pos)
                print("-----------")
            else:
                contact_flag['left'] = True
                contact_flag['right'] = False
                print("Swing foot position in inertial frame:", self.env.rfoot_pos)
                print('------------')
                print("Stance foot position in inertial frame:", self.env.lfoot_pos)
                print("----------")

            #get desired foot trajectory
            rfoot_pos, lfoot_pos = self.env.rfoot_pos, self.env.lfoot_pos
            sw_foot_ref_pos,sw_foot_ref_vel,sw_foot_ref_acc = self.traj_handle.get_trajectory()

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

         
            self.r_foot_pos_ref=rfoot_pos_ref
            self.l_foot_pos_ref=lfoot_pos_ref

            #COM
            com_pos_ref[2] = self.com_height

            # torso des trajectory
            #torso_eulerref, torso_wref, torso_wdot_ref = np.zeros(3,), np.zeros(3,), np.zeros(3,) #try pitch = 0.3 if 0 is not good

            self.sw_foot_ref_pos = sw_foot_ref_pos
            self.sw_foot_ref_vel = sw_foot_ref_vel
            self.sw_foot_ref_acc = sw_foot_ref_acc
            
            self.com_pos_ref     = com_pos_ref
            self.com_vel_ref     = com_vel_ref
            self.com_acc_ref     = com_acc_ref

            # Compute task costs
            H_rfoot_pos_task, g_rfoot_pos_task = self.rfoot_pos_task.get_cost(
                foot_pos_ref=rfoot_pos_ref,
                foot_vel_ref=rfoot_vel_ref,
                foot_acc_ref=0 * rfoot_acc_ref,
                mode=rfoot_mode)

            H_lfoot_pos_task, g_lfoot_pos_task = self.lfoot_pos_task.get_cost(
                foot_pos_ref=lfoot_pos_ref,
                foot_vel_ref=lfoot_vel_ref,
                foot_acc_ref=0 * lfoot_acc_ref,
                mode=lfoot_mode)

            H_lin_mom, g_lin_mom = self.lin_mom_task.get_cost(
                com_pos_ref=com_pos_ref,
                com_vel_ref=com_vel_ref,
                com_acc_ref=com_acc_ref)

            H_torso, g_torso = self.torso_task.get_cost(
                torso_euler_ori_ref=torso_euler_ref,
                torso_w_ref=torso_rate_ref,
                torso_wdot_ref=torso_angacc_ref)

            H_joint, g_joint = self.joint_task.get_cost(
                qpos_des=self.des_joint_q,
                qvel_des=self.des_joint_qdot)

            H_qddot = H_rfoot_pos_task + H_lfoot_pos_task + H_lin_mom + H_torso + H_joint
            g_qddot = g_rfoot_pos_task + g_lfoot_pos_task + g_lin_mom + g_torso + g_joint

            self.qddot_des, self.tau_des, self.f_des = self.low_control.get_action(
                H_qddot=H_qddot,
                g_qddot=g_qddot,
                contact_flag=contact_flag)

            J_l = self.env.lfoot_pjac
            J_r = self.env.rfoot_pjac

            self.ltree_torq = J_l.T @ (-self.f_des[:3]) + self.tau_des[:3]
            self.rtree_torq = J_r.T @ (-self.f_des[3:]) + self.tau_des[3:]

            self.env.step(self.rtree_torq, self.ltree_torq)
            self._log_data()
            t += self.dt
            self.time += self.dt

            # Re-check contact state inside the loop
            is_both_leg_in_contact = self.env.lfoot_contact_flag and self.env.rfoot_contact_flag
            print("Are both legs in contact?", is_both_leg_in_contact)
            if is_both_leg_in_contact and t > 0.05:
                break

        # Leg switching
        self.stance_leg = 'right' if self.stance_leg == 'left' else 'left'
        self.swing_leg = 'right' if self.stance_leg == 'left' else 'left'

        # Reward and observation
        obs = self._get_observation()
        print("Observation after step:", obs)

        reward = self._calculate_reward(obs, action)
        print("Reward after step:", reward)

        done = not self.env.is_alive
        info = {
            'reward': reward,
            'foot_pos_ref': action,
            'controller_log_data': "Controller log data here",
        }

        return obs, reward, done, False, info


    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        q, qdot = RobotFixedPointState()
        self.env.set_state((q, qdot))
        self.env.is_alive = True

        self.rtree_torq = np.zeros((3,))
        self.ltree_torq = np.zeros((3,))
        siminit = True
        while self.env.is_alive and not siminit:
            self.env.step()
            if self.env.lfoot_contact_flag and self.env.rfoot_contact_flag:
                siminit = False                

        return self._get_observation(), {}
    
    def render(self):
        pass # Rendering is handled by the BipedEnv class

    def close(self):
        if hasattr(self.env, 'viewer') and self.env.viewer is not None:
            try:
                self.env.viewer = None
            except:
                pass

    def _get_observation(self) -> np.ndarray:
        """
        Computes the 9D reduced-order observation:
        (x, y, Lx, Ly, ev_x, ev_y, vd_x, vd_y, alpha)
        """
        com_pos, com_vel = self.env.get_com_pos_vel()
        x = com_pos[0]
        y = com_pos[1]
        print('com positions')
        print(x,y)


        mass = self.env.mass  # assume defined in env
        h = 0.39  # desired CoM height
        Lx = -mass * h * com_vel[1]
        Ly =  mass * h * com_vel[0]
        ev_x = com_vel[0] - self.desired_forward_velocity
        ev_y = com_vel[1] - self.desired_lateral_velocity
        self.ev_x = ev_x
        self.ev_y = ev_y

        #desired target velocity and terrain slope
        vd_x = self.desired_forward_velocity
        vd_y = self.desired_lateral_velocity
        alpha = self.terrain_slope
        # Return 9D observation
        return np.array([x, y, Lx, Ly, ev_x, ev_y, vd_x, vd_y, alpha], dtype=np.float32)

    def _calculate_reward(self, obs, action):
         """
         obs: 9D observation (x, y, Lx, Ly, ev_x, ev_y, vd_x, vd_y, alpha)
         action: current high-level action a_k = [p_sw_x, p_sw_y, q_phi, h_d]
         """

         ev_x, ev_y = obs[4], obs[5]
         r_vx = np.exp(-ev_x**2)
         r_vy = np.exp(-ev_y**2)


         Lx, Ly = obs[2], obs[3]
         LCoM_norm = np.sqrt(Lx**2 + Ly**2)
         r_LCoM = np.exp(-LCoM_norm**2)


         if hasattr(self, 'prev_action') and self.prev_action is not None:
             delta_a = action - self.prev_action
             r_a = np.exp(-np.sum(delta_a**2))
         else:
             r_a = 1.0  

         self.prev_action = action.copy()

         reward = (
             0.3 * r_vx +
             0.3 * r_vy +
             0.2 * r_LCoM +
             0.2 * r_a
         )

         return reward

    def _log_data(self):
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
                    
        if True:
            data = {
                # time
                'time'      : self.time,
                
                # reward terms
                'reward_total'          : self.reward,
                'reward_foot'           : self.reward_foot,
                'reward_lin_mom'        : self.reward_lin_mom,
                'reward_torso_ori'      : self.reward_torso_ori,
                'reward_joint_track'    : self.reward_joint_track,
                
                # COM state
                'com_pos_x' : self.env.com_pos[0],
                'com_pos_y' : self.env.com_pos[1],
                'com_pos_z' : self.env.com_pos[2],
                'com_vel_x' : self.env.com_vel[0],
                'com_vel_y' : self.env.com_vel[1],
                'com_vel_z' : self.env.com_vel[2],
                
                # torso orientation error
                'torso_ori_err' : self.env.torso_ori_err,
                
                # foot reference positions
                'lfoot_ref_pos_x' : self.l_foot_pos_ref[0],
                'lfoot_ref_pos_y' : self.l_foot_pos_ref[1],
                'lfoot_ref_pos_z' : self.l_foot_pos_ref[2],
                'rfoot_ref_pos_x' : self.r_foot_pos_ref[0],
                'rfoot_ref_pos_y' : self.r_foot_pos_ref[1],
                'rfoot_ref_pos_z' : self.r_foot_pos_ref[2],
                
                # foot actual positions
                'lfoot_pos_x' : self.env.lfoot_pos[0],
                'lfoot_pos_y' : self.env.lfoot_pos[1],
                'lfoot_pos_z' : self.env.lfoot_pos[2],
                'rfoot_pos_x' : self.env.rfoot_pos[0],
                'rfoot_pos_y' : self.env.rfoot_pos[1],
                'rfoot_pos_z' : self.env.rfoot_pos[2],
                
                # torques
                'l_torques' : self.ltree_torq,
                'r_torques' : self.rtree_torq,
                
                # gait phase
                'swing_leg' : self.swing_leg,
                
                # success/failure
                'step_count' : self.step_counter,
                'fall_flag'  : self.env.fall_flag
            }
            self.logger.log_data(**data)