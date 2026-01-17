import numpy as np
from env.biped_rl_env import BipedRLEnv
from agent import DummyAgent
#from stable_baselines3 import PPO
#from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from wrappers.env_creator import make_biped_env
import matplotlib.pyplot as plt


def main(args):
    env = BipedRLEnv(args)
    obs, _ = env.reset()
    dummy_agent = DummyAgent(env)
    step_counter = 0
    max_steps = 10 
    #model = PPO.load("ppo_biped", env=env)
    i=0
    while env.env.is_alive:
        stance_leg = env.stance_leg
        print("Stance leg in RL loop:")
        print(stance_leg)
        action = dummy_agent.get_action(stance_leg) #model.predict(obs, deterministic=True)
        print('action passed', action)
        obs, reward, done, _, info = env.step(action)
        step_counter += 1
        print("REWARD OBTAINED after each step:")
        print(reward)

    log_data = env.logger
    log_data.log_dump('biped_data.txt')
        

if __name__ == "__main__":
    args = {}

    # env arguments
    args['is_render']   = True
    args['xml_file']    = 'biped.xml'
    args['cam_azi']     = 90
    args['cam_ele']     = -10
    args['cam_dist']    = 5
    args['mass']= 10.0  
    args['log_enable'] = True

    # task-specific arguments 
    args['foot_position_task_weight'] = 100
    args['lin_mom_task_weight'] = 100
    args['torso_ori_task_weight'] = 100
    args['joint_tracking_weight'] = 0.1
    args['joint_torque_control_cost'] = 0.05
    args['force_control_cost'] = 0
    args['Kp_foot_pos_track'] = 16000
    args['Kd_foot_pos_track'] = 1000
    args['Kd_foot_vel_damp'] = 100
    args['Kp_com'] = 16000
    args['Kd_com'] = 1000
    args['Kp_torso'] = 2800
    args['Kd_torso'] = 100
    args['Kp_q'] = 100
    args['Kd_q'] = 10

    # controller arguments
    args['joint_cntrl_timestep'] = 0.001
    args['high_cntrl_timestep'] = 0.2
    args['des_com_height'] = 0.39
    args['step_time']=0.2
    args['once_per_step_high_ctrl_flag'] = True
    args['step_height'] = 0.05
    args['walk_mode'] = 'alipm'
    args['gravity'] = 9.81
    args['mpc_horizon'] = 4
    args['des_forward_vel'] = 0.4
    args['des_lateral_vel'] = 0
    args['hip_width'] = 2 * 0.0636
    args['desired_forward_velocity'] = args['des_forward_vel']
    args['desired_lateral_velocity'] = args['des_lateral_vel']
    args['terrain_slope'] = 0.0
    args['dt'] = args['joint_cntrl_timestep']

    main(args)