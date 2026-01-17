# test_ppo.py

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from wrappers.env_creator import make_biped_env
import gymnasium as gym

def test_model():
    # SAME args as in training!
    args = {
        'is_render': True,  # 👈 Turn rendering ON if available
        'xml_file': 'biped.xml',
        'cam_azi': 90,
        'cam_ele': -10,
        'cam_dist': 5,
        'mass': 10.0,
        'log_enable': True,
        'foot_position_task_weight': 100,
        'lin_mom_task_weight': 150,
        'torso_ori_task_weight': 35,
        'torso_vel_task_weight': 250,
        'joint_tracking_weight': 1,
        'joint_torque_control_cost': 0.05,
        'force_control_cost': 1000,
        'Kp_foot_pos_track': 16000,
        'Kd_foot_pos_track': 1000,
        'Kd_foot_vel_damp': 50,
        'Kp_com': 16000,
        'Kd_com': 1000,
        'Kp_torso': 2800,
        'Kd_torso': 100,
        'Kp_q': 100,
        'Kd_q': 10,
        'joint_cntrl_timestep': 0.001,
        'high_cntrl_timestep': 0.2,
        'des_com_height': 0.39,
        'step_time': 0.1,
        'once_per_step_high_ctrl_flag': True,
        'step_height': 0.05,
        'walk_mode': 'alipm',
        'gravity': 9.81,
        'mpc_horizon': 4,
        'des_forward_vel': 0.4,
        'des_lateral_vel': 0,
        'hip_width': 2 * 0.0636,
        'desired_forward_velocity': 0.4,
        'desired_lateral_velocity': 0.0,
        'terrain_slope': 0.0,
        'dt': 0.001
    }

    # Rebuild environment with same normalization
    env_fn = make_biped_env(args)
    env = DummyVecEnv([env_fn])

    # Must match normalization from training
    env = VecNormalize.load("ppo_biped.vecnormalize", env)
    env.training = False
    env.norm_reward = False

    # Load trained PPO
    model = PPO.load("ppo_biped", env=env)

    # Run one episode
    obs = env.reset()
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, _, info = env.step(action)

        print(f"Reward: {reward}")
        if hasattr(env.envs[0], 'render'):
            env.envs[0].render()

if __name__ == "__main__":
    test_model()
