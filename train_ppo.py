# train_ppo.py
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from wrappers.env_creator import make_biped_env
import gymnasium as gym

def main():
    args = {
        # -- Same args as before --
        'is_render': False,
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

    # Create vectorized environment
    env_fn = make_biped_env(args)
    env = DummyVecEnv([env_fn])  # wrap for SB3

    # Normalize obs & rewards
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.)

    # PPO agent
    model = PPO("MlpPolicy", env, verbose=1, tensorboard_log="./ppo_biped_tensorboard/")

    # Train
    model.learn(total_timesteps=10000)

    # Save model
    model.save("ppo_biped")
    env.save("ppo_biped.vecnormalize")

    # Optionally test
    # model = PPO.load("ppo_biped", env=env)
    # obs = env.reset()
    # while True:
    #     action, _ = model.predict(obs)
    #     obs, reward, done, info = env.step(action)
    #     env.render()

if __name__ == "__main__":
    main()
