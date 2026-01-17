# wrappers/env_creator.py

from env.biped_rl_env import BipedRLEnv
from gymnasium.wrappers import TimeLimit
import gymnasium as gym

def make_biped_env(args, max_episode_steps=1000):
    def _init():
        env = BipedRLEnv(args)
        env = TimeLimit(env, max_episode_steps=max_episode_steps)
        return env
    return _init
