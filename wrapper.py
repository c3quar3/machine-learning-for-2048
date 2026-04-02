import numpy as np
from tianshou.env import DummyVectorEnv
from cofig import NUM_ENVS
from env import Game2048Env
def main():
    num_envs = NUM_ENVS

    def env_factory():
        return Game2048Env()
    
    envs = DummyVectorEnv([env_factory for _ in range(num_envs)])
    return envs
    