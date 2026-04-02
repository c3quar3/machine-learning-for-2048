from cofig import NUM_ENVS
from env import Game2048Env
from tianshou.env import DummyVectorEnv


def main():
    def env_factory():
        return Game2048Env()

    return DummyVectorEnv([env_factory for _ in range(NUM_ENVS)])

