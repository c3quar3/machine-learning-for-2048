import gymnasium as gym
import numpy as np
from gymnasium import spaces

from core_2048 import Core_2048


class Game2048Env(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 4}

    def __init__(self):
        self.game = Core_2048()
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(low=0, high=2**17, shape=(4, 4), dtype=np.int32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.game.reset()
        observation = np.asarray(self.game.get_board(), dtype=np.int32)
        info = {}
        return observation, info

    def step(self, action):
        if not self.action_space.contains(int(action)):
            raise ValueError(f"Invalid action: {action}")

        moved, raw_reward, is_over = self.game.step(int(action))
        observation = np.asarray(self.game.get_board(), dtype=np.int32)

        reward = -1.0 if not moved else float(raw_reward)
        terminated = is_over
        truncated = False
        info = {"score": self.game._score, "moved": moved}
        return observation, reward, terminated, truncated, info

    def render(self):
        board = self.game.get_board()
        print("-" * 20)
        print(f"Score: {self.game._score}")
        for row in board:
            print(" ".join(f"{value if value != 0 else '.':>4}" for value in row))
        print("-" * 20)


if __name__ == "__main__":
    env = Game2048Env()
    obs, _ = env.reset()
    print("Initial board:\n", obs)

    done = False
    steps = 0
    while not done:
        action = env.action_space.sample()
        _, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        steps += 1
        if steps % 10 == 0:
            print(f"Step: {steps}, action: {action}, reward: {reward}")
            env.render()

    print(f"Game over after {steps} steps")

