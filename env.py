import gymnasium as gym
from gymnasium import spaces
import numpy as np

# 导入你刚刚整理好的类
from core_2048 import Core_2048

class Game2048Env(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 4}

    def __init__(self):
        # 实例化你的游戏核心
        self.game = Core_2048()
        
        # 动作空间：0, 1, 2, 3
        self.action_space = spaces.Discrete(4)
        
        # 观察空间：4x4 矩阵
        self.observation_space = spaces.Box(low=0, high=2**17, shape=(4, 4), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # 重置游戏核心
        self.game.reset()
        
        # 获取 numpy 格式的状态
        observation = np.array(self.game.get_board(), dtype=np.float32)
        info = {}
        
        return observation, info

    def step(self, action):
        # 调用我们在 Tiles 类里新写的通用接口
        moved, reward, is_over = self.game.step(action)
        
        # 这里的 observation 必须是 numpy array
        observation = np.array(self.game.get_board(), dtype=np.float32)
        
        # 设计奖励函数 (Reward Engineering)
        # 如果这一步没有移动 (moved=False)，通常要给一点负奖励惩罚，防止 AI 一直撞墙
        if not moved:
            reward = -1
        else:
            # 可以直接用得分作为奖励，也可以取 log 压缩一下
            reward = float(reward) 
        
        terminated = is_over
        truncated = False
        info = {"score": self.game._score}
        
        return observation, reward, terminated, truncated, info

    def render(self):
        # 简单的文本打印渲染
        board = self.game.get_board()
        print("-" * 20)
        print(f"Score: {self.game._score}")
        for row in board:
            # 格式化打印：把 0 打印成 . 方便看
            print(" ".join([f"{x if x!=0 else '.':>4}" for x in row]))
        print("-" * 20)

if __name__ == "__main__":
    #smoke test

    env = Game2048Env()
    
    obs, info = env.reset()

    print("初始状态:", obs)
    
    done = False
    step_count = 0
    

    while not done:

        action = env.action_space.sample() 
        obs, reward, terminated, truncated, info = env.step(action)       
        done = terminated or truncated
        step_count += 1
        
        if step_count % 10 == 0: 
            print(f"步数: {step_count}, 动作: {action}, 奖励: {reward}")
            env.render()
            
    print("游戏结束！总步数:", step_count)