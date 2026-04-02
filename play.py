import os
import time
import glob
import torch
import tianshou as ts
from tianshou.algorithm.modelfree.dqn import DiscreteQLearningPolicy

# 导入你已经封装好的库
from env import Game2048Env
from net import Net
from utils import get_args

def find_latest_model(base_dir="log"):
    """辅助函数：在 log 文件夹中自动寻找最新保存的模型"""
    list_of_files = glob.glob(f'{base_dir}/**/*.pth', recursive=True)
    if not list_of_files:
        return None
    # 按文件创建时间排序，返回最新的
    return max(list_of_files, key=os.path.getctime)

def play():
    # 1. 基础设置 (测试时我们只用 CPU 即可，速度也很快)
    args = get_args()
    device = 'cpu'
    
    # 动作映射字典，为了在终端打印好看
    action_names = {0: "⬆️ 向上", 1: "➡️ 向右", 2: "⬇️ 向下", 3: "⬅️ 向左"}

    # 2. 寻找并加载模型路径
    model_path = find_latest_model()
    if model_path is None:
        print("❌ 没有在 log 目录下找到 policy.pth 模型文件！请先运行 train.py 进行训练。")
        return
    print(f"✅ 找到最新模型: {model_path}")

    # 3. 初始化环境
    env = Game2048Env()
    
    # 4. 初始化网络和策略 (与 train.py 保持一致)
    net = Net(action_shape=env.action_space.n, device=device).to(device)
    policy = DiscreteQLearningPolicy(
        model=net,
        action_space=env.action_space,
        eps_training=0.0,
        eps_inference=0.0  # 🌟 关键：测试时完全关闭随机探索，使用纯贪心策略
    )
    
    # 将训练好的权重加载到策略中，并开启评估模式
    policy.load_state_dict(torch.load(model_path, map_location=device))
    policy.eval()

    # 5. 开始游戏循环
    obs, info = env.reset()
    done = False
    step_count = 0
    
    # 初次渲染
    clear_screen()
    print("🎮 游戏开始！")
    env.render()
    time.sleep(1)

    while not done:
        # Tianshou 策略的输入需要是一个 Batch
        batch = ts.data.Batch(obs=[obs], info=[info])
        
        # 禁用梯度计算，加速推理
        with torch.no_grad():
            result = policy(batch)
            action = result.act[0] # 取出第一条数据的动作 (因为我们没用 VectorEnv)
        
        # 环境执行动作
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        step_count += 1
        
        # 终端动画效果：清屏 -> 打印动作 -> 渲染当前盘面
        clear_screen()
        print(f"👣 步数: {step_count} | 🤖 AI 选择动作: {action_names[int(action)]} | 💰 本步奖励: {reward}")
        env.render()
        
        # 稍微暂停，让肉眼能看清移动过程
        time.sleep(0.15) 
        
    print(f"\n🎉 游戏结束！最终得分: {env.game._score}，总共存活了 {step_count} 步。")

def clear_screen():
    """跨平台的清屏函数，用于制造动画效果"""
    os.system('cls' if os.name == 'nt' else 'clear')

if __name__ == "__main__":
    play()