import copy
import random
import time
import os
from env import Game2048Env

def get_best_action_monte_carlo(game_core, searches_per_move=40, search_depth=10):
    """
    纯蒙特卡洛搜索 (Pure Monte Carlo Search)
    对每个合法的初始动作，进行多次随机模拟，返回平均得分最高的动作。
    
    参数:
        game_core: 当前的 Core_2048 实例
        searches_per_move: 每个动作模拟的次数 (越大越聪明，但越慢)
        search_depth: 每次模拟往后看多少步
    """
    best_action = -1
    max_avg_score = -1
    
    # 动作：0=Up, 1=Right, 2=Down, 3=Left
    for first_action in range(4):
        total_score = 0
        valid_simulations = 0
        
        for _ in range(searches_per_move):
            # 1. 复制当前游戏状态，避免弄乱真实的棋盘
            sim_game = copy.deepcopy(game_core)
            
            # 2. 尝试执行第一步
            moved, reward, is_over = sim_game.step(first_action)
            
            # 如果这个动作撞墙了根本无法移动，直接放弃这个方向的模拟
            if not moved:
                break 
            
            valid_simulations += 1
            current_sim_score = reward
            
            # 3. 继续随机走 N 步，或者直到死局
            steps = 0
            while not is_over and steps < search_depth:
                rand_action = random.randint(0, 3)
                _, sim_reward, is_over = sim_game.step(rand_action)
                current_sim_score += sim_reward
                steps += 1
                
            total_score += current_sim_score
            
        # 4. 计算这个动作的平均期望得分
        if valid_simulations > 0:
            avg_score = total_score / valid_simulations
            if avg_score > max_avg_score:
                max_avg_score = avg_score
                best_action = first_action
                
    # 如果所有动作都无效（死局边缘），随便返回一个动作尽人事听天命
    if best_action == -1:
        best_action = random.randint(0, 3)
        
    return best_action

def clear_screen():
    """跨平台的清屏函数，用于制造动画效果"""
    os.system('cls' if os.name == 'nt' else 'clear')

def evaluate_baseline():
    env = Game2048Env()
    obs, info = env.reset()
    done = False
    step_count = 0
    
    action_names = {0: "⬆️ 向上", 1: "➡️ 向右", 2: "⬇️ 向下", 3: "⬅️ 向左"}
    
    clear_screen()
    print("🤖 传统算法 (蒙特卡洛搜索) 陪练开始！")
    env.render()
    time.sleep(1)

    while not done:
        # 使用算法计算最佳动作，直接传入环境的 game 核心
        # 你可以通过调大 searches_per_move 和 search_depth 让它变强
        action = get_best_action_monte_carlo(env.game, searches_per_move=40, search_depth=15)
        
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        step_count += 1
        
        clear_screen()
        print(f"👣 步数: {step_count} | 🧠 算法预测最稳动作: {action_names[action]}")
        env.render()
        
    print(f"\n🎉 传统算法测试结束！最终得分: {env.game._score}，总共存活了 {step_count} 步。")
    print("你可以把这个分数作为当前强化学习 AI 的一个小目标！")

if __name__ == "__main__":
    evaluate_baseline()