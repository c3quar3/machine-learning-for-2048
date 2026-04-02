import os
import torch
import pprint
import gymnasium as gym
import tianshou as ts
# 新版 API：按模块精确导入策略、优化器工厂和训练参数类
from tianshou.algorithm.modelfree.dqn import DiscreteQLearningPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.data import Collector, VectorReplayBuffer
from tianshou.trainer import OffPolicyTrainerParams
from tianshou.utils import TensorboardLogger
from torch.utils.tensorboard import SummaryWriter

# 导入我们已有的模块
from wrapper import main as get_envs
from net import Net
from utils import get_args, get_log_path, set_seed

def train():
    # 1. 获取参数和设置随机种子
    args = get_args()
    set_seed(args.seed)
    
    # 2. 创建训练和测试环境
    train_envs = get_envs()
    test_envs = get_envs()
    
    # 3. 初始化动作空间和神经网络
    # Gym 规定 2048 为 4 个离散动作
    action_space = gym.spaces.Discrete(4)
    net = Net(action_shape=4, device=args.device).to(args.device)
    
    # 4. 【新语法】设置优化器工厂
    optim = AdamOptimizerFactory(lr=args.lr)
    
    # 5. 【新语法】定义离散 Q 学习策略 (Policy)
    policy = DiscreteQLearningPolicy(
        model=net,
        action_space=action_space,
        eps_training=0.1,  # 默认的训练时探索率
        eps_inference=0.01 # 测试时的探索率
    )
    
    # 6. 【新语法】定义 DQN 算法核心逻辑 (Algorithm)
    algorithm = ts.algorithm.DQN(
        policy=policy,
        optim=optim,
        gamma=0.99,
        n_step_return_horizon=args.n_step,
        target_update_freq=args.target_update_freq,
        is_double=True
    )
    
    # 7. 【新语法】收集器现在直接接收 Algorithm 实例，而不是 Policy
    buffer = VectorReplayBuffer(total_size=20000, buffer_num=len(train_envs))
    train_collector = Collector(algorithm, train_envs, buffer, exploration_noise=True)
    test_collector = Collector(algorithm, test_envs, exploration_noise=True)
    
    # 日志设置
    log_path = get_log_path(args)
    os.makedirs(log_path, exist_ok=True)
    writer = SummaryWriter(log_path)
    logger = TensorboardLogger(writer)

    # 8. 探索率 (Epsilon) 衰减函数
    def train_fn(epoch, env_step):
        # 随着训练步数增加，逐渐降低随机探索的概率，新版直接更新属性即可
        eps = max(0.05, 1.0 - env_step / 50000)
        policy.eps_training = eps 

    print("🚀 开始使用 Tianshou 最新 API 训练 2048 Agent...")
    
    # 9. 【新语法】使用 OffPolicyTrainerParams 配置训练参数
    trainer_params = OffPolicyTrainerParams(
        training_collector=train_collector,
        test_collector=test_collector,
        max_epochs=args.epoch,
        epoch_num_steps=2000,
        collection_step_num_env_steps=10, # 替代旧版的 step_per_collect
        test_step_num_episodes=10,        # 替代旧版的 episode_per_test
        batch_size=args.batch_size,
        update_step_num_gradient_steps_per_sample=0.1,
        training_fn=train_fn,
        logger=logger,
    )
    
    # 10. 启动训练
    result = algorithm.run_training(trainer_params)
    
    print("\n📊 训练统计结果:")
    pprint.pprint(result)
    
    # 保存模型
    model_save_path = os.path.join(log_path, 'policy.pth')
    torch.save(policy.state_dict(), model_save_path)
    print(f"✅ 训练完成！模型参数已安全保存至: {model_save_path}")

if __name__ == '__main__':
    train()