import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class Net(nn.Module):
    def __init__(self, action_shape, device='cpu'):
        super().__init__()
        self.device = device
        self.action_shape = action_shape
        self.max_val_embedding = 16 #定义最大值
        
        # --- 网络层定义 ---
        
        # 卷积层 1: 提取初步的相邻特征
        # 输入: (Batch, 16, 4, 4) -> 16 个通道对应 16 种不同的数字
        # 输出: (Batch, 128, 4, 4)
        # kernel_size=(2, 2) 是为了捕捉 2x2 小格子的关系，padding='same' 保持大小
        self.conv1 = nn.Conv2d(in_channels=self.max_val_embedding, 
                               out_channels=128, 
                               kernel_size=(2, 2), 
                               padding=1) # padding=1 稍微大一点，后续 crop 或调整

        # 卷积层 2: 加深特征理解
        # 输入: (Batch, 128, 5, 5) (因为上面的 padding)
        # 输出: (Batch, 128, 4, 4)
        self.conv2 = nn.Conv2d(in_channels=128, out_channels=128, kernel_size=(2, 2))
        
        # 卷积层 3: 继续提取
        # 输出: (Batch, 128, 3, 3)
        self.conv3 = nn.Conv2d(in_channels=128, out_channels=128, kernel_size=(2, 2))

        # 全连接层 (Dueling DQN 结构可选，这里先写标准的 DQN 结构)
        # 经过几次卷积，我们把它展平
        # 注意：这里维度的计算依赖于你的 padding 和 kernel 策略。
        # 简单的做法是展平后接 Linear
        self.fc1 = nn.Linear(128 * 3 * 3, 256) 
        self.fc2 = nn.Linear(256, np.prod(action_shape))

    def forward(self, obs, state=None, info={}):
        """
        obs: 输入的观测值。
             如果是 gym 返回的，通常是 numpy array (4,4) 或 (B, 4, 4)。
             我们需要把它变成 Tensor 并进行 One-Hot 编码。
        """
        # 1. 数据类型转换与设备迁移
        if not isinstance(obs, torch.Tensor):
            obs = torch.tensor(obs, dtype=torch.long, device=self.device)
        
        # 确保 obs 是 long 类型 (用于 One-Hot)
        if obs.dtype != torch.long:
            obs = obs.long()

        # 处理 batch 维度
        # 如果输入是 (4,4)，变成 (1, 4, 4)
        if len(obs.shape) == 2:
            obs = obs.unsqueeze(0)
            
        # 2. 预处理：数值 -> Log数值 (如果 wrapper 没做)
        # 假设 obs 输入的是原始分数 (0, 2, 4, 8...)，我们需要转成指数 (0, 1, 2, 3...)
        # 如果你的 wrapper 已经做过 log2 处理，请注释掉下面这两行
        mask_0 = (obs == 0)
        obs = torch.log2(obs.float()).long()
        obs[mask_0] = 0  # 0 的 log 是负无穷，修正回 0
        
        # 限制最大值防止越界 (虽然一般到不了 16)
        obs = torch.clamp(obs, 0, self.max_val_embedding - 1)

        # 3. 核心：One-Hot Encoding
        # Input: (Batch, 4, 4)
        # Output: (Batch, 4, 4, 16)
        x = F.one_hot(obs, num_classes=self.max_val_embedding).float()
        
        # 4. 维度变换：适应 Conv2d
        # (Batch, 4, 4, 16) -> (Batch, 16, 4, 4) (Channel first)
        x = x.permute(0, 3, 1, 2)

        # 5. 卷积网络前向传播
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x)) # 输出 (Batch, 128, 3, 3)

        # 6. 展平
        x = x.reshape(x.size(0), -1)

        # 7. 全连接输出 Q 值
        x = F.relu(self.fc1(x))
        logits = self.fc2(x)

        return logits, state