import torch
import torch.nn as nn
import torch.nn.functional as F


class Net(nn.Module):
    def __init__(self, action_shape, device="cpu"):
        super().__init__()
        self.device = device
        self.max_val_embedding = 16

        if isinstance(action_shape, int):
            action_dim = action_shape
        else:
            action_dim = int(torch.tensor(action_shape).prod().item())

        self.conv1 = nn.Conv2d(in_channels=self.max_val_embedding, out_channels=128, kernel_size=2, padding=1)
        self.conv2 = nn.Conv2d(in_channels=128, out_channels=128, kernel_size=2)
        self.conv3 = nn.Conv2d(in_channels=128, out_channels=128, kernel_size=2)

        self.fc1 = nn.Linear(128 * 3 * 3, 256)
        self.fc2 = nn.Linear(256, action_dim)

    def forward(self, obs, state=None, info=None):
        if not isinstance(obs, torch.Tensor):
            obs = torch.as_tensor(obs, dtype=torch.long, device=self.device)
        else:
            obs = obs.to(self.device)
            if obs.dtype != torch.long:
                obs = obs.long()

        if obs.dim() == 2:
            obs = obs.unsqueeze(0)

        obs_float = obs.float()
        obs = torch.where(obs > 0, torch.log2(obs_float), torch.zeros_like(obs_float)).long()
        obs = torch.clamp(obs, 0, self.max_val_embedding - 1)

        x = F.one_hot(obs, num_classes=self.max_val_embedding).float()
        x = x.permute(0, 3, 1, 2)

        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))

        x = x.reshape(x.size(0), -1)
        x = F.relu(self.fc1(x))
        logits = self.fc2(x)
        return logits, state

