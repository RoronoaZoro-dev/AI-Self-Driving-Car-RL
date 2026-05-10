import torch
import torch.nn as nn

class DQN(nn.Module):
    def __init__(self):
        super().__init__()
        # Input: 5 sensors + normalized angle + normalized speed = 7
        # Output: 4 actions (left, right, forward, brake)
        self.net = nn.Sequential(
            nn.Linear(7, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 4)  # 4 actions
        )

    def forward(self, x):
        return self.net(x)