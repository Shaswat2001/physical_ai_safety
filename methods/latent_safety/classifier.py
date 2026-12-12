import torch
import torch.nn as nn

from world_model import EMBED

class FailureClassifier(nn.Module):
    def __init__(self, hidden=788):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(2 * EMBED, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, front, wrist):
        return self.mlp(torch.cat([front, wrist], -1)).mean((-2, -1))
