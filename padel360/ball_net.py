"""Small CNN that confirms ball candidates.

Input: 48x48 patch with 6 channels = 3 consecutive grey frames (motion) + the colour patch of the middle frame.
"""
import torch, torch.nn as nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        c = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
        self.f = nn.Sequential(c(6, 24), c(24, 24), nn.MaxPool2d(2), c(24, 48), c(48, 48), nn.MaxPool2d(2),
                               c(48, 64), nn.MaxPool2d(2), c(64, 64), nn.AdaptiveAvgPool2d(1))
        self.h = nn.Linear(64, 1)

    def forward(self, x):
        return self.h(self.f(x).flatten(1)).squeeze(1)


def to_tensor(X):
    return torch.from_numpy(X).permute(0, 3, 1, 2).float().div(255)
