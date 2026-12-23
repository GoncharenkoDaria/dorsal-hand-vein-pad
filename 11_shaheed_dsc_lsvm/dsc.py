"""Residual depthwise-separable encoder. PAD decision is the external linear SVM."""

from torch import nn


class Separable(nn.Sequential):
    def __init__(self, a, b):
        super().__init__(
            nn.Conv2d(a, a, 3, padding=1, groups=a, bias=False),
            nn.Conv2d(a, b, 1, bias=False),
            nn.BatchNorm2d(b),
        )


class Block(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.branch = nn.Sequential(
            Separable(a, b), nn.ReLU(), Separable(b, b), nn.MaxPool2d(3, 2, padding=1)
        )
        self.skip = nn.Conv2d(a, b, 1, stride=2, bias=False)
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(self.branch(x) + self.skip(x))


class DSC(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 16, 3, 2, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 24, 3, 1, 1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(),
        )
        self.blocks = nn.Sequential(Block(24, 32), Block(32, 64), Block(64, 96))
        self.head = nn.Sequential(nn.Dropout(0.25), nn.Linear(96 * 4 * 4, 2))

    def forward(self, x):
        f = self.blocks(self.stem(x)).flatten(1)
        return self.head(f), f
