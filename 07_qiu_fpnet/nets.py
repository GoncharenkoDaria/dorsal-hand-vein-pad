"""07 · Qiu (2017). FPNet patch classifier."""

from __future__ import annotations

from torch import nn

from .preprocessing import tensor

__all__ = [
    "FPNet",
    "patches",
    "tensor",
]


def patches(x, side=32, stride=16):
    if x.ndim != 4 or x.shape[1] != 1 or min(x.shape[2:]) < side or stride <= 0:
        raise ValueError("Неверная геометрия фрагмента")
    return (
        x.unfold(2, side, stride)
        .unfold(3, side, stride)
        .contiguous()
        .view(len(x), -1, 1, side, side)
    )


class FPNet(nn.Module):
    """Qiu et al. Patch classifier trained from scratch, two conv/pool and two dense layers."""

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, 16, 5),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 64),
            nn.ReLU(),
        )
        self.head = nn.Linear(64, 2)

    def forward(self, x):
        p = patches(x)
        h = self.body(p.flatten(0, 1))
        logits = self.head(h).reshape(len(x), p.shape[1], 2)
        return logits, h.reshape(len(x), p.shape[1], -1).mean(1)
