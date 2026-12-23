"""Nguyen et al. (Sensors 2017) Table 3, customized Alex network."""

from torch import nn


class AlexPAD(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3, 96, 11, stride=2),
            nn.ReLU(),
            nn.LocalResponseNorm(5, alpha=1e-4, beta=0.75, k=2.0),
            nn.MaxPool2d(3, 2),
            nn.Conv2d(96, 128, 5, padding=2),
            nn.ReLU(),
            nn.LocalResponseNorm(5, alpha=1e-4, beta=0.75, k=2.0),
            nn.MaxPool2d(3, 2),
            nn.Conv2d(128, 192, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(192, 192, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(192, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(3, 2),
            nn.Flatten(),
        )
        self.fc6 = nn.Sequential(
            nn.Linear(4 * 8 * 128, 2048), nn.Dropout(0.5), nn.ReLU()
        )
        self.fc7 = nn.Linear(2048, 1024)
        self.output = nn.Sequential(nn.ReLU(), nn.Dropout(0.5), nn.Linear(1024, 2))

    def forward(self, x):
        if tuple(x.shape[1:]) != (1, 87, 151):
            raise ValueError("Нужен вход 87 × 151")
        h = self.fc7(self.fc6(self.body(x.expand(-1, 3, -1, -1))))
        return self.output(h), h
