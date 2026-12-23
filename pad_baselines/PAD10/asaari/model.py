"""Denoising autoencoder for 128x128 single-channel images.

Architecture and loss after Asaari et al. (2026), sections 3.2–3.4.
Design choices left unspecified in the paper are documented in METHODS.md.
"""

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F


SIDE = 128
BANDS = ("joint", "plain", "paper", "display")


def image_tensor(x):
    if (
        not isinstance(x, np.ndarray)
        or x.ndim != 2
        or x.dtype != np.uint8
        or min(x.shape) < 16
        or not np.ptp(x)
    ):
        raise ValueError("Нужен непустой одноканальный кадр uint8 не меньше 16 × 16")
    y = Image.fromarray(x).resize((SIDE, SIDE), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(y, dtype=np.float32)).unsqueeze(0) / 127.5 - 1.0


def block(a, b):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=1, bias=False),
        nn.BatchNorm2d(b),
        nn.ReLU(),
        nn.Conv2d(b, b, 3, padding=1, bias=False),
        nn.BatchNorm2d(b),
        nn.ReLU(),
    )


class DAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.ModuleList([block(1, 32), block(32, 64), block(64, 128)])
        self.center = block(128, 256)
        self.up = nn.ModuleList(
            [nn.ConvTranspose2d(k * 2, k, 2, stride=2) for k in (128, 64, 32)]
        )
        self.decode = nn.ModuleList([block(k * 2, k) for k in (128, 64, 32)])
        self.head = nn.Sequential(nn.Conv2d(32, 1, 1), nn.Tanh())

    def forward(self, x):
        if x.ndim != 4 or tuple(x.shape[1:]) != (1, SIDE, SIDE):
            raise ValueError("Ожидается B × 1 × 128 × 128")
        skips = []
        for layer in self.down:
            x = layer(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.center(x)
        latent = x.mean(dim=(2, 3))
        for up, dec, skip in zip(self.up, self.decode, reversed(skips)):
            x = dec(torch.cat((up(x), skip), dim=1))
        return self.head(x), latent


class Sphere:
    """EMA of center and mean squared distance. Only update for genuine train batches."""

    def __init__(self):
        self.center = None
        self.radius = None

    @torch.no_grad()
    def update(self, z):
        c = z.mean(dim=0)
        self.center = c if self.center is None else self.center.lerp(c, 0.1)
        r = ((z - self.center) ** 2).sum(dim=1).mean()
        self.radius = r if self.radius is None else self.radius.lerp(r, 0.1)

    def loss(self, z):
        if self.center is None:
            raise ValueError("Не задан центр SVDD")
        return torch.relu(((z - self.center) ** 2).sum(dim=1) - self.radius).mean()


def losses(y, target, z, sphere):
    recon = 0.5 * F.mse_loss(y, target)
    for k, w in [(0.5, 0.3), (0.25, 0.2)]:

        def resize(x):
            return F.interpolate(
                x, scale_factor=k, mode="bilinear", align_corners=False
            )

        recon = recon + w * F.mse_loss(resize(y), resize(target))
    dx = y.new_tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
    filters = torch.stack((dx, dx.T)).unsqueeze(1)
    grad = F.conv2d(y - target, filters, padding=1).abs().mean(dim=(0, 2, 3)).sum()
    latent = sphere.loss(z)
    total = 0.8 * recon + 0.1 * grad + 0.1 * latent
    return total, torch.stack((recon, grad, latent)).detach()


def augment(clean, generator, extended=True):
    """Align the denoising target with the perturbed geometry. No dev/test transforms."""

    def rand(*shape):
        return torch.rand(*shape, generator=generator)

    b = len(clean)
    angle = (rand(b) * 2 - 1) * np.pi / 36
    a, c = torch.sin(angle), torch.cos(angle)
    t = (rand(b, 2) * 2 - 1) * 0.10
    mat = torch.stack((c, -a, t[:, 0], a, c, t[:, 1]), dim=1).view(-1, 2, 3)
    target = F.grid_sample(
        clean,
        F.affine_grid(mat, clean.shape, align_corners=False),
        padding_mode="border",
        align_corners=False,
    )
    noisy = target.clone()
    if extended:
        for i in range(b):
            if rand(1).item() < 0.25:
                top, left = (rand(2) * 104).long().tolist()
                p = noisy[i, :, top : top + 24, left : left + 24]
                p.copy_((p - p.mean()) * (0.85 + 0.30 * rand(1).item()) + p.mean())
            if rand(1).item() < 0.20:
                top, left = (rand(2) * 112).long().tolist()
                tile = noisy[i, :, top : top + 16, left : left + 16]
                tile[tile < tile.mean()] = tile.mean()
            if rand(1).item() < 0.15:
                j = int(rand(1).item() * 8)
                noisy[i, :, j::8, :] -= 0.035
                noisy[i, :, :, j::8] -= 0.035
    noisy += torch.randn(noisy.shape, generator=generator) * 0.05
    return noisy.clamp(-1, 1), target


def weights(mode):
    if mode not in BANDS:
        raise ValueError("Unknown spectrum")
    p = torch.arange(-64, 64, dtype=torch.float32)
    r2 = p[:, None] ** 2 + p[None, :] ** 2
    w = torch.ones((128, 128))
    if mode in ("joint", "paper"):
        w[(r2 >= 25**2) & (r2 <= 50**2)] = 1.2
    if mode in ("joint", "display"):
        w[r2 > 50**2] = 1.8
    return w


def spectrum(x, y):
    """Absolute difference between centered FFT magnitudes. Score = minus error."""
    if x.shape != y.shape or tuple(x.shape[1:]) != (1, 128, 128):
        raise ValueError("Invalid input shape")

    def amplitude(a):
        return torch.fft.fftshift(torch.fft.fft2(a[:, 0]), dim=(-2, -1)).abs()

    return (amplitude(x) - amplitude(y)).abs()


def scores(residual):
    result = {k: -(residual * weights(k)).mean(dim=(1, 2)) for k in BANDS}
    if not torch.isfinite(result["joint"]).all():
        raise ValueError("Нечисловая оценка")
    return result
