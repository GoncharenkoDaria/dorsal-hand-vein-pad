import numpy as np
import pytest
import torch

from asaari.engine import (
    Settings,
    OfflineAdam,
    configure,
    save_model,
    load_model,
    train_inputs,
)
from asaari.model import (
    DAE,
    Sphere,
    augment,
    losses,
    weights,
    spectrum,
    scores,
    image_tensor,
)
from vein_pad.demo import make_demo
from vein_pad.data import read_manifest

configure(2)


def test_architecture():
    net = DAE().eval()
    with torch.inference_mode():
        y, z = net(torch.randn(2, 1, 128, 128))
    assert y.shape == (2, 1, 128, 128) and z.shape == (2, 256)
    assert y.min() >= -1 and y.max() <= 1
    assert sum(p.numel() for p in net.parameters()) == 1926433


def test_resize_and_range():
    a = np.zeros((80, 80), dtype=np.uint8)
    a[:, 40:] = 255
    x = image_tensor(a)
    assert x.shape == (1, 128, 128) and x.min() == -1 and x.max() == 1


@pytest.mark.parametrize(
    "a",
    [
        np.ones((80, 80), np.uint8),
        np.zeros((20, 18, 3)),
        np.arange(24 * 24, dtype=np.uint16).reshape(24, 24),
    ],
)
def test_bad_input(a):
    with pytest.raises(ValueError):
        image_tensor(a)


def test_filter_boundaries():
    v = weights("joint")[64]
    for r, value in [(0, 1), (24, 1), (25, 1.2), (50, 1.2), (51, 1.8)]:
        assert float(v[64 + r]) == pytest.approx(value)
    assert weights("plain").eq(1).all()
    assert weights("paper")[64, 120] == 1 and weights("display")[64, 89] == 1


def test_spectral_against_numpy():
    rng = np.random.default_rng(42)
    a, b = rng.uniform(-1, 1, (2, 3, 1, 128, 128)).astype("float32")
    z = spectrum(torch.from_numpy(a), torch.from_numpy(b))

    def amp(x):
        return np.abs(np.fft.fftshift(np.fft.fft2(x[:, 0]), axes=(-2, -1)))

    r, c = np.ogrid[-64:64, -64:64]
    distance = np.hypot(r, c)
    mask = np.where(distance < 25, 1, np.where(distance <= 50, 1.2, 1.8))
    ref = -np.mean(np.abs(amp(a) - amp(b)) * mask, axis=(1, 2))
    np.testing.assert_allclose(scores(z)["joint"].numpy(), ref, rtol=2e-6)


def test_identity():
    x = torch.randn(1, 1, 128, 128)
    assert all(v.item() == 0 for v in scores(spectrum(x, x)).values())


def test_svdd_momentum_and_loss():
    s = Sphere()
    x = torch.tensor([[0.0, 0.0], [2.0, 0.0]])
    s.update(x)
    torch.testing.assert_close(s.center, torch.tensor([1.0, 0.0]))
    assert s.radius == 1 and s.loss(x) == 0
    assert s.loss(torch.tensor([[4.0, 0.0]])) == 8
    s.update(x + 2.0)
    torch.testing.assert_close(s.center, torch.tensor([1.2, 0.2]))
    assert float(s.radius) == pytest.approx(0.9 + 0.1 * (1 + 2 * 1.8**2))


def test_loss_zero_and_gradients():
    x = torch.rand(2, 1, 128, 128)
    z = torch.ones(2, 256)
    sphere = Sphere()
    sphere.update(z)
    assert losses(x, x, z, sphere)[0] == 0
    y = (x + 0.02).requires_grad_()
    total, parts = losses(y, x, z, sphere)
    torch.testing.assert_close(total, 0.8 * parts[0] + 0.1 * parts[1] + 0.1 * parts[2])
    total.backward()
    assert torch.isfinite(y.grad).all() and torch.count_nonzero(y.grad) > 0


def test_adam_against_scalar_reference():
    p = torch.nn.Parameter(torch.tensor([0.1, -0.35], dtype=torch.float64))
    ref = p.detach().numpy().copy()
    m = v = 0
    opt = OfflineAdam([p])
    for step in range(1, 7):
        g = np.array([0.54 - step / 20, -0.41 + step / 6])
        p.grad = torch.tensor(g)
        opt.step()
        g += 1e-5 * ref
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        ref -= 1e-4 * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
        np.testing.assert_allclose(p.detach().numpy(), ref, rtol=0, atol=1e-13)


def test_augmentation_is_reproducible():
    x = torch.rand(8, 1, 128, 128)
    old = x.clone()
    a, b = augment(x, torch.Generator().manual_seed(7))
    c, d = augment(x, torch.Generator().manual_seed(7))
    assert torch.equal(a, c) and torch.equal(b, d)
    assert torch.equal(x, old) and not torch.equal(a, b)
    assert a.max() <= 1 and a.min() >= -1


def test_training_excludes_attacks_and_test(tmp_path):
    samples = read_manifest(make_demo(tmp_path / "data"))
    cfg = Settings(epochs=1)
    first, dev, seen, validation = train_inputs(samples, "full", cfg)
    assert len(first) == 24 and len(dev) == 1 and len(dev[0]) == 12
    for s in samples:
        if s.split == "test" or not s.label:
            s.full.write_bytes(b"synthetic unreadable fixture")
    x, y, a, b = train_inputs(samples, "full", cfg)
    assert torch.equal(first, x) and torch.equal(dev[0], y[0])
    assert seen == a and b == validation


def test_save_and_reload(tmp_path):
    net = DAE().eval()
    p = tmp_path / "local.npz"
    meta = dict(format="asaari-1", view="full", mode="joint", threshold=-8.0)
    save_model(p, net, meta)
    other, info = load_model(p)
    assert info == meta
    for a, b in zip(net.state_dict().values(), other.state_dict().values()):
        assert torch.equal(a, b)
    with pytest.raises(FileExistsError):
        save_model(p, net, meta)


def test_broken_npz(tmp_path):
    p = tmp_path / "bad.npz"
    np.savez(p, header='{"format":"unexpected"}')
    with pytest.raises(ValueError):
        load_model(p)


@pytest.mark.parametrize(
    "kwargs", [dict(seed=-1), dict(epochs=0), dict(batch=0), dict(validation="test")]
)
def test_bad_configuration(kwargs):
    with pytest.raises(ValueError):
        Settings(**kwargs)
