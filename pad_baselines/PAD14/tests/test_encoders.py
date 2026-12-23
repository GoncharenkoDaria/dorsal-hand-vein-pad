import numpy as np
import pytest
import torch
from torch import nn
from pad14.nets import patches, tensor
from pad14.training import encoder, augment, classify, loss
from pad14.classifiers import train_head, linear, transform
from pad14.runner import load, save
from types import SimpleNamespace

torch.set_num_threads(2)


def test_patch_order():
    x = torch.arange(2 * 64 * 64).reshape(2, 1, 64, 64)
    stack = patches(x)
    assert stack.shape == (2, 9, 1, 32, 32)
    assert torch.equal(stack[:, 4], x[:, :, 16:48, 16:48])
    assert torch.equal(stack[:, 8], x[:, :, 32:, 32:])


@pytest.mark.parametrize(
    "item,params,dim,shape",
    [
        (7, 78978, 64, (1, 64, 64)),
        (8, 11607810, 1024, (1, 87, 151)),
        (11, 42586, 1536, (1, 64, 64)),
    ],
)
def test_forward_backward(item, params, dim, shape):
    x = tensor(np.tile(np.arange(128, dtype=np.uint8), (96, 1)), item)
    assert tuple(x.shape) == shape and -1 <= x.min() <= x.max() <= 1
    net = encoder(item)
    assert sum(p.numel() for p in net.parameters()) == params
    out, h = net(torch.stack((x, x)))
    assert h.shape == (2, dim)
    assert out.shape == ((2, 9, 2) if item == 7 else (2, 2))
    loss(out, torch.tensor([0, 1])).backward()
    assert all(
        v.grad is not None and torch.isfinite(v.grad).all() for v in net.parameters()
    )


def test_fpnet_average_probabilities():
    x = torch.randn(3, 1, 64, 64)
    net = encoder(7).eval()
    z = net(x)[0].detach().softmax(-1)[:, :, 1].mean(1).numpy()
    np.testing.assert_allclose(z, classify(net, 7, x, {}, 2), atol=1.0e-6)


def test_alex_geometry():
    net = encoder(8).eval()
    x = torch.zeros(1, 3, 87, 151)
    with torch.no_grad():
        assert net.body[:-1](x).shape == (1, 128, 4, 8)
    assert [m.out_channels for m in net.modules() if isinstance(m, nn.Conv2d)] == [
        96,
        128,
        192,
        192,
        128,
    ]
    assert net.fc7.in_features == 2048 and net.fc7.out_features == 1024
    with pytest.raises(ValueError):
        net(torch.ones(1, 1, 87, 150))


def test_depthwise_and_residual():
    net = encoder(11).eval()
    sep = [m for m in net.modules() if isinstance(m, nn.Conv2d) and m.groups > 1]
    assert len(sep) == 6 and all(
        m.groups == m.in_channels == m.out_channels for m in sep
    )
    x = torch.ones(2, 24, 32, 32)
    b = net.blocks[0]
    with torch.no_grad():
        assert torch.equal(b(x), torch.relu(b.branch(x) + b.skip(x)))


@pytest.mark.parametrize(
    "a",
    [
        np.ones((32, 32), dtype=np.uint8),
        np.ones((9, 32), dtype=np.uint8),
        np.ones((32, 32, 3), dtype=np.uint8),
        np.ones((32, 32), dtype=float),
    ],
)
def test_bad_input(a):
    with pytest.raises(ValueError):
        tensor(a, 7)


@pytest.mark.parametrize("i", [7, 8, 11])
def test_augmentation(i):
    x = torch.rand(3, 1, 64, 64)
    before = x.clone()
    torch.manual_seed(3)
    a = augment(x, i)
    torch.manual_seed(3)
    b = augment(x, i)
    assert torch.equal(x, before) and torch.equal(a, b)
    assert torch.equal(x, a) == (i == 7)


def dev_rows():
    return [
        SimpleNamespace(label=j % 2, presentation=str(j), split="dev") for j in range(8)
    ]


def test_pca_train_only():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(14, 30))
    dev = rng.normal(size=(8, 30))
    s, opts = train_head(8, x, [0, 1] * 7, dev_rows(), dev)
    assert [r["components"] for r in opts] == [5, 10, 13]
    assert (
        len(s["components"])
        == min(opts, key=lambda z: (z["dev_eer"], z["components"]))["components"]
    )
    np.testing.assert_allclose(s["mean"], x.mean(0))
    k = len(s["components"])
    np.testing.assert_allclose(
        s["components"] @ s["components"].T, np.eye(k), atol=1e-10
    )
    np.testing.assert_allclose(transform(x, s).mean(0), 0, atol=1e-10)
    np.testing.assert_allclose(transform(x, s).std(0), 1, atol=1e-10)


def test_pca_disallows_test():
    rows = dev_rows()
    rows[-1].split = "test"
    with pytest.raises(ValueError):
        train_head(8, np.eye(8), [0, 1] * 4, rows, np.eye(8))


def test_linear_deployment():
    from sklearn.svm import SVC

    rng = np.random.default_rng(19)
    x = rng.normal(size=(20, 15))
    other = rng.normal(size=(7, 15))
    labels = [0, 1] * 10
    s, _ = train_head(11, x, labels, None, None)
    expected = SVC(kernel="linear", class_weight="balanced", tol=1e-5).fit(
        transform(x, s), labels
    )
    np.testing.assert_allclose(
        linear(other, s), expected.decision_function(transform(other, s)), atol=2e-7
    )


def test_safe_roundtrip(tmp_path):
    p = tmp_path / "model.npz"
    net = encoder(7).eval()
    m = dict(format="pad14.1", item=7, view="full", threshold=0.45, batch=8)
    save(p, m, net, {})
    meta, net2, head = load(p)
    x = torch.randn(2, 1, 64, 64)
    assert not head and meta == m and torch.equal(net(x)[0], net2(x)[0])
    with pytest.raises(FileExistsError):
        save(p, m, net, {})


def test_reject_object_array(tmp_path):
    p = tmp_path / "bad.npz"
    np.savez(p, header=np.array([{}], dtype=object))
    with pytest.raises(ValueError):
        load(p)
