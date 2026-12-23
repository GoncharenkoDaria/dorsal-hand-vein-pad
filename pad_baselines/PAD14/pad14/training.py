"""Train only on train, choose epoch on dev, score test after threshold selection."""

from copy import deepcopy
from time import perf_counter
import numpy as np
import torch
import torch.nn.functional as F
from .dataset import check_splits
from .nets import FPNet
from .preprocessing import tensor
from .classifiers import train_head, linear
from asaari.engine import OfflineAdam
from vein_pad.features import read_frame


def encoder(item):
    if item == 7:
        return FPNet()
    if item == 8:
        from .alex import AlexPAD

        return AlexPAD()
    if item == 11:
        from .dsc import DSC

        return DSC()
    raise ValueError("Неизвестная архитектура")


def images(rows, view, item):
    return torch.stack(
        [
            tensor(read_frame(r.full if view == "full" else r.cropped), item)
            for r in rows
        ]
    )


def vectors(model, x, batch):
    model.eval()
    with torch.inference_mode():
        return np.concatenate([model(p)[1].numpy() for p in x.split(batch)]).astype(
            np.float64
        )


def classify(model, item, x, state, batch):
    model.eval()
    if item == 7:
        with torch.inference_mode():
            return np.concatenate(
                [
                    model(part)[0].softmax(-1)[:, :, 1].mean(1).numpy()
                    for part in x.split(batch)
                ]
            ).astype(np.float64)
    return linear(vectors(model, x, batch), state)


def loss(logits, y):
    if logits.ndim == 3:
        y = y[:, None].expand(-1, logits.shape[1]).reshape(-1)
        logits = logits.flatten(0, 1)
    return F.cross_entropy(logits, y)


def augment(x, item):
    if item == 7:
        return x
    # Fresh training perturbations for each image, no test or validation transforms.
    b, _, h, w = x.shape
    scale = 2 if item == 8 else 3
    ext = F.pad(x, (scale,) * 4, mode="reflect")
    offset = torch.randint(2 * scale + 1, (b, 2))
    out = torch.stack(
        [r[:, i : i + h, j : j + w] for r, (i, j) in zip(ext, offset.tolist())]
    )
    if item == 11:
        c = torch.rand(b, 1, 1, 1) * 0.12 + 0.94
        out = (out * c + torch.randn_like(out) * 0.015).clamp(-1, 1)
    return out


def train(item, train_rows, dev_rows, view, epochs, seed, batch):
    check_splits(train_rows, dev_rows)
    if not (1 <= epochs <= 100 and 1 <= batch <= 64 and 0 <= seed < 2**31):
        raise ValueError("Настройки вне диапазона")
    torch.manual_seed(seed)
    x = images(train_rows, view, item)
    y = torch.tensor([r.label for r in train_rows])
    dx = images(dev_rows, view, item)
    dy = torch.tensor([r.label for r in dev_rows])
    return train_tensors(item, x, y, dx, dy, dev_rows, view, epochs, seed, batch)


def train_tensors(item, x, y, dx, dy, dev_rows, view, epochs, seed, batch):
    if (
        len(x) != len(y)
        or len(dx) != len(dy)
        or len(dy) != len(dev_rows)
        or any(r.split != "dev" or r.label != int(l) for r, l in zip(dev_rows, dy))
    ):
        raise ValueError("Разные входы и метки")
    torch.manual_seed(seed)
    model = encoder(item)
    opt = OfflineAdam(
        model.parameters(), rate={7: 1e-3, 8: 2e-4, 11: 1e-3}[item], decay=1e-5
    )
    best = np.inf
    history = []
    for ep in range(1, epochs + 1):
        tic = perf_counter()
        model.train()
        tot = 0.0
        for ix in torch.randperm(len(x)).split(batch):
            model.zero_grad(set_to_none=True)
            out, _ = model(augment(x[ix], item))
            v = loss(out, y[ix])
            v.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 5.0, error_if_nonfinite=True
            )
            opt.step()
            tot += v.item() * len(ix)
        model.eval()
        with torch.inference_mode():
            val = sum(
                loss(model(u)[0], v).item() * len(u)
                for u, v in zip(dx.split(batch), dy.split(batch))
            ) / len(dx)
        if not np.isfinite([tot, val]).all():
            raise ValueError("Нечисловые потери")
        if val < best:
            chosen = ep
            best = val
            saved = deepcopy(model.state_dict())
        history.append(
            dict(
                epoch=ep,
                train_loss=tot / len(x),
                dev_loss=val,
                best_epoch=chosen,
                seconds=perf_counter() - tic,
            )
        )
        print(
            f"#{item} {view} {ep}/{epochs} train={tot / len(x):.6f} dev={val:.6f}",
            flush=True,
        )
    model.load_state_dict(saved)
    model.eval()
    del opt, saved
    if item == 7:
        head, options = {}, []
    else:
        head, options = train_head(
            item,
            vectors(model, x, batch),
            y.numpy(),
            dev_rows,
            vectors(model, dx, batch),
        )
    return model, head, history, options


def unpack(item, arrays):
    model = encoder(item)
    expected = model.state_dict()
    if set(expected) != set(arrays):
        raise ValueError("Неполная сеть")
    for k, v in expected.items():
        a = arrays[k]
        if a.shape != tuple(v.shape) or a.dtype != v.numpy().dtype:
            raise ValueError("Неверная размерность или тип параметра")
    model.load_state_dict({k: torch.from_numpy(a) for k, a in arrays.items()})
    return model.eval()
