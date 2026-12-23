"""Training sees only the tensors handed to fit(); inference has no labels."""

from copy import deepcopy
from dataclasses import dataclass
import json
from time import perf_counter

import numpy as np
import torch

from .model import DAE, Sphere, augment, image_tensor, losses, scores, spectrum


@dataclass(frozen=True)
class Settings:
    epochs: int = 100
    seed: int = 2805
    batch: int = 8
    extended: bool = True
    validation: str = "genuine"

    def __post_init__(self):
        if not (
            1 <= self.epochs <= 100
            and 1 <= self.batch <= 128
            and 0 <= self.seed < 2**32
        ):
            raise ValueError("Invalid training settings")
        if self.validation not in ("genuine", "balanced"):
            raise ValueError("Unknown validation scheme")


def configure(threads=2):
    if not 1 <= threads <= 8:
        raise ValueError("Используйте от 1 до 8 потоков")
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def batch_input(rows, kind):
    from vein_pad.data import stream_frames

    return torch.stack([image_tensor(x) for _, _, x, _ in stream_frames(rows, (kind,))])


def train_inputs(rows, kind, config):
    def group(part, label):
        return [s for s in rows if s.split == part and s.label == label]

    train = group("train", 1)
    valid = group("dev", 1)
    if (
        not train
        or not valid
        or {s.subject for s in train} & {s.subject for s in valid}
    ):
        raise ValueError("Требуются независимые подлинные train и dev")
    sets = [valid]
    if config.validation == "balanced":
        attacks = group("dev", 0)
        if not attacks:
            raise ValueError("Нет атак на dev для второго класса")
        sets.append(attacks)
    return (
        batch_input(train, kind),
        [batch_input(g, kind) for g in sets],
        [s.sample_id for s in train],
        [[s.sample_id for s in g] for g in sets],
    )


@torch.no_grad()
def val_loss(net, parts, sphere, batch):
    net.eval()
    totals = []
    for group in parts:
        total = 0.0
        for x in group.split(batch):
            y, z = net(x)
            loss, _ = losses(y, x, z, sphere)
            total += float(loss) * len(x)
        totals.append(total / len(group))
    return float(np.mean(totals))


class OfflineAdam:
    """CPU tensor operations only, no graph compiler. Coupled weight decay as in Adam."""

    def __init__(self, parameters, rate=1e-4, decay=1e-5):
        self.params = list(parameters)
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.rate = rate
        self.decay = decay
        self.step_number = 0

    @torch.no_grad()
    def step(self):
        self.step_number += 1
        t = self.step_number
        factor = -self.rate / (1 - 0.9**t)
        scale = (1 - 0.999**t) ** 0.5
        for p, m, v in zip(self.params, self.m, self.v):
            g = p.grad.add(p, alpha=self.decay)
            m.lerp_(g, 0.1)
            v.mul_(0.999).addcmul_(g, g, value=0.001)
            denom = v.sqrt().div_(scale).add_(1e-8)
            p.addcdiv_(m, denom, value=factor)


def fit(train, validation, settings):
    if not len(train) or not validation or any(not len(p) for p in validation):
        raise ValueError("Empty split")
    torch.manual_seed(settings.seed)
    gen = torch.Generator().manual_seed(settings.seed)
    net = DAE().to(memory_format=torch.channels_last)
    sphere = Sphere()
    opt = OfflineAdam(net.parameters())
    stale = 0
    history = []
    best_value = np.inf
    best_epoch = 0
    best_state = None
    for epoch in range(1, settings.epochs + 1):
        tic = perf_counter()
        net.train()
        train_stats = np.zeros(4)
        rate = opt.rate
        for ix in torch.randperm(len(train), generator=gen).split(settings.batch):
            inputs, target = augment(train[ix], gen, settings.extended)
            net.zero_grad(set_to_none=True)
            pred, latent = net(inputs)
            sphere.update(latent)
            loss, components = losses(pred, target, latent, sphere)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 5.0, error_if_nonfinite=True
            )
            opt.step()
            train_stats += np.array([loss.detach().item(), *components.tolist()]) * len(
                ix
            )
        total, recon, grad, svdd = (train_stats / len(train)).tolist()
        val = val_loss(net, validation, sphere, settings.batch)
        if not np.isfinite([total, val]).all():
            raise ValueError("Неконечные значения функции потерь")
        stale = 0 if val < best_value else stale + 1
        if stale >= 5:
            opt.rate *= 0.5
            stale = 0
        if val < best_value:
            best_epoch, best_value = epoch, val
            best_state = deepcopy(net.state_dict())
        history.append(
            dict(
                epoch=epoch,
                lr=rate,
                train_loss=total,
                reconstruction=recon,
                gradient=grad,
                svdd=svdd,
                validation=val,
                best_epoch=best_epoch,
                seconds=perf_counter() - tic,
            )
        )
        print(
            f"epoch {epoch:3}: train={total:.6f}  dev={val:.6f}  best={best_epoch}",
            flush=True,
        )
        if epoch - best_epoch >= 30:
            break
    net.load_state_dict(best_state)
    return net.eval(), history


@torch.inference_mode()
def measure(net, rows, kind, batch=8):
    net.eval()
    table = []
    for start in range(0, len(rows), batch):
        subset = rows[start : start + batch]
        x = batch_input(subset, kind)
        tic = perf_counter()
        result = scores(spectrum(x, net(x)[0]))
        ms = 1000 * (perf_counter() - tic) / len(subset)
        for j, s in enumerate(subset):
            table.append(
                dict(
                    sample_id=s.sample_id,
                    **{k: float(v[j]) for k, v in result.items()},
                    batch_ms_per_frame=ms,
                )
            )
    return table


def save_model(path, net, meta):
    arrays = {name: x.detach().cpu().numpy() for name, x in net.state_dict().items()}
    with path.open("xb") as f:
        np.savez(f, header=json.dumps(meta, allow_nan=False), **arrays)


def load_model(path):
    net = DAE().to(memory_format=torch.channels_last)
    with np.load(path, allow_pickle=False) as data:
        info = json.loads(data["header"].item())
        if (
            info["format"] != "asaari-1"
            or info["view"] not in ("full", "raw", "norm")
            or not np.isfinite(info["threshold"])
            or info["mode"] != "joint"
        ):
            raise ValueError("Неверные параметры детектора")
        wanted = net.state_dict()
        if set(data.files) != {"header", *wanted}:
            raise ValueError("Некорректный набор слоёв")
        params = {}
        for name, reference in wanted.items():
            a = data[name]
            if (
                a.shape != tuple(reference.shape)
                or a.dtype != reference.numpy().dtype
                or not np.isfinite(a).all()
            ):
                raise ValueError(f"Недопустимый параметр {name}")
            params[name] = torch.from_numpy(a)
    net.load_state_dict(params)
    return net.eval(), info


@torch.inference_mode()
def predict(net, info, paths):
    from vein_pad.features import read_frame

    if not paths:
        raise ValueError("Нужны кадры одного предъявления")
    values = []
    for path in paths:
        x = image_tensor(read_frame(path))[None]
        values.append(float(scores(spectrum(x, net(x)[0]))["joint"].item()))
    score = float(np.mean(values))
    return dict(
        view=info["view"],
        frames=len(paths),
        score=score,
        threshold=info["threshold"],
        accepted=bool(score >= info["threshold"]),
    )
