"""Training and honest evaluation.

`run_training()` reports its progress through a callback, so the same code
drives both the GUI (Train page) and the command line (`python -m keytap train`).

Two accuracy numbers are produced:
- validation accuracy: random clips from the same sessions as the training
  data – usually too optimistic, because neighbouring clips sound alike;
- cross-session accuracy (honest): for every recording session a model is
  trained on all OTHER sessions and tested on this one.
"""
from __future__ import annotations

import random
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from . import audio as A
from . import config as C
from .dataset import load_clips
from .model import KeystrokeCNN, pick_device

Emit = Callable[[str, object], None]


class TrainingCancelled(Exception):
    pass


@dataclass
class TrainConfig:
    epochs: int = C.DEFAULT_EPOCHS
    batch: int = C.DEFAULT_BATCH
    lr: float = C.DEFAULT_LR
    val_fraction: float = C.DEFAULT_VAL_FRACTION
    cross_session: bool = True
    seed: int = 42
    cpu: bool = False
    clips_dir: Path = C.CLIPS_DIR
    out: Path = C.MODEL_PATH


@dataclass
class TrainResult:
    labels: list
    counts: dict
    sessions: list
    val_acc: float
    val_confusion: list
    history: dict
    cross_acc: float | None = None
    cross_per_session: dict = field(default_factory=dict)
    cross_confusion: list | None = None
    confidence_table: list = field(default_factory=list)   # (level, shown, correct)
    trained_at: str = ""
    model_path: str = ""

    def to_meta(self) -> dict:
        return dict(self.__dict__)


# ------------------------------------------------------------------ data
class ClipDataset(Dataset):
    def __init__(self, clips, ys, augment: bool):
        self.clips, self.ys, self.augment = clips, ys, augment

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, i):
        x = augment_wave(self.clips[i]) if self.augment else self.clips[i]
        spec = A.log_mel(x)
        if self.augment:
            spec = spec_augment(spec)
        return torch.from_numpy(spec[None]), int(self.ys[i])


def augment_wave(x: np.ndarray) -> np.ndarray:
    """Small time shifts and background noise make the model more robust."""
    sr = C.SAMPLE_RATE
    shift = random.randint(-int(0.012 * sr), int(0.012 * sr))
    y = np.zeros_like(x)
    if shift >= 0:
        y[shift:] = x[:len(x) - shift]
    else:
        y[:shift] = x[-shift:]
    if random.random() < 0.7:
        snr_db = random.uniform(15, 40)
        power = np.mean(y ** 2) + 1e-12
        y = y + np.random.randn(len(y)).astype(np.float32) * np.sqrt(power / 10 ** (snr_db / 10))
    return y.astype(np.float32)


def spec_augment(s: np.ndarray) -> np.ndarray:
    """Randomly blank out a few frequency bands / time steps."""
    s = s.copy()
    if random.random() < 0.5:
        w = random.randint(1, 8)
        f0 = random.randint(0, s.shape[0] - w)
        s[f0:f0 + w] = s.min()
    if random.random() < 0.5:
        w = random.randint(1, 10)
        t0 = random.randint(0, s.shape[1] - w)
        s[:, t0:t0 + w] = s.min()
    return s


def stratified_split(ys: np.ndarray, val_fraction: float, seed: int):
    rng = np.random.default_rng(seed)
    train, val = [], []
    for c in np.unique(ys):
        idx = rng.permutation(np.flatnonzero(ys == c))
        n_val = max(1, int(round(len(idx) * val_fraction))) if len(idx) > 1 else 0
        val += list(idx[:n_val])
        train += list(idx[n_val:])
    return np.array(train), np.array(val)


def _seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# -------------------------------------------------------------- training
def confusion(true: np.ndarray, pred: np.ndarray, n: int) -> np.ndarray:
    m = np.zeros((n, n), dtype=int)
    for t, p in zip(true, pred):
        m[t, p] += 1
    return m


@torch.no_grad()
def predict_probs(model, clips, device) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(clips), 128):
        x = torch.from_numpy(np.stack([A.log_mel(c) for c in clips[i:i + 128]])[:, None])
        out.append(torch.softmax(model(x.to(device)), dim=1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0))


def fit(train_clips, train_ys, n_classes: int, cfg: TrainConfig, device,
        val_clips=None, val_ys=None, on_epoch: Callable | None = None,
        stop: threading.Event | None = None):
    """Train one model. Returns (model, history, best_state, best_acc, best_confusion)."""
    train_dl = DataLoader(ClipDataset(train_clips, train_ys, augment=True),
                          batch_size=cfg.batch, shuffle=True,
                          drop_last=len(train_clips) > cfg.batch)
    has_val = val_clips is not None and len(val_clips) > 0
    model = KeystrokeCNN(n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg.lr, total_steps=cfg.epochs * max(1, len(train_dl)))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

    history = {"train_loss": [], "train_acc": [], "val_acc": []}
    best_state, best_acc, best_loss, best_conf = None, -1.0, float("inf"), None
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total, correct, loss_sum = 0, 0, 0.0
        for x, y in train_dl:
            if stop is not None and stop.is_set():
                raise TrainingCancelled()
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            total += len(y)
        history["train_loss"].append(loss_sum / total)
        history["train_acc"].append(correct / total)

        if has_val:
            probs = predict_probs(model, val_clips, device)
            pred = probs.argmax(1)
            acc = float(np.mean(pred == val_ys))
            val_loss = float(-np.mean(np.log(probs[np.arange(len(val_ys)), val_ys] + 1e-9)))
            history["val_acc"].append(acc)
            if acc > best_acc or (acc == best_acc and val_loss < best_loss):
                best_acc, best_loss = acc, val_loss
                best_conf = confusion(val_ys, pred, n_classes)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if on_epoch:
            on_epoch(epoch, history)
    return model, history, best_state, best_acc, best_conf


# ----------------------------------------------------------------- run
def run_training(cfg: TrainConfig, emit: Emit, stop: threading.Event | None = None) -> TrainResult:
    """Full pipeline: (optional) cross-session test, then the final model."""
    _seed(cfg.seed)
    labels, clips, ys, sessions = load_clips(cfg.clips_dir)
    counts = {l: int((ys == i).sum()) for i, l in enumerate(labels)}
    names = sorted(set(sessions))
    device = torch.device("cpu") if cfg.cpu else pick_device()
    emit("log", f"{len(clips)} clips from {len(names)} session(s) · device: {device}")
    if min(counts.values()) < 10:
        emit("log", "⚠ Fewer than 10 clips for some digits – aim for 50+ per digit.")

    do_cross = cfg.cross_session and len(names) >= 2
    if cfg.cross_session and not do_cross:
        emit("log", "Cross-session test needs at least 2 recording sessions – skipped.")
    stages = (len(names) if do_cross else 0) + 1
    stage = 0

    def epoch_cb(name):
        def cb(epoch, h):
            emit("epoch", dict(stage=stage, stages=stages, name=name, epoch=epoch,
                               epochs=cfg.epochs, train_acc=h["train_acc"][-1],
                               val_acc=h["val_acc"][-1] if h["val_acc"] else None,
                               train_loss=h["train_loss"][-1]))
        return cb

    # ---- honest test: leave one session out
    cross_acc, per_session, cross_conf, conf_table = None, {}, None, []
    if do_cross:
        all_true, all_probs = [], []
        for s in names:
            stage += 1
            test = np.flatnonzero(sessions == s)
            train = np.flatnonzero(sessions != s)
            if len(set(ys[train])) < len(labels):
                emit("log", f"Session {s} skipped – without it some digits have no training data.")
                continue
            name = f"Cross-session test {stage}/{len(names)}"
            emit("stage", dict(stage=stage, stages=stages, name=name,
                               detail=f"testing on session {s}"))
            model, *_ = fit([clips[i] for i in train], ys[train], len(labels), cfg, device,
                            on_epoch=epoch_cb(name), stop=stop)
            probs = predict_probs(model, [clips[i] for i in test], device)
            acc = float(np.mean(probs.argmax(1) == ys[test]))
            per_session[s] = acc
            emit("log", f"Session {s}: {acc:.1%} correct ({len(test)} clips, never seen in training)")
            all_true.append(ys[test])
            all_probs.append(probs)
        if all_true:
            true, probs = np.concatenate(all_true), np.concatenate(all_probs)
            pred, top = probs.argmax(1), probs.max(1)
            cross_acc = float(np.mean(pred == true))
            cross_conf = confusion(true, pred, len(labels)).tolist()
            for level in C.CONFIDENCE_LEVELS:
                keep = top >= level
                conf_table.append((level, float(keep.mean()),
                                   float(np.mean(pred[keep] == true[keep])) if keep.any() else None))
            emit("log", f"Honest accuracy on unseen sessions: {cross_acc:.1%}")

    # ---- final model on all data
    _seed(cfg.seed)
    stage += 1
    tr, va = stratified_split(ys, cfg.val_fraction, cfg.seed)
    name = "Final model"
    emit("stage", dict(stage=stage, stages=stages, name=name,
                       detail=f"{len(tr)} training / {len(va)} validation clips"))
    _, history, best_state, best_acc, best_conf = fit(
        [clips[i] for i in tr], ys[tr], len(labels), cfg, device,
        val_clips=[clips[i] for i in va], val_ys=ys[va], on_epoch=epoch_cb(name), stop=stop)

    result = TrainResult(
        labels=labels, counts=counts, sessions=names, val_acc=float(best_acc),
        val_confusion=best_conf.tolist(), history=history, cross_acc=cross_acc,
        cross_per_session=per_session, cross_confusion=cross_conf,
        confidence_table=conf_table, trained_at=datetime.now().isoformat(timespec="seconds"),
        model_path=str(cfg.out))
    cfg.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": best_state,
        "labels": labels,
        "feature_config": A.feature_config(),
        "val_acc": float(best_acc),
        "cross_session_acc": cross_acc,
        "meta": result.to_meta(),
    }, cfg.out)
    emit("log", f"Validation accuracy: {best_acc:.1%} (same sessions – optimistic)")
    emit("log", f"Model saved: {cfg.out}")
    return result


def load_result(path: Path = C.MODEL_PATH) -> TrainResult | None:
    """Read the stored training report of a model (None for old models)."""
    if not Path(path).exists():
        return None
    meta = torch.load(str(path), map_location="cpu", weights_only=False).get("meta")
    if not meta:
        return None
    return TrainResult(**meta)
