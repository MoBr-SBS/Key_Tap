"""The neural network and a helper to run a trained model."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from . import audio as A


def _block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class KeystrokeCNN(nn.Module):
    """Small CNN (~72k parameters): log-mel spectrogram -> digit."""

    def __init__(self, n_classes: int = 10, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(_block(1, 16), _block(16, 32), _block(32, 64))
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):            # x: (batch, 1, mels, frames)
        return self.head(self.features(x))


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class Prediction:
    position: int            # sample index of the keystroke
    label: str
    confidence: float
    probs: np.ndarray


class Predictor:
    """Loads a trained model and classifies keystroke clips."""

    def __init__(self, path: Path):
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        cfg = ckpt.get("feature_config")
        if cfg and cfg != A.feature_config():
            raise ValueError("The model was trained with different audio settings.\n"
                             f"Model: {cfg}\nCurrent: {A.feature_config()}")
        self.path = Path(path)
        self.labels: list[str] = ckpt["labels"]
        self.meta: dict = ckpt.get("meta", {})
        self.val_acc: float | None = ckpt.get("val_acc")
        self.cross_acc: float | None = ckpt.get("cross_session_acc")
        self.model = KeystrokeCNN(len(self.labels))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

    @torch.no_grad()
    def predict_clips(self, clips: list[np.ndarray]) -> np.ndarray:
        """Class probabilities, shape (n_clips, n_classes)."""
        if not clips:
            return np.zeros((0, len(self.labels)), dtype=np.float32)
        x = torch.from_numpy(np.stack([A.log_mel(c) for c in clips])[:, None])
        return torch.softmax(self.model(x), dim=1).numpy()

    def predict(self, audio: np.ndarray, positions) -> list[Prediction]:
        positions = list(positions)
        probs = self.predict_clips([A.extract_clip(audio, p) for p in positions])
        out = []
        for pos, pr in zip(positions, probs):
            k = int(pr.argmax())
            out.append(Prediction(int(pos), self.labels[k], float(pr[k]), pr))
        return out
