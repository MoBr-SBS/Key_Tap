"""Audio processing: microphone input, keystroke detection and features."""
from __future__ import annotations

import queue
import time

import numpy as np
import sounddevice as sd

from . import config as C


# ---------------------------------------------------------------- devices
def input_devices() -> list[tuple[int, str]]:
    """All devices that can record, as (device index, name)."""
    return [(i, d["name"]) for i, d in enumerate(sd.query_devices())
            if d["max_input_channels"] > 0]


def default_input_device() -> int | None:
    try:
        idx = sd.default.device[0]
        return idx if idx is not None and idx >= 0 else None
    except (TypeError, IndexError):
        return None


class MicStream:
    """Records mono audio from a microphone in the background.

    Also keeps track of timing so a key press (time.monotonic()) can be
    converted into a sample position of the recording.
    """

    def __init__(self, device: int, blocksize: int = 256):
        self.device = device
        self.blocksize = blocksize
        self._q: queue.Queue = queue.Queue()
        self._stream: sd.InputStream | None = None
        self.frames_total = 0
        self.last_block_time = 0.0
        self.latency = 0.0
        self.level_db = -120.0

    def _callback(self, indata, frames, time_info, status):
        mono = indata[:, 0].copy()
        self._q.put(mono)
        self.frames_total += frames
        self.last_block_time = time.monotonic()
        rms = float(np.sqrt(np.mean(mono ** 2))) + 1e-12
        self.level_db = 20.0 * np.log10(rms)

    def start(self):
        self.last_block_time = time.monotonic()
        self._stream = sd.InputStream(device=self.device, channels=1,
                                      samplerate=C.SAMPLE_RATE, dtype="float32",
                                      blocksize=self.blocksize, callback=self._callback)
        self._stream.start()
        self.latency = float(self._stream.latency)

    def stop(self):
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    @property
    def active(self) -> bool:
        return self._stream is not None

    def read(self) -> np.ndarray:
        """All audio that arrived since the last call."""
        blocks = []
        while not self._q.empty():
            blocks.append(self._q.get_nowait())
        return np.concatenate(blocks) if blocks else np.zeros(0, np.float32)

    def sample_position(self, t: float) -> float:
        """Convert a time.monotonic() timestamp into a sample index.

        The last block ended at frames_total and arrived at last_block_time; the
        sound it contains reached the microphone `latency` seconds earlier.
        Remaining delays are found automatically when matching (see dataset.py).
        """
        return self.frames_total + (t - self.last_block_time - self.latency) * C.SAMPLE_RATE


# ---------------------------------------------------------- detection
def energy_envelope(audio: np.ndarray, sr: int = C.SAMPLE_RATE):
    """Short-time energy in dBFS. Returns (db, frame centre in samples)."""
    audio = np.asarray(audio, dtype=np.float64).reshape(-1)
    win = max(1, int(C.ENV_WIN * sr))
    hop = max(1, int(C.ENV_HOP * sr))
    if len(audio) < win:
        return np.zeros(0), np.zeros(0, dtype=int)
    cs = np.concatenate([[0.0], np.cumsum(audio ** 2)])
    starts = np.arange(0, len(audio) - win + 1, hop)
    energy = (cs[starts + win] - cs[starts]) / win
    return 10.0 * np.log10(energy + 1e-12), starts + win // 2


def detect_keystrokes(audio: np.ndarray, sr: int = C.SAMPLE_RATE,
                      sensitivity_db: float = C.DEFAULT_SENSITIVITY_DB,
                      min_peak_db: float = C.DEFAULT_MIN_PEAK_DB,
                      min_gap: float = C.DEFAULT_MIN_GAP) -> np.ndarray:
    """Find keystrokes and return their sample positions (the attack peak).

    1. Trigger when the energy rises `sensitivity_db` above the noise floor.
    2. Keep it only if it reaches `min_peak_db` above the floor within
       PEAK_CHECK_WIN – quieter sounds are rustling, the desk or echoes.
    3. Ignore new triggers for `min_gap` seconds (the key release sound).
    """
    db, centers = energy_envelope(audio, sr)
    if len(db) == 0:
        return np.zeros(0, dtype=int)
    floor = np.percentile(db, 20)
    threshold = max(floor + sensitivity_db, C.ABS_MIN_THRESHOLD_DB)
    above = db > threshold
    crossings = np.flatnonzero(above[1:] & ~above[:-1]) + 1
    if above[0]:
        crossings = np.concatenate([[0], crossings])

    gap = int(min_gap / C.ENV_HOP)
    refine = int(0.015 / C.ENV_HOP) + 1
    check = int(C.PEAK_CHECK_WIN / C.ENV_HOP) + 1
    onsets, last = [], -10 ** 9
    for c in crossings:
        if c - last < gap:
            continue
        if db[c:c + check].max() < floor + min_peak_db:
            continue
        p = c + int(np.argmax(db[c:min(len(db), c + refine)]))
        onsets.append(int(centers[p]))
        last = c
    return np.asarray(onsets, dtype=int)


def extract_clip(audio: np.ndarray, center: int, sr: int = C.SAMPLE_RATE) -> np.ndarray:
    """Cut a fixed-length clip around a keystroke (zero-padded at the edges)."""
    n = int(round(C.CLIP_LEN * sr))
    start = int(center) - int(round(C.CLIP_PRE * sr))
    out = np.zeros(n, dtype=np.float32)
    a, b = max(0, start), min(len(audio), start + n)
    if b > a:
        out[a - start:b - start] = audio[a:b]
    return out


def is_silent(audio: np.ndarray) -> bool:
    return len(audio) > 0 and not np.any(audio)


# ------------------------------------------------------------- features
_MEL_CACHE: dict = {}


def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m) / 2595.0) - 1.0)


def mel_filterbank(sr: int = C.SAMPLE_RATE) -> np.ndarray:
    key = (sr, C.N_FFT, C.N_MELS, C.FMIN)
    if key not in _MEL_CACHE:
        hz = _mel_to_hz(np.linspace(_hz_to_mel(C.FMIN), _hz_to_mel(sr / 2), C.N_MELS + 2))
        bins = np.fft.rfftfreq(C.N_FFT, 1.0 / sr)
        fb = np.zeros((C.N_MELS, len(bins)), dtype=np.float32)
        for i in range(C.N_MELS):
            lo, mid, hi = hz[i], hz[i + 1], hz[i + 2]
            fb[i] = np.maximum(0, np.minimum((bins - lo) / (mid - lo), (hi - bins) / (hi - mid)))
        _MEL_CACHE[key] = fb
    return _MEL_CACHE[key]


def log_mel(clip: np.ndarray, sr: int = C.SAMPLE_RATE) -> np.ndarray:
    """Log-mel spectrogram (N_MELS x frames), scaled to roughly [-1, 1].

    Normalised to its loudest bin, so the distance to the microphone
    (overall volume) does not matter.
    """
    x = np.pad(np.asarray(clip, dtype=np.float32), (C.N_FFT // 2, C.N_FFT // 2))
    n_frames = 1 + (len(x) - C.N_FFT) // C.HOP
    idx = np.arange(C.N_FFT)[None, :] + C.HOP * np.arange(n_frames)[:, None]
    frames = x[idx] * np.hanning(C.N_FFT).astype(np.float32)
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    db = 10.0 * np.log10(mel_filterbank(sr) @ power.T + 1e-10)
    db = np.maximum(db - db.max(), -80.0)
    return ((db + 40.0) / 40.0).astype(np.float32)


def feature_config() -> dict:
    """Stored with the model so a mismatch can be detected when loading."""
    return dict(sample_rate=C.SAMPLE_RATE, clip_pre=C.CLIP_PRE, clip_len=C.CLIP_LEN,
                n_fft=C.N_FFT, hop=C.HOP, n_mels=C.N_MELS, fmin=C.FMIN)


def load_audio(path) -> np.ndarray:
    """Load a WAV file as mono float32 at SAMPLE_RATE."""
    import soundfile as sf
    audio, sr = sf.read(str(path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != C.SAMPLE_RATE:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(sr, C.SAMPLE_RATE)
        audio = resample_poly(audio, C.SAMPLE_RATE // g, sr // g).astype(np.float32)
    return audio
