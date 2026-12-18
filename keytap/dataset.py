"""Dataset handling: pair key presses with sounds, cut clips, manage sessions.

Folder layout
    data/raw/<session>.wav          full recording of one session
    data/raw/<session>_keys.csv     key log (label + time of every key press)
    data/clips/<digit>/<session>_<nr>.wav   0.3 s training clips
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf

from . import audio as A
from . import config as C


# ------------------------------------------------------------- matching
def estimate_offset(event_samples: np.ndarray, onsets: np.ndarray, sr: int = C.SAMPLE_RATE,
                    lo: float = -0.1, hi: float = 0.6) -> float:
    """Typical delay (in samples) between a key event and its sound.

    Every key-to-sound distance in [lo, hi] s goes into a 10 ms histogram. A
    keystroke usually makes several sounds (press, release, echo) and the press
    comes first, so the earliest peak that is at least half as high as the
    highest one is used.
    """
    if len(onsets) == 0 or len(event_samples) == 0:
        return 0.0
    diffs = np.concatenate([d[(d >= lo * sr) & (d <= hi * sr)]
                            for d in (onsets - e for e in event_samples)]) / sr
    if len(diffs) == 0:
        return 0.0
    edges = np.arange(lo, hi + 0.01, 0.01)
    hist, _ = np.histogram(diffs, bins=edges)
    smooth = np.convolve(hist, [1, 2, 1], mode="same")
    first = int(np.flatnonzero(smooth >= 0.5 * smooth.max())[0])
    while first + 1 < len(smooth) and smooth[first + 1] >= smooth[first]:
        first += 1
    center = (edges[first] + edges[first + 1]) / 2
    near = diffs[np.abs(diffs - center) <= 0.03]
    return float(np.median(near) if len(near) else center) * sr


def match_events(event_samples, onsets: np.ndarray, sr: int = C.SAMPLE_RATE,
                 max_dist: float = C.MATCH_MAX_DIST):
    """Pair every key press with the closest sound around (press + delay).

    Returns (onset index per key press or -1, delay in seconds). Each sound is
    used at most once.
    """
    event_samples = np.asarray(event_samples, dtype=float)
    if len(onsets) == 0 or len(event_samples) == 0:
        return [-1] * len(event_samples), 0.0
    offset = estimate_offset(event_samples, onsets, sr)
    result, used = [], set()
    for t in event_samples + offset:
        d = np.abs(onsets - t)
        pick = -1
        for j in np.argsort(d):
            if d[j] > max_dist * sr:
                break
            if int(j) not in used:
                pick = int(j)
                used.add(pick)
                break
        result.append(pick)
    return result, offset / sr


# -------------------------------------------------------------- cutting
@dataclass
class CutResult:
    session: str
    duration: float
    keys: int
    sounds: int
    saved: int
    unmatched: int
    overlapping: int
    ignored: int
    delay_ms: float
    rows: list = field(default_factory=list, repr=False)

    def summary(self) -> list[str]:
        lines = [f"{self.session}: {self.duration:.1f} s, {self.keys} key presses, "
                 f"{self.sounds} sounds detected",
                 f"→ {self.saved} clips saved · {self.unmatched} without matching sound · "
                 f"{self.overlapping} overlapping · {self.ignored} other sounds ignored · "
                 f"key→sound delay {self.delay_ms:+.0f} ms"]
        if self.keys and self.unmatched > 0.3 * self.keys:
            lines.append("⚠ Many keys without a sound: does the level meter move when you type? "
                         "Move the microphone closer or lower the minimum loudness.")
        if self.keys and self.overlapping > 0.3 * self.keys:
            lines.append("⚠ Many overlapping keystrokes: type slower (≥ 0.4 s between keys).")
        return lines


def cut_session(audio: np.ndarray, event_samples, event_labels, session: str,
                sensitivity_db: float = C.DEFAULT_SENSITIVITY_DB,
                min_peak_db: float = C.DEFAULT_MIN_PEAK_DB,
                drop_overlapping: bool = True,
                clips_dir: Path = C.CLIPS_DIR, sr: int = C.SAMPLE_RATE) -> CutResult:
    """Detect keystrokes, pair them with the key log and save one clip per key.

    Existing clips of the same session are replaced, so a session can be
    re-cut any number of times.
    """
    event_samples = np.asarray(event_samples, dtype=float)
    onsets = A.detect_keystrokes(audio, sr, sensitivity_db, min_peak_db)
    match, offset = match_events(event_samples, onsets, sr)

    for old in clips_dir.glob(f"*/{session}_*.wav"):
        old.unlink()

    # where each key's sound is (matched, or estimated from the delay)
    key_pos = np.array([onsets[j] if j >= 0 else e + offset * sr
                        for j, e in zip(match, event_samples)], dtype=float)
    clip_n = int(C.CLIP_LEN * sr)
    saved = unmatched = overlapping = 0
    rows = []
    for k, (j, label) in enumerate(zip(match, event_labels)):
        pos = int(onsets[j]) if j >= 0 else -1
        rows.append([k, label, round(event_samples[k] / sr, 4),
                     round(pos / sr, 4) if pos >= 0 else ""])
        if j < 0:
            unmatched += 1
            continue
        # only OTHER keys count as overlap, not the release of the same key
        if drop_overlapping and np.any(np.abs(np.delete(key_pos, k) - pos) < clip_n):
            overlapping += 1
            continue
        out = clips_dir / label
        out.mkdir(parents=True, exist_ok=True)
        sf.write(out / f"{session}_{k:04d}.wav", A.extract_clip(audio, pos, sr), sr)
        saved += 1

    return CutResult(session=session, duration=len(audio) / sr, keys=len(event_samples),
                     sounds=len(onsets), saved=saved, unmatched=unmatched,
                     overlapping=overlapping,
                     ignored=max(0, len(onsets) - (len(match) - unmatched)),
                     delay_ms=offset * 1000, rows=rows)


# ------------------------------------------------------------- sessions
def new_session_name() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _keys_path(session: str) -> Path:
    return C.RAW_DIR / f"{session}_keys.csv"


def write_key_log(session: str, rows) -> None:
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    with open(_keys_path(session), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "label", "key_time_s", "matched_onset_s"])
        w.writerows(rows)


def read_key_log(session: str) -> tuple[np.ndarray, list[str]]:
    """Returns (key press positions in samples, labels)."""
    with open(_keys_path(session), newline="") as f:
        rows = list(csv.DictReader(f))
    return (np.array([float(r["key_time_s"]) * C.SAMPLE_RATE for r in rows]),
            [r["label"] for r in rows])


def save_session(audio: np.ndarray, event_samples, event_labels, **cut_kwargs) -> CutResult:
    """Store a fresh recording in data/raw and cut it into clips."""
    session = new_session_name()
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    sf.write(C.RAW_DIR / f"{session}.wav", audio, C.SAMPLE_RATE)
    result = cut_session(audio, event_samples, event_labels, session, **cut_kwargs)
    write_key_log(session, result.rows)
    return result


def recut_session(session: str, **cut_kwargs) -> CutResult:
    audio = A.load_audio(C.RAW_DIR / f"{session}.wav")
    events, labels = read_key_log(session)
    result = cut_session(audio, events, labels, session, **cut_kwargs)
    write_key_log(session, result.rows)
    return result


@dataclass
class SessionInfo:
    name: str
    started: datetime | None
    duration: float
    keys: int
    clips: int


def list_sessions() -> list[SessionInfo]:
    out = []
    for wav in sorted(C.RAW_DIR.glob("*.wav")):
        name = wav.stem
        if not _keys_path(name).exists():
            continue
        try:
            started = datetime.strptime(name, "%Y%m%d_%H%M%S")
        except ValueError:
            started = None
        with open(_keys_path(name), newline="") as f:
            keys = max(0, sum(1 for _ in f) - 1)
        out.append(SessionInfo(name=name, started=started, duration=sf.info(str(wav)).duration,
                               keys=keys, clips=len(list(C.CLIPS_DIR.glob(f"*/{name}_*.wav")))))
    return out


def clip_counts(clips_dir: Path = C.CLIPS_DIR) -> dict[str, int]:
    return {d: len(list((clips_dir / d).glob("*.wav"))) if (clips_dir / d).exists() else 0
            for d in C.LABELS}


def load_clips(clips_dir: Path = C.CLIPS_DIR):
    """Load all clips. Returns (labels, clips, label indices, session names)."""
    labels = sorted(p.name for p in clips_dir.iterdir()
                    if p.is_dir() and any(p.glob("*.wav"))) if clips_dir.exists() else []
    if len(labels) < 2:
        raise ValueError(f"Not enough data in {clips_dir} – record some sessions first.")
    n_clip = int(round(C.CLIP_LEN * C.SAMPLE_RATE))
    clips, ys, sessions = [], [], []
    for y, label in enumerate(labels):
        for f in sorted((clips_dir / label).glob("*.wav")):
            audio, sr = sf.read(f, dtype="float32")
            if sr != C.SAMPLE_RATE:
                raise ValueError(f"{f}: sample rate {sr} instead of {C.SAMPLE_RATE}")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            clips.append(np.pad(audio, (0, max(0, n_clip - len(audio))))[:n_clip])
            ys.append(y)
            sessions.append(f.stem.rsplit("_", 1)[0])   # <session>_<nr>.wav
    return labels, clips, np.array(ys), np.array(sessions)
