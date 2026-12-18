"""Compare what was typed with what the model heard."""
from __future__ import annotations

import difflib
from dataclasses import dataclass

UNSURE = "?"


@dataclass
class Comparison:
    segments: list[tuple[str, str]]   # (text, kind) kind: ok | wrong | unsure | missed
    status: list[bool | None]         # per predicted character: correct?
    correct: int
    expected_len: int
    predicted_len: int

    @property
    def accuracy(self) -> float:
        return self.correct / self.expected_len if self.expected_len else 0.0


def compare(expected: str, predicted: str) -> Comparison:
    """Align both sequences (so one extra or missing keystroke does not shift
    everything after it) and mark every character."""
    sm = difflib.SequenceMatcher(None, expected, predicted, autojunk=False)
    segments: list[tuple[str, str]] = []
    status: list[bool | None] = [None] * len(predicted)
    correct = 0
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            segments.append((predicted[j1:j2], "ok"))
            correct += i2 - i1
        elif op in ("replace", "insert"):
            for ch in predicted[j1:j2]:
                segments.append((ch, "unsure" if ch == UNSURE else "wrong"))
        if op == "delete":
            segments.append((expected[i1:i2], "missed"))
        elif op == "replace" and i2 - i1 > j2 - j1:
            segments.append((expected[i1 + (j2 - j1):i2], "missed"))
        for j in range(j1, j2):
            status[j] = op == "equal"
    return Comparison(segments, status, correct, len(expected), len(predicted))
