"""Live mode: listen continuously and show confident digits while you type.

Uncertain keystrokes (below the minimum confidence) are not shown in the app –
they are only printed to the terminal the app was started from.
"""
from __future__ import annotations

from tkinter import messagebox

import customtkinter as ctk
import numpy as np
import soundfile as sf

from ... import config as C
from ...audio import MicStream, is_silent
from ...dataset import new_session_name
from ...model import Prediction
from .. import theme as T
from ..widgets import Card, Waveform, primary_button, secondary_button, styled_table
from .result_panel import ResultPanel

WINDOW = 10          # seconds of audio shown in the rolling waveform


def top3(pred: Prediction, labels: list[str]) -> str:
    top = np.argsort(pred.probs)[::-1][:3]
    return "    ".join(f"{labels[k]}  {pred.probs[k]:.0%}" for k in top)


class LiveView(ctk.CTkFrame):
    def __init__(self, master, page):
        super().__init__(master, fg_color="transparent")
        self.page, self.app = page, page.app
        self.mic: MicStream | None = None
        self.blocks: list[np.ndarray] = []
        self.audio = np.zeros(0, np.float32)
        self.results: list[Prediction] = []
        self.saved_path = None
        self._build()

    def _build(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        res = Card(self)
        res.grid(row=0, column=0, sticky="ew")
        r = res.body
        r.grid_columnconfigure(0, weight=1)
        bar = ctk.CTkFrame(r, fg_color="transparent")
        bar.grid(row=0, column=0, sticky="ew", pady=(0, 14))
        self.btn = primary_button(bar, "●  Start listening", self.toggle, color=T.RECORD,
                                  hover=T.RECORD_HOVER, width=190)
        self.btn.pack(side="left")
        self.edit_btn = secondary_button(bar, "Edit this recording  →", self.open_in_editor)
        self.state_lbl = ctk.CTkLabel(bar, text="", font=T.font(12), text_color=T.MUTED)
        self.state_lbl.pack(side="right")
        self.result = ResultPanel(r, self.render)
        self.result.grid(row=1, column=0, sticky="ew")

        wave = Card(self, "Last 10 seconds",
                    "Only confident keystrokes are shown. Uncertain ones are printed to the "
                    "terminal you started KeyTap from.")
        wave.grid(row=1, column=0, sticky="ew", pady=(12, 0))
        self.wave = Waveform(wave.body, height=130)
        self.wave.placeholder = "Press “Start listening” and type some digits"
        self.wave.pack(fill="x")

        table = Card(self, "Recognised keystrokes")
        table.grid(row=2, column=0, sticky="nsew", pady=(12, 0))
        frame, self.table = styled_table(table.body, [
            ("n", "#", 44, "center"), ("t", "Time", 80, "e"), ("d", "Digit", 70, "center"),
            ("c", "Confidence", 100, "e"), ("top", "Top 3 guesses", 300, "w")], height=5)
        frame.pack(fill="both", expand=True)

    # ------------------------------------------------------------ listening
    @property
    def busy(self) -> bool:
        return self.mic is not None

    def toggle(self):
        self.stop() if self.busy else self.start()

    def start(self):
        if self.app.predictor is None:
            return
        self.mic = self.page.open_mic()
        if self.mic is None:
            return
        self.blocks, self.audio, self.results = [], np.zeros(0, np.float32), []
        self.saved_path = None
        self.edit_btn.pack_forget()
        self.btn.configure(text="■  Stop", fg_color=T.SURFACE_3, hover_color=T.FAINT)
        self.state_lbl.configure(text="● listening", text_color=T.RECORD)
        self.app.set_busy(True)
        print("\n[KeyTap live] listening – uncertain keystrokes are listed here", flush=True)
        self.render()
        self._tick()

    def _tick(self):
        if not self.busy:
            return
        chunk = self.mic.read()
        if len(chunk):
            self.blocks.append(chunk)
            self.audio = np.concatenate(self.blocks)
            self._classify_new()
        if len(self.audio) > C.SAMPLE_RATE and is_silent(self.audio):
            self.state_lbl.configure(text="⚠ microphone delivers silence", text_color=T.WARN)
        self.after(200, self._tick)

    def stop(self):
        mic, self.mic = self.mic, None
        mic.stop()
        rest = mic.read()
        if len(rest):
            self.blocks.append(rest)
            self.audio = np.concatenate(self.blocks)
        self._classify_new(final=True)
        self.app.set_busy(False)
        self.btn.configure(text="●  Start listening", fg_color=T.RECORD,
                           hover_color=T.RECORD_HOVER)
        self.state_lbl.configure(text="", text_color=T.MUTED)
        print("[KeyTap live] stopped", flush=True)
        if is_silent(self.audio):
            messagebox.showwarning("No sound", C.MIC_SILENT_MESSAGE)
        if len(self.audio):
            C.TESTS_DIR.mkdir(parents=True, exist_ok=True)
            self.saved_path = C.TESTS_DIR / f"test_{new_session_name()}.wav"
            sf.write(self.saved_path, self.audio, C.SAMPLE_RATE)
            self.state_lbl.configure(text=f"saved as data/tests/{self.saved_path.name}")
            self.edit_btn.pack(side="left", padx=8)
        self.render()

    def open_in_editor(self):
        if len(self.audio):
            self.page.open_in_editor(self.audio, self.saved_path.name if self.saved_path
                                     else "live recording")

    # ------------------------------------------------------------- analysis
    def _classify_new(self, final: bool = False):
        """Classify keystrokes whose clip has been fully recorded."""
        sr = C.SAMPLE_RATE
        limit = len(self.audio) - (0 if final else int((C.CLIP_LEN - C.CLIP_PRE) * sr))
        known = np.array([r.position for r in self.results])
        new = [p for p in self.page.detect(self.audio) if p <= limit and
               (len(known) == 0 or np.min(np.abs(known - p)) > 0.05 * sr)]
        if not new:
            if not final:
                self.render()
            return
        preds = self.app.predictor.predict(self.audio, new)
        limit_conf = self.page.min_confidence()
        for p in preds:
            if p.confidence < limit_conf:
                print(f"[KeyTap live] {p.position / sr:7.2f} s   uncertain ({p.confidence:.0%})"
                      f"   guesses: {top3(p, self.app.predictor.labels)}", flush=True)
        self.results = sorted(self.results + preds, key=lambda r: r.position)
        self.render()

    def model_changed(self):
        self.btn.configure(state="normal" if self.app.predictor else "disabled")

    # -------------------------------------------------------------- display
    def render(self, *_):
        limit = self.page.min_confidence()
        shown = [r for r in self.results if r.confidence >= limit]
        status = self.result.show("".join(r.label for r in shown),
                                  "raise the minimum loudness or confidence")

        sr = C.SAMPLE_RATE
        offset = max(0, len(self.audio) - WINDOW * sr)
        markers = []
        for r, ok in zip(shown, status):
            if r.position >= offset:
                col = T.ACCENT if ok is None else (T.GOOD if ok else T.BAD)
                markers.append((r.position - offset, r.label, col, False))
        self.wave.set(self.audio[offset:], markers, min_span=WINDOW * sr)

        labels = self.app.predictor.labels if self.app.predictor else []
        self.table.delete(*self.table.get_children())
        for i, r in enumerate(shown):
            self.table.insert("", "end", values=(
                i + 1, f"{r.position / sr:.2f} s", r.label, f"{r.confidence:.0%}",
                top3(r, labels)), tags=("odd",) if i % 2 else ())
        if shown:
            self.table.see(self.table.get_children()[-1])
