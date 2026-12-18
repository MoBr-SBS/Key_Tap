"""Record page: capture typing sounds + key log and cut them into clips."""
from __future__ import annotations

import random
import time
from tkinter import messagebox

import customtkinter as ctk
import numpy as np

from .. import config as C
from .. import dataset as D
from ..audio import MicStream, is_silent
from . import theme as T
from .widgets import (Card, DigitBars, LabeledSlider, LevelMeter, LogBox, page_header,
                      primary_button, switch)

KEYPAD = {f"KP_{d}": str(d) for d in range(10)}


class RecordPage(ctk.CTkFrame):
    title = "Record"
    icon = "●"

    def __init__(self, master, app):
        super().__init__(master, fg_color="transparent")
        self.app = app
        self.mic: MicStream | None = None
        self.blocks: list[np.ndarray] = []
        self.events: list[tuple[float, str]] = []      # (sample position, digit)
        self.pressed: set[str] = set()
        self.started = 0.0
        self.target: str | None = None
        self.counts = D.clip_counts()
        self._build()
        self._refresh_counts()

    # ------------------------------------------------------------------ UI
    def _build(self):
        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=2)
        page_header(self, "Record dataset",
                    "Type digits on the keyboard while KeyTap listens. Every key press is "
                    "matched with its sound and saved as a training clip."
                    ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 16))

        # --- session card (left)
        left = ctk.CTkFrame(self, fg_color="transparent")
        left.grid(row=1, column=0, sticky="nsew", padx=(0, 12))
        left.grid_columnconfigure(0, weight=1)

        session = Card(left, "Session")
        session.grid(row=0, column=0, sticky="ew")
        b = session.body
        b.grid_columnconfigure(1, weight=1)
        self.rec_btn = primary_button(b, "●  Start recording", self.toggle, color=T.RECORD,
                                      hover=T.RECORD_HOVER, height=52, width=220)
        self.rec_btn.grid(row=0, column=0, rowspan=2, sticky="w")
        self.timer = ctk.CTkLabel(b, text="00:00", font=T.mono(24, "bold"), text_color=T.TEXT)
        self.timer.grid(row=0, column=1, sticky="e")
        self.status = ctk.CTkLabel(b, text="Ready", font=T.font(12), text_color=T.MUTED)
        self.status.grid(row=1, column=1, sticky="e")
        ctk.CTkLabel(b, text="Input level", font=T.font(12), text_color=T.MUTED
                     ).grid(row=2, column=0, sticky="w", pady=(14, 0))
        self.level = LevelMeter(b)
        self.level.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(4, 0))

        prompt = Card(left, "Type this next",
                      "A suggestion that keeps all digits balanced – any digit you type counts.")
        prompt.grid(row=1, column=0, sticky="ew", pady=(12, 0))
        pb = prompt.body
        pb.grid_columnconfigure(1, weight=1)
        self.target_lbl = ctk.CTkLabel(pb, text="–", font=T.font(88, "bold"),
                                       text_color=T.WARN, width=120)
        self.target_lbl.grid(row=0, column=0, rowspan=2, sticky="w")
        self.last_lbl = ctk.CTkLabel(pb, text="Start a session to begin", font=T.font(15),
                                     text_color=T.TEXT, anchor="w")
        self.last_lbl.grid(row=0, column=1, sticky="sw", padx=12)
        self.session_lbl = ctk.CTkLabel(pb, text="", font=T.font(12), text_color=T.MUTED,
                                        anchor="w")
        self.session_lbl.grid(row=1, column=1, sticky="nw", padx=12)

        bars = Card(left, "Clips per digit")
        bars.grid(row=2, column=0, sticky="nsew", pady=(12, 0))
        left.grid_rowconfigure(2, weight=1)
        self.bars = DigitBars(bars.body)
        self.bars.pack(fill="both", expand=True)

        # --- settings + log (right)
        right = ctk.CTkFrame(self, fg_color="transparent")
        right.grid(row=1, column=1, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)

        settings = Card(right, "Settings")
        settings.grid(row=0, column=0, sticky="ew")
        s = settings.body
        ctk.CTkLabel(s, text="Microphone", font=T.font(13), text_color=T.TEXT
                     ).pack(anchor="w")
        self.mic_menu = self.app.mic_menu(s)
        self.mic_menu.pack(fill="x", pady=(4, 12))
        self.sens = LabeledSlider(s, "Trigger level", 6, 35, C.DEFAULT_SENSITIVITY_DB,
                                  "{:.0f} dB", steps=29,
                                  hint="How far above the background noise a sound starts.")
        self.sens.pack(fill="x", pady=(0, 10))
        self.peak = LabeledSlider(s, "Minimum loudness", 10, 50, C.DEFAULT_MIN_PEAK_DB,
                                  "{:.0f} dB", steps=40,
                                  hint="Quieter sounds are ignored (rustling, desk, echoes).")
        self.peak.pack(fill="x", pady=(0, 10))
        sw, self.drop_overlap = switch(s, "Skip overlapping keystrokes", True)
        sw.pack(anchor="w", pady=(2, 0))

        tips = Card(right, "Log")
        tips.grid(row=1, column=0, sticky="nsew", pady=(12, 0))
        self.log = LogBox(tips.body)
        self.log.pack(fill="both", expand=True)
        self.log.write("Tips: quiet room · microphone close to the keyboard · press one key "
                       "at a time with ~0.5 s pause · several short sessions are better than "
                       "one long one · keep keyboard and computer in the same place.")

    # --------------------------------------------------------------- state
    @property
    def recording(self) -> bool:
        return self.mic is not None

    def on_show(self):
        self.counts = D.clip_counts()
        self._refresh_counts()

    def _refresh_counts(self):
        session = {d: 0 for d in C.LABELS}
        for _, d in self.events:
            session[d] = session.get(d, 0) + 1
        totals = {d: self.counts.get(d, 0) + session[d] for d in C.LABELS}
        self.bars.set(totals, highlight=self.target if self.recording else None)

    def _next_target(self):
        session = {d: 0 for d in C.LABELS}
        for _, d in self.events:
            session[d] += 1
        totals = {d: self.counts.get(d, 0) + session[d] for d in C.LABELS}
        low = min(totals.values())
        options = [d for d, c in totals.items() if c <= low + 2 and d != self.target]
        self.target = random.choice(options or C.LABELS)
        self.target_lbl.configure(text=self.target)

    # ------------------------------------------------------------ recording
    def toggle(self):
        self.stop() if self.recording else self.start()

    def start(self):
        device = self.app.selected_mic()
        if device is None:
            messagebox.showerror("No microphone", "No input device found.")
            return
        self.blocks, self.events, self.pressed = [], [], set()
        try:
            self.mic = MicStream(device)
            self.mic.start()
        except Exception as e:  # noqa: BLE001
            self.mic = None
            messagebox.showerror("Microphone error", str(e))
            return
        self.started = time.monotonic()
        self.rec_btn.configure(text="■  Stop & save", fg_color=T.SURFACE_3,
                               hover_color=T.FAINT)
        self.status.configure(text="Recording – type digits!", text_color=T.RECORD)
        self.last_lbl.configure(text="Waiting for the first key …")
        self.session_lbl.configure(text="0 keys this session")
        self.app.set_busy(True)
        self._next_target()
        self._refresh_counts()
        self.app.focus_force()
        self._tick()

    def _tick(self):
        if not self.recording:
            return
        chunk = self.mic.read()
        if len(chunk):
            self.blocks.append(chunk)
        self.level.set_db(self.mic.level_db)
        secs = int(time.monotonic() - self.started)
        self.timer.configure(text=f"{secs // 60:02d}:{secs % 60:02d}")
        if secs >= 2 and self.blocks and not any(np.any(b) for b in self.blocks[-20:]):
            self.status.configure(text="⚠ Microphone delivers silence", text_color=T.WARN)
        self.after(50, self._tick)

    def stop(self):
        mic, self.mic = self.mic, None
        mic.stop()
        rest = mic.read()
        if len(rest):
            self.blocks.append(rest)
        self.app.set_busy(False)
        self.level.set_db(None)
        self.rec_btn.configure(text="●  Start recording", fg_color=T.RECORD,
                               hover_color=T.RECORD_HOVER)
        self.target_lbl.configure(text="–")
        self.status.configure(text="Processing …", text_color=T.MUTED)
        self.update_idletasks()
        try:
            self._process()
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Processing failed", str(e))
        self.status.configure(text="Ready", text_color=T.MUTED)

    def _process(self):
        audio = np.concatenate(self.blocks) if self.blocks else np.zeros(0, np.float32)
        if len(audio) == 0:
            self.log.write("No audio recorded.")
            return
        if is_silent(audio):
            self.log.write("⚠ The microphone only delivered silence – nothing saved.")
            messagebox.showwarning("No sound", C.MIC_SILENT_MESSAGE)
            return
        if not self.events:
            self.log.write(f"Recording ({len(audio) / C.SAMPLE_RATE:.1f} s) without key "
                           "presses – nothing saved.")
            return
        result = D.save_session(audio, [s for s, _ in self.events], [d for _, d in self.events],
                                sensitivity_db=self.sens.get(), min_peak_db=self.peak.get(),
                                drop_overlapping=self.drop_overlap.get())
        for line in result.summary():
            self.log.write(line)
        self.events = []
        self.counts = D.clip_counts()
        self._refresh_counts()
        self.last_lbl.configure(text=f"Saved {result.saved} clips")
        self.app.data_changed()

    # ------------------------------------------------------------------ keys
    @staticmethod
    def _digit(event) -> str | None:
        if event.keysym in KEYPAD:
            return KEYPAD[event.keysym]
        if event.char and len(event.char) == 1 and event.char in "0123456789":
            return event.char
        return None

    def key_down(self, event):
        if not self.recording:
            return None
        d = self._digit(event)
        if d is None or d in self.pressed:      # ignore auto-repeat while held
            return "break"
        self.pressed.add(d)
        # convert right now – the sample counter keeps running
        self.events.append((self.mic.sample_position(time.monotonic()), d))
        self.last_lbl.configure(text=f"You typed  {d}" + ("  ✓" if d == self.target else ""))
        self.session_lbl.configure(text=f"{len(self.events)} keys this session")
        self._next_target()
        self._refresh_counts()
        return "break"

    def key_up(self, event):
        d = self._digit(event)
        if d is not None:
            self.pressed.discard(d)
