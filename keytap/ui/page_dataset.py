"""Dataset page: overview of all sessions and clips, re-cut recordings."""
from __future__ import annotations

import queue
import subprocess
import sys
import threading

import customtkinter as ctk

from .. import config as C
from .. import dataset as D
from . import theme as T
from .widgets import (Card, DigitBars, LabeledSlider, LogBox, StatTile, page_header,
                      primary_button, secondary_button, styled_table, switch)

GOAL = 100


class DatasetPage(ctk.CTkFrame):
    title = "Dataset"
    icon = "▦"

    def __init__(self, master, app):
        super().__init__(master, fg_color="transparent")
        self.app = app
        self._q: queue.Queue = queue.Queue()
        self._build()

    def _build(self):
        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=2)
        page_header(self, "Dataset",
                    "Everything you have recorded so far. More clips – and more sessions – "
                    "make the model better."
                    ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 16))

        tiles = ctk.CTkFrame(self, fg_color="transparent")
        tiles.grid(row=1, column=0, columnspan=2, sticky="ew")
        for i in range(4):
            tiles.grid_columnconfigure(i, weight=1, uniform="tile")
        self.t_clips = StatTile(tiles, "Clips")
        self.t_sessions = StatTile(tiles, "Sessions")
        self.t_min = StatTile(tiles, "Weakest digit")
        self.t_goal = StatTile(tiles, "Progress to goal")
        for i, t in enumerate((self.t_clips, self.t_sessions, self.t_min, self.t_goal)):
            t.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else 12, 0))

        left = ctk.CTkFrame(self, fg_color="transparent")
        left.grid(row=2, column=0, sticky="nsew", padx=(0, 12), pady=(12, 0))
        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(1, weight=1)
        self.grid_rowconfigure(2, weight=1)

        bars = Card(left, "Clips per digit")
        bars.grid(row=0, column=0, sticky="ew")
        self.bars = DigitBars(bars.body, height=160, goal=GOAL)
        self.bars.pack(fill="x")

        sessions = Card(left, "Recording sessions")
        sessions.grid(row=1, column=0, sticky="nsew", pady=(12, 0))
        frame, self.table = styled_table(sessions.body, [
            ("date", "Recorded", 150, "w"), ("dur", "Duration", 80, "e"),
            ("keys", "Key presses", 100, "e"), ("clips", "Clips", 70, "e"),
            ("yield", "Usable", 80, "e"), ("name", "Session id", 150, "w")], height=6)
        frame.pack(fill="both", expand=True)

        right = ctk.CTkFrame(self, fg_color="transparent")
        right.grid(row=2, column=1, sticky="nsew", pady=(12, 0))
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(1, weight=1)

        recut = Card(right, "Re-cut sessions",
                     "Cut all raw recordings again with new detection settings – no need to "
                     "record again. Existing clips of each session are replaced.")
        recut.grid(row=0, column=0, sticky="ew")
        r = recut.body
        self.sens = LabeledSlider(r, "Trigger level", 6, 35, C.DEFAULT_SENSITIVITY_DB,
                                  "{:.0f} dB", steps=29)
        self.sens.pack(fill="x", pady=(0, 10))
        self.peak = LabeledSlider(r, "Minimum loudness", 10, 50, C.DEFAULT_MIN_PEAK_DB,
                                  "{:.0f} dB", steps=40)
        self.peak.pack(fill="x", pady=(0, 10))
        sw, self.drop_overlap = switch(r, "Skip overlapping keystrokes", True)
        sw.pack(anchor="w", pady=(0, 12))
        btns = ctk.CTkFrame(r, fg_color="transparent")
        btns.pack(fill="x")
        self.recut_btn = primary_button(btns, "Re-cut all sessions", self.recut)
        self.recut_btn.pack(side="left")
        secondary_button(btns, "Open data folder", self.open_folder).pack(side="right")

        log = Card(right, "Log")
        log.grid(row=1, column=0, sticky="nsew", pady=(12, 0))
        self.log = LogBox(log.body)
        self.log.pack(fill="both", expand=True)

    # ---------------------------------------------------------------- data
    def on_show(self):
        self.refresh()

    def refresh(self):
        counts = D.clip_counts()
        sessions = D.list_sessions()
        total = sum(counts.values())
        self.t_clips.set(str(total), f"≈ {total / 10:.0f} per digit")
        self.t_sessions.set(str(len(sessions)),
                            "≥ 2 needed for the honest test" if len(sessions) < 2
                            else "enough for the honest test")
        weakest = min(counts, key=counts.get)
        self.t_min.set(f"{weakest}  ·  {counts[weakest]}", "record this digit more")
        progress = sum(min(c, GOAL) for c in counts.values()) / (GOAL * len(counts))
        self.t_goal.set(f"{progress:.0%}", f"goal: {GOAL} clips per digit",
                        color=T.GOOD if progress >= 1 else T.TEXT)
        self.bars.set(counts)
        self.table.delete(*self.table.get_children())
        for i, s in enumerate(reversed(sessions)):
            date = s.started.strftime("%d %b %Y, %H:%M") if s.started else "–"
            usable = f"{s.clips / s.keys:.0%}" if s.keys else "–"
            self.table.insert("", "end", values=(date, f"{s.duration / 60:.1f} min", s.keys,
                                                 s.clips, usable, s.name),
                              tags=("odd",) if i % 2 else ())

    def open_folder(self):
        C.DATA_DIR.mkdir(parents=True, exist_ok=True)
        opener = {"darwin": "open", "win32": "explorer"}.get(sys.platform, "xdg-open")
        subprocess.Popen([opener, str(C.DATA_DIR)])

    # --------------------------------------------------------------- re-cut
    def recut(self):
        sessions = [s.name for s in D.list_sessions()]
        if not sessions:
            self.log.write("No sessions in data/raw yet.")
            return
        self.recut_btn.configure(state="disabled", text="Re-cutting …")
        self.app.set_busy(True)
        kwargs = dict(sensitivity_db=self.sens.get(), min_peak_db=self.peak.get(),
                      drop_overlapping=self.drop_overlap.get())

        def work():
            for s in sessions:
                try:
                    for line in D.recut_session(s, **kwargs).summary():
                        self._q.put(line)
                except Exception as e:  # noqa: BLE001
                    self._q.put(f"{s}: failed – {e}")
            self._q.put(None)

        threading.Thread(target=work, daemon=True).start()
        self._poll()

    def _poll(self):
        while not self._q.empty():
            msg = self._q.get_nowait()
            if msg is None:
                self.recut_btn.configure(state="normal", text="Re-cut all sessions")
                self.app.set_busy(False)
                self.log.write("Done.")
                self.refresh()
                self.app.data_changed()
                return
            self.log.write(msg)
        self.after(100, self._poll)
