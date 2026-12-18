"""Recording mode: record or open an audio file, then inspect and correct it.

Every detected keystroke is a marker on a zoomable waveform. False detections
(mouse clicks, bumps …) can be deleted, missed keystrokes added by double-click.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk
import numpy as np
import soundfile as sf

from ... import config as C
from ...audio import MicStream, is_silent, load_audio
from ...compare import UNSURE
from ...dataset import new_session_name
from ...model import Prediction
from .. import theme as T
from ..wave_editor import Marker, WaveEditor
from ..widgets import Card, primary_button, secondary_button, styled_table
from .live_view import top3
from .result_panel import ResultPanel

SAME_KEY = 0.03       # seconds – a deleted/added position matches a detection this close
AUDIO_TYPES = [("Audio", "*.wav *.flac *.ogg *.mp3 *.aiff *.aif"), ("All files", "*")]


@dataclass
class Item:
    pred: Prediction
    deleted: bool = False
    manual: bool = False


class FileView(ctk.CTkFrame):
    def __init__(self, master, page):
        super().__init__(master, fg_color="transparent")
        self.page, self.app = page, page.app
        self.mic: MicStream | None = None
        self.blocks: list[np.ndarray] = []
        self.rec_start = 0.0
        self.audio = np.zeros(0, np.float32)
        self.detected: list[Prediction] = []
        self.manual: list[Prediction] = []
        self.deleted_pos: list[int] = []
        self.items: list[Item] = []
        self.selected_pos: int | None = None
        self._syncing = False
        self._build()

    # ------------------------------------------------------------------ UI
    def _build(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        res = Card(self)
        res.grid(row=0, column=0, sticky="ew")
        r = res.body
        r.grid_columnconfigure(0, weight=1)
        bar = ctk.CTkFrame(r, fg_color="transparent")
        bar.grid(row=0, column=0, sticky="ew", pady=(0, 14))
        self.rec_btn = primary_button(bar, "●  Record", self.toggle_record, color=T.RECORD,
                                      hover=T.RECORD_HOVER, width=150)
        self.rec_btn.pack(side="left")
        self.open_btn = secondary_button(bar, "Open audio file …", self.open_file)
        self.open_btn.pack(side="left", padx=8)
        self.state_lbl = ctk.CTkLabel(bar, text="", font=T.font(12), text_color=T.MUTED)
        self.state_lbl.pack(side="right")
        self.result = ResultPanel(r, self.render)
        self.result.grid(row=1, column=0, sticky="ew")

        wave = Card(self, "Waveform")
        wave.grid(row=1, column=0, sticky="ew", pady=(12, 0))
        w = wave.body
        self.editor = WaveEditor(w, height=250, on_select=self._editor_selected,
                                 on_toggle=self._toggle, on_add=self._add, on_play=self.play_key)
        self.editor.placeholder = "Record something or open an audio file"
        self.editor.pack(fill="x")
        tools = ctk.CTkFrame(w, fg_color="transparent")
        tools.pack(fill="x", pady=(10, 0))
        small = dict(height=32, width=40)
        secondary_button(tools, "−", lambda: self.editor.zoom(1.5), **small).pack(side="left")
        secondary_button(tools, "+", lambda: self.editor.zoom(1 / 1.5), **small
                         ).pack(side="left", padx=(4, 0))
        secondary_button(tools, "Fit", self.editor.fit, height=32, width=56
                         ).pack(side="left", padx=(4, 0))
        secondary_button(tools, "▶  Keystroke", self.play_key, height=32
                         ).pack(side="left", padx=(16, 0))
        secondary_button(tools, "▶  Visible part", self.play_view, height=32
                         ).pack(side="left", padx=(4, 0))
        self.del_btn = secondary_button(tools, "Delete keystroke", self.toggle_selected,
                                        height=32, width=150)
        self.del_btn.pack(side="left", padx=(16, 0))
        self.restore_btn = secondary_button(tools, "Restore all", self.restore_all, height=32)
        self.restore_btn.pack(side="left", padx=(4, 0))
        ctk.CTkLabel(w, text="Scroll to zoom · drag or shift-scroll to move · click a marker to "
                             "select it · Delete removes it · double-click adds a keystroke",
                     font=T.font(11), text_color=T.FAINT, anchor="w").pack(fill="x", pady=(6, 0))

        table = Card(self, "Keystrokes")
        table.grid(row=2, column=0, sticky="nsew", pady=(12, 0))
        frame, self.table = styled_table(table.body, [
            ("n", "#", 44, "center"), ("t", "Time", 80, "e"), ("d", "Shown", 70, "center"),
            ("c", "Confidence", 100, "e"), ("s", "Status", 90, "center"),
            ("top", "Top 3 guesses", 260, "w")], height=4)
        frame.pack(fill="both", expand=True)
        self.table.tag_configure("deleted", foreground=T.FAINT)
        self.table.bind("<<TreeviewSelect>>", self._table_selected)
        for key in ("<Delete>", "<BackSpace>"):
            self.table.bind(key, lambda e: self.toggle_selected())
        self._update_buttons()

    # ------------------------------------------------------------ recording
    @property
    def busy(self) -> bool:
        return self.mic is not None

    def toggle_record(self):
        self.stop_record() if self.busy else self.start_record()

    def start_record(self):
        self.mic = self.page.open_mic()
        if self.mic is None:
            return
        self.blocks, self.rec_start = [], time.monotonic()
        self.load(np.zeros(0, np.float32), "")
        self.rec_btn.configure(text="■  Stop", fg_color=T.SURFACE_3, hover_color=T.FAINT)
        self.open_btn.configure(state="disabled")
        self.app.set_busy(True)
        self._tick()

    def _tick(self):
        if not self.busy:
            return
        chunk = self.mic.read()
        if len(chunk):
            self.blocks.append(chunk)
            self.audio = np.concatenate(self.blocks)
            self.editor.set_audio(self.audio)
        secs = time.monotonic() - self.rec_start
        warn = len(self.audio) > C.SAMPLE_RATE and is_silent(self.audio)
        self.state_lbl.configure(
            text="⚠ microphone delivers silence" if warn else f"● recording  {secs:.0f} s",
            text_color=T.WARN if warn else T.RECORD)
        self.after(200, self._tick)

    def stop_record(self):
        mic, self.mic = self.mic, None
        mic.stop()
        rest = mic.read()
        if len(rest):
            self.blocks.append(rest)
        audio = np.concatenate(self.blocks) if self.blocks else np.zeros(0, np.float32)
        self.app.set_busy(False)
        self.rec_btn.configure(text="●  Record", fg_color=T.RECORD, hover_color=T.RECORD_HOVER)
        self.open_btn.configure(state="normal")
        if is_silent(audio):
            messagebox.showwarning("No sound", C.MIC_SILENT_MESSAGE)
        name = ""
        if len(audio):
            C.TESTS_DIR.mkdir(parents=True, exist_ok=True)
            path = C.TESTS_DIR / f"test_{new_session_name()}.wav"
            sf.write(path, audio, C.SAMPLE_RATE)
            name = f"saved as data/tests/{path.name}"
        self.load(audio, name)

    def open_file(self):
        if self.busy:
            return
        path = filedialog.askopenfilename(title="Open recording", initialdir=C.DATA_DIR,
                                          filetypes=AUDIO_TYPES)
        if not path:
            return
        try:
            audio = load_audio(path)
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Could not open file", f"{e}\n\nWAV, FLAC, OGG and MP3 work.")
            return
        self.load(audio, Path(path).name)

    def load(self, audio: np.ndarray, name: str):
        """Show new audio: detect keystrokes from scratch, forget all edits."""
        self.audio = audio
        self.manual, self.deleted_pos, self.selected_pos = [], [], None
        secs = len(audio) / C.SAMPLE_RATE
        self.state_lbl.configure(text=f"{name} · {secs:.1f} s" if name else "",
                                 text_color=T.MUTED)
        self.editor.set_audio(audio)
        self.reanalyze()

    # ------------------------------------------------------------- analysis
    def reanalyze(self):
        """Run detection + classification again (e.g. after a slider changed)."""
        if self.busy:
            return
        p = self.app.predictor
        if p is None or len(self.audio) == 0:
            self.detected, self.manual = [], []
        else:
            self.detected = p.predict(self.audio, self.page.detect(self.audio))
            self.manual = p.predict(self.audio, [m.position for m in self.manual])
        self.render()

    def model_changed(self):
        self.rec_btn.configure(state="normal" if self.app.predictor else "disabled")
        self.reanalyze()

    def _near(self, pos: int, positions) -> bool:
        return any(abs(pos - q) < SAME_KEY * C.SAMPLE_RATE for q in positions)

    def _build_items(self):
        items = [Item(p, deleted=self._near(p.position, self.deleted_pos))
                 for p in self.detected]
        items += [Item(p, manual=True) for p in self.manual]
        self.items = sorted(items, key=lambda it: it.pred.position)

    def _label(self, it: Item) -> str | None:
        """What is shown for an item: digit, '?' or None (not shown)."""
        if it.deleted:
            return None
        if it.manual or it.pred.confidence >= self.page.min_confidence():
            return it.pred.label
        return None if self.page.hide_uncertain() else UNSURE

    # --------------------------------------------------------------- editing
    def _selected_index(self) -> int | None:
        if self.selected_pos is None:
            return None
        for i, it in enumerate(self.items):
            if it.pred.position == self.selected_pos:
                return i
        return None

    def _toggle(self, idx: int):
        it = self.items[idx]
        pos = it.pred.position
        if it.manual:                                # added by hand → remove completely
            self.manual = [m for m in self.manual if m.position != pos]
            self.selected_pos = None
        elif it.deleted:
            self.deleted_pos = [q for q in self.deleted_pos
                                if abs(q - pos) >= SAME_KEY * C.SAMPLE_RATE]
        else:
            self.deleted_pos.append(pos)
        self.render(scroll=False)
        self.editor.focus_set()

    def toggle_selected(self):
        idx = self._selected_index()
        if idx is not None:
            self._toggle(idx)

    def restore_all(self):
        self.deleted_pos = []
        self.render(scroll=False)

    def _add(self, sample: int):
        if self.app.predictor is None:
            return
        sr = C.SAMPLE_RATE
        for it in self.items:                        # clicked next to an existing one
            if abs(it.pred.position - sample) < 0.05 * sr:
                self.selected_pos = it.pred.position
                self.render()
                return
        # snap to the loudest point nearby (the attack of the keystroke)
        lo, hi = max(0, sample - int(0.04 * sr)), min(len(self.audio), sample + int(0.04 * sr))
        if hi > lo:
            sample = lo + int(np.argmax(np.abs(self.audio[lo:hi])))
        pred = self.app.predictor.predict(self.audio, [sample])[0]
        self.manual.append(pred)
        self.selected_pos = pred.position
        self.render(scroll=False)

    # -------------------------------------------------------------- playback
    def _play(self, a: np.ndarray):
        if not len(a):
            return
        try:
            import sounddevice as sd
            sd.stop()
            sd.play(a, C.SAMPLE_RATE)
        except Exception as e:  # noqa: BLE001
            self.app.flash(f"Playback failed: {e}")

    def play_key(self):
        idx = self._selected_index()
        if idx is None:
            self.app.flash("Select a keystroke first.")
            return
        sr, pos = C.SAMPLE_RATE, self.items[idx].pred.position
        self._play(self.audio[max(0, pos - int(0.1 * sr)): pos + int(0.35 * sr)])

    def play_view(self):
        e = self.editor
        self._play(self.audio[e.view0: e.view0 + min(e.view_len, 30 * C.SAMPLE_RATE)])

    # ------------------------------------------------------------ selection
    def _editor_selected(self, idx):
        self.selected_pos = None if idx is None else self.items[idx].pred.position
        self._sync_table(idx)
        self._update_buttons()

    def _table_selected(self, _=None):
        if self._syncing:
            return
        sel = self.table.selection()
        if not sel:
            return
        idx = int(sel[0])
        if idx >= len(self.items) or self.items[idx].pred.position == self.selected_pos:
            return
        self.selected_pos = self.items[idx].pred.position
        self.editor.select(idx)
        self._update_buttons()

    def _sync_table(self, idx):
        self._syncing = True
        if idx is None:
            self.table.selection_remove(*self.table.selection())
        else:
            self.table.selection_set(str(idx))
            self.table.see(str(idx))
        self.after_idle(lambda: setattr(self, "_syncing", False))

    def _update_buttons(self):
        idx = self._selected_index()
        if idx is None:
            self.del_btn.configure(text="Delete keystroke", state="disabled")
        else:
            it = self.items[idx]
            self.del_btn.configure(state="normal", text="Restore keystroke" if it.deleted
                                   else ("Remove added one" if it.manual else "Delete keystroke"))
        self.restore_btn.configure(state="normal" if self.deleted_pos else "disabled")

    # -------------------------------------------------------------- display
    def render(self, *_, scroll: bool = True):
        self._build_items()
        shown = [(it, self._label(it)) for it in self.items]
        visible = [(it, lab) for it, lab in shown if lab is not None]
        status = self.result.show("".join(lab for _, lab in visible),
                                  "delete the false detections in the waveform")
        ok_of = {id(it): ok for (it, _), ok in zip(visible, status)}

        markers = []
        for it, lab in shown:
            if it.deleted:
                markers.append(Marker(it.pred.position, "×", T.BAD, "deleted"))
            elif lab is None:
                markers.append(Marker(it.pred.position, "", T.FAINT, "hidden"))
            else:
                ok = ok_of.get(id(it))
                col = (T.WARN if lab == UNSURE else
                       T.ACCENT if ok is None else (T.GOOD if ok else T.BAD))
                markers.append(Marker(it.pred.position, lab, col))
        idx = self._selected_index()
        if idx is None:
            self.selected_pos = None
        self.editor.set_markers(markers, idx)
        if idx is not None and scroll:
            self.editor.show_sample(self.items[idx].pred.position)

        labels = self.app.predictor.labels if self.app.predictor else []
        self._syncing = True
        self.table.delete(*self.table.get_children())
        for i, (it, lab) in enumerate(shown):
            p = it.pred
            state = ("deleted" if it.deleted else "added" if it.manual else
                     "uncertain" if p.confidence < self.page.min_confidence() else "")
            tags = ("deleted",) if it.deleted else (("odd",) if i % 2 else ())
            self.table.insert("", "end", iid=str(i), tags=tags, values=(
                i + 1, f"{p.position / C.SAMPLE_RATE:.2f} s", lab or "–",
                f"{p.confidence:.0%}", state, top3(p, labels)))
        if idx is not None:
            self.table.selection_set(str(idx))
            self.table.see(str(idx))
        self.after_idle(lambda: setattr(self, "_syncing", False))
        self._update_buttons()
