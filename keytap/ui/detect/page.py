"""Detect page: switch between live mode and recording/file mode; shared settings."""
from __future__ import annotations

from tkinter import messagebox

import customtkinter as ctk
import numpy as np

from ... import config as C
from ...audio import MicStream, detect_keystrokes
from .. import theme as T
from ..widgets import Card, LabeledSlider, page_header, switch
from .file_view import FileView
from .live_view import LiveView

MODES = {"Live": "live", "Recording / file": "file"}


class DetectPage(ctk.CTkFrame):
    title = "Detect"
    icon = "◎"

    def __init__(self, master, app):
        super().__init__(master, fg_color="transparent")
        self.app = app
        self.mode = "live"
        self._build()
        self.model_changed()

    # ------------------------------------------------------------------ UI
    def _build(self):
        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)

        head = ctk.CTkFrame(self, fg_color="transparent")
        head.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 16))
        head.grid_columnconfigure(0, weight=1)
        page_header(head, "Detect keystrokes",
                    "Type on the keyboard – it does not even have to be connected. "
                    "KeyTap only listens and shows the digits it recognises."
                    ).grid(row=0, column=0, sticky="w")
        self.mode_btn = ctk.CTkSegmentedButton(
            head, values=list(MODES), command=self._mode_clicked, height=36,
            font=T.font(13, "bold"), corner_radius=10, fg_color=T.SURFACE_2,
            selected_color=T.ACCENT, selected_hover_color=T.ACCENT_HOVER,
            unselected_color=T.SURFACE_2, unselected_hover_color=T.SURFACE_3)
        self.mode_btn.set("Live")
        self.mode_btn.grid(row=0, column=1, sticky="e")

        holder = ctk.CTkFrame(self, fg_color="transparent")
        holder.grid(row=1, column=0, sticky="nsew", padx=(0, 12))
        holder.grid_columnconfigure(0, weight=1)
        holder.grid_rowconfigure(0, weight=1)
        self.live = LiveView(holder, self)
        self.file = FileView(holder, self)
        for view in (self.live, self.file):
            view.grid(row=0, column=0, sticky="nsew")
        self.live.tkraise()

        # --- right column
        right = ctk.CTkFrame(self, fg_color="transparent")
        right.grid(row=1, column=1, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)

        model = Card(right, "Model")
        model.grid(row=0, column=0, sticky="ew")
        self.model_lbl = ctk.CTkLabel(model.body, text="", font=T.font(12), text_color=T.MUTED,
                                      anchor="w", justify="left", wraplength=260)
        self.model_lbl.pack(fill="x")

        settings = Card(right, "Settings")
        settings.grid(row=1, column=0, sticky="ew", pady=(12, 0))
        s = settings.body
        ctk.CTkLabel(s, text="Microphone", font=T.font(13), text_color=T.TEXT).pack(anchor="w")
        self.app.mic_menu(s).pack(fill="x", pady=(4, 12))
        self.peak = LabeledSlider(s, "Minimum loudness", 10, 50, C.DEFAULT_MIN_PEAK_DB,
                                  "{:.0f} dB", steps=40, command=self._detection_changed,
                                  hint="Too many keystrokes? Raise it. Too few? Lower it.")
        self.peak.pack(fill="x", pady=(0, 10))
        self.sens = LabeledSlider(s, "Trigger level", 6, 35, C.DEFAULT_SENSITIVITY_DB,
                                  "{:.0f} dB", steps=29, command=self._detection_changed,
                                  hint="Rarely needs changing.")
        self.sens.pack(fill="x", pady=(0, 10))
        self.conf = LabeledSlider(s, "Minimum confidence", 0, 95, C.DEFAULT_MIN_CONFIDENCE,
                                  "{:.0f} %", steps=19, command=self._display_changed,
                                  hint="Keystrokes below this are uncertain – mostly noise or "
                                       "hard-to-tell neighbouring keys.")
        self.conf.pack(fill="x", pady=(0, 10))
        self.live_note = ctk.CTkLabel(s, text="Live mode: uncertain keystrokes are only printed "
                                              "to the terminal.", font=T.font(11),
                                      text_color=T.FAINT, anchor="w", justify="left",
                                      wraplength=260)
        self.hide_sw, self.hide_var = switch(s, "Hide uncertain ones (“?”)", False,
                                             command=self._display_changed)

        self.legend = Card(right, "Colours")
        self.legend.grid(row=2, column=0, sticky="ew", pady=(12, 0))
        self._legend_rows = []
        for text, col, modes in (("correct", T.GOOD, "lf"), ("wrong or extra", T.BAD, "lf"),
                                 ("recognised (nothing to compare)", T.ACCENT, "lf"),
                                 ("? uncertain", T.WARN, "f"),
                                 ("× deleted by you", T.mix(T.BG, T.BAD, 0.7), "f"),
                                 ("typed but not heard", T.FAINT, "lf")):
            row = ctk.CTkFrame(self.legend.body, fg_color="transparent")
            ctk.CTkLabel(row, text="■", text_color=col, font=T.font(14)).pack(side="left")
            ctk.CTkLabel(row, text=text, text_color=T.MUTED, font=T.font(12)
                         ).pack(side="left", padx=6)
            self._legend_rows.append((row, modes))
        self._apply_mode()

    def _mode_clicked(self, value: str):
        new = MODES[value]
        if new != self.mode and self.listening:
            self.mode_btn.set(next(k for k, v in MODES.items() if v == self.mode))
            self.app.flash("Stop the recording first.")
            return
        self.mode = new
        self._apply_mode()

    def _apply_mode(self):
        live = self.mode == "live"
        (self.live if live else self.file).tkraise()
        self.mode_btn.set(next(k for k, v in MODES.items() if v == self.mode))
        if live:
            self.hide_sw.pack_forget()
            self.live_note.pack(fill="x")
        else:
            self.live_note.pack_forget()
            self.hide_sw.pack(anchor="w")
        for row, modes in self._legend_rows:
            row.pack_forget()
            if ("l" if live else "f") in modes:
                row.pack(anchor="w", pady=1)

    def open_in_editor(self, audio: np.ndarray, name: str):
        self.mode = "file"
        self._apply_mode()
        self.file.load(audio, name)

    # ------------------------------------------------------------- settings
    def min_confidence(self) -> float:
        return self.conf.get() / 100

    def hide_uncertain(self) -> bool:
        return bool(self.hide_var.get())

    def detect(self, audio: np.ndarray) -> np.ndarray:
        return detect_keystrokes(audio, C.SAMPLE_RATE, sensitivity_db=self.sens.get(),
                                 min_peak_db=self.peak.get())

    def _detection_changed(self):
        if self.mode == "file" and not self.file.busy:
            self.file.reanalyze()

    def _display_changed(self, *_):
        (self.live if self.mode == "live" else self.file).render()

    def open_mic(self) -> MicStream | None:
        device = self.app.selected_mic()
        if device is None:
            messagebox.showerror("No microphone", "No input device found.")
            return None
        try:
            mic = MicStream(device, blocksize=1024)
            mic.start()
            return mic
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Microphone error", str(e))
            return None

    # ---------------------------------------------------------------- model
    def model_changed(self):
        p = self.app.predictor
        if p is None:
            self.model_lbl.configure(text="No trained model yet.\nRecord data and train one "
                                          "on the Train page.", text_color=T.WARN)
        else:
            lines = [p.path.name]
            if p.cross_acc is not None:
                lines.append(f"Honest accuracy: {p.cross_acc:.0%} on unseen sessions")
            if p.val_acc is not None:
                lines.append(f"Validation: {p.val_acc:.0%} (optimistic)")
            self.model_lbl.configure(text="\n".join(lines), text_color=T.MUTED)
        self.live.model_changed()
        self.file.model_changed()

    # ------------------------------------------------------------ app hooks
    @property
    def listening(self) -> bool:
        return self.live.busy or self.file.busy

    def stop_all(self):
        for view in (self.live, self.file):
            if view.mic:
                view.mic.stop()
                view.mic = None

    def on_show(self):
        pass
