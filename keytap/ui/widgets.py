"""Reusable UI building blocks (cards, sliders, charts, waveform …)."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

import customtkinter as ctk
import numpy as np

from . import theme as T


# ------------------------------------------------------------------ layout
class Card(ctk.CTkFrame):
    """Rounded panel with an optional title; put content into `.body`."""

    def __init__(self, master, title: str | None = None, subtitle: str | None = None, **kw):
        super().__init__(master, fg_color=T.SURFACE, corner_radius=T.RADIUS,
                         border_width=1, border_color=T.BORDER, **kw)
        self.grid_columnconfigure(0, weight=1)
        row = 0
        if title:
            ctk.CTkLabel(self, text=title, font=T.font(15, "bold"), text_color=T.TEXT,
                         anchor="w").grid(row=row, column=0, sticky="ew", padx=T.PAD, pady=(14, 0))
            row += 1
        if subtitle:
            ctk.CTkLabel(self, text=subtitle, font=T.font(12), text_color=T.MUTED, anchor="w",
                         justify="left", wraplength=520).grid(row=row, column=0, sticky="ew",
                                                              padx=T.PAD, pady=(2, 0))
            row += 1
        self.body = ctk.CTkFrame(self, fg_color="transparent")
        self.body.grid(row=row, column=0, sticky="nsew", padx=T.PAD, pady=(10, 14))
        self.grid_rowconfigure(row, weight=1)


def page_header(master, title: str, subtitle: str) -> ctk.CTkFrame:
    f = ctk.CTkFrame(master, fg_color="transparent")
    ctk.CTkLabel(f, text=title, font=T.font(26, "bold"), text_color=T.TEXT,
                 anchor="w").pack(anchor="w")
    ctk.CTkLabel(f, text=subtitle, font=T.font(13), text_color=T.MUTED, anchor="w",
                 justify="left").pack(anchor="w", pady=(2, 0))
    return f


class LabeledSlider(ctk.CTkFrame):
    """Label + value on one line, slider below, optional hint."""

    def __init__(self, master, label: str, from_: float, to: float, value: float,
                 fmt: str = "{:.0f}", steps: int | None = None, hint: str | None = None,
                 command=None):
        super().__init__(master, fg_color="transparent")
        self.fmt, self.command = fmt, command
        self.var = tk.DoubleVar(value=value)
        top = ctk.CTkFrame(self, fg_color="transparent")
        top.pack(fill="x")
        ctk.CTkLabel(top, text=label, font=T.font(13), text_color=T.TEXT).pack(side="left")
        self.value_lbl = ctk.CTkLabel(top, text=fmt.format(value), font=T.font(13, "bold"),
                                      text_color=T.ACCENT)
        self.value_lbl.pack(side="right")
        self.slider = ctk.CTkSlider(self, from_=from_, to=to, variable=self.var,
                                    number_of_steps=steps, command=self._changed,
                                    button_color=T.ACCENT, button_hover_color=T.ACCENT_HOVER,
                                    progress_color=T.ACCENT, fg_color=T.SURFACE_3, height=16)
        self.slider.pack(fill="x", pady=(6, 0))
        if hint:
            ctk.CTkLabel(self, text=hint, font=T.font(11), text_color=T.FAINT, anchor="w",
                         justify="left", wraplength=300).pack(fill="x", pady=(2, 0))

    def _changed(self, _=None):
        self.value_lbl.configure(text=self.fmt.format(self.var.get()))
        if self.command:
            self.command()

    def get(self) -> float:
        return float(self.var.get())


def switch(master, text: str, value: bool, command=None) -> tuple[ctk.CTkSwitch, tk.BooleanVar]:
    var = tk.BooleanVar(value=value)
    sw = ctk.CTkSwitch(master, text=text, variable=var, command=command, font=T.font(13),
                       progress_color=T.ACCENT, button_color=T.TEXT, fg_color=T.SURFACE_3)
    return sw, var


def primary_button(master, text: str, command, color: str = T.ACCENT,
                   hover: str = T.ACCENT_HOVER, height: int = 40, **kw) -> ctk.CTkButton:
    return ctk.CTkButton(master, text=text, command=command, fg_color=color, hover_color=hover,
                         height=height, corner_radius=10, font=T.font(14, "bold"), **kw)


def secondary_button(master, text: str, command, height: int = 36, **kw) -> ctk.CTkButton:
    return ctk.CTkButton(master, text=text, command=command, fg_color=T.SURFACE_2,
                         hover_color=T.SURFACE_3, border_width=1, border_color=T.BORDER,
                         text_color=T.TEXT, height=height, corner_radius=10,
                         font=T.font(13), **kw)


class StatTile(ctk.CTkFrame):
    """Big number with a caption."""

    def __init__(self, master, caption: str, value: str = "–", note: str = ""):
        super().__init__(master, fg_color=T.SURFACE, corner_radius=T.RADIUS,
                         border_width=1, border_color=T.BORDER)
        ctk.CTkLabel(self, text=caption.upper(), font=T.font(11, "bold"),
                     text_color=T.MUTED, anchor="w").pack(anchor="w", padx=T.PAD, pady=(12, 0))
        self.value = ctk.CTkLabel(self, text=value, font=T.font(30, "bold"),
                                  text_color=T.TEXT, anchor="w")
        self.value.pack(anchor="w", padx=T.PAD)
        self.note = ctk.CTkLabel(self, text=note, font=T.font(11), text_color=T.FAINT,
                                 anchor="w", justify="left", wraplength=220)
        self.note.pack(anchor="w", padx=T.PAD, pady=(0, 12))

    def set(self, value: str, note: str | None = None, color: str = T.TEXT):
        self.value.configure(text=value, text_color=color)
        if note is not None:
            self.note.configure(text=note)


class LogBox(ctk.CTkTextbox):
    def __init__(self, master, height: int = 140):
        super().__init__(master, height=height, fg_color=T.BG, text_color=T.MUTED,
                         font=T.mono(11), corner_radius=10, border_width=0, wrap="word")
        self.configure(state="disabled")

    def write(self, text: str):
        self.configure(state="normal")
        self.insert("end", text + "\n")
        self.see("end")
        self.configure(state="disabled")


class LevelMeter(ctk.CTkProgressBar):
    """Microphone level from -60 dBFS (empty) to 0 dBFS (full)."""

    def __init__(self, master, **kw):
        super().__init__(master, height=10, corner_radius=5, fg_color=T.SURFACE_3,
                         progress_color=T.GOOD, **kw)
        self.set(0)

    def set_db(self, db: float | None):
        v = 0.0 if db is None else min(1.0, max(0.0, (db + 60) / 60))
        self.configure(progress_color=T.GOOD if v < 0.85 else T.WARN)
        self.set(v)


def styled_table(master, columns: list[tuple[str, str, int, str]], height: int = 8):
    """Treeview in a dark frame. columns: (id, heading, width, anchor)."""
    frame = ctk.CTkFrame(master, fg_color=T.SURFACE, corner_radius=10)
    tree = ttk.Treeview(frame, columns=[c[0] for c in columns], show="headings", height=height)
    for cid, heading, width, anchor in columns:
        tree.heading(cid, text=heading, anchor=anchor)
        tree.column(cid, width=width, anchor=anchor, stretch=cid == columns[-1][0])
    sb = ctk.CTkScrollbar(frame, command=tree.yview, button_color=T.SURFACE_3,
                          button_hover_color=T.FAINT)
    tree.configure(yscrollcommand=sb.set)
    tree.pack(side="left", fill="both", expand=True)
    sb.pack(side="right", fill="y")
    tree.tag_configure("odd", background=T.mix(T.SURFACE, T.SURFACE_2, 0.5))
    return frame, tree


# ------------------------------------------------------------------ canvases
class _Canvas(tk.Canvas):
    def __init__(self, master, height: int, bg: str = T.SURFACE):
        super().__init__(master, height=height, bg=bg, highlightthickness=0, bd=0)
        self.bind("<Configure>", lambda e: self.redraw())

    @property
    def size(self):
        return max(10, self.winfo_width()), max(10, self.winfo_height())

    def redraw(self):
        pass


class DigitBars(_Canvas):
    """Clips per digit as columns, with a dashed goal line."""

    def __init__(self, master, height: int = 170, goal: int = 100):
        super().__init__(master, height)
        self.counts: dict[str, int] = {}
        self.highlight: str | None = None
        self.goal = goal

    def set(self, counts: dict[str, int], highlight: str | None = None):
        self.counts, self.highlight = counts, highlight
        self.redraw()

    def redraw(self):
        self.delete("all")
        w, h = self.size
        if not self.counts:
            return
        top, bottom = 22, 26
        plot_h = h - top - bottom
        vmax = max(self.goal, max(self.counts.values()) or 1)
        n = len(self.counts)
        slot = w / n
        bar_w = min(38, slot * 0.56)
        gy = top + plot_h * (1 - self.goal / vmax)
        self.create_line(0, gy, w, gy, fill=T.FAINT, dash=(3, 4))
        self.create_text(w - 2, gy - 8, text=f"goal {self.goal}", fill=T.FAINT,
                         anchor="e", font=("", 10))
        self.create_line(0, top + plot_h, w, top + plot_h, fill=T.BORDER)
        for i, (digit, c) in enumerate(self.counts.items()):
            cx = slot * (i + 0.5)
            y = top + plot_h * (1 - c / vmax)
            color = T.WARN if digit == self.highlight else T.SERIES_1
            if c > 0:
                r = min(4, bar_w / 2, (top + plot_h - y) / 2)
                x0, x1, y1 = cx - bar_w / 2, cx + bar_w / 2, top + plot_h
                self.create_rectangle(x0, y + r, x1, y1, fill=color, outline="")
                self.create_rectangle(x0 + r, y, x1 - r, y + r, fill=color, outline="")
                for ox in (x0, x1 - 2 * r):
                    self.create_oval(ox, y, ox + 2 * r, y + 2 * r, fill=color, outline="")
            self.create_text(cx, y - 9, text=str(c), fill=T.MUTED, font=("", 11))
            self.create_text(cx, top + plot_h + 14, text=digit,
                             fill=T.TEXT if digit != self.highlight else T.WARN,
                             font=("", 13, "bold"))


class Waveform(_Canvas):
    """Recording overview with one marker per detected keystroke."""

    def __init__(self, master, height: int = 150):
        super().__init__(master, height, bg=T.BG)
        self.audio = np.zeros(0, np.float32)
        self.span = 0
        self.markers: list[tuple[int, str, str, bool]] = []   # (sample, text, colour, faint)
        self.placeholder = "No audio yet"

    def set(self, audio: np.ndarray, markers=None, min_span: int = 0):
        self.audio = audio
        self.span = max(len(audio), min_span)
        if markers is not None:
            self.markers = markers
        self.redraw()

    def redraw(self):
        self.delete("all")
        w, h = self.size
        if len(self.audio) == 0:
            self.create_text(w / 2, h / 2, text=self.placeholder, fill=T.FAINT, font=("", 12))
            return
        a, n, span = self.audio, len(self.audio), max(1, self.span)
        cols = int(w * n / span)
        edges = np.linspace(0, n, max(2, cols + 1)).astype(int)
        peaks = np.maximum.reduceat(np.abs(a), edges[:-1]) if n else np.zeros(0)
        peaks = peaks / (peaks.max() + 1e-9)
        mid, amp = (h + 18) / 2, (h - 30) / 2
        color = T.mix(T.BG, T.MUTED, 0.55)
        for x, v in enumerate(peaks):
            v = max(v, 0.01)
            self.create_line(x, mid - v * amp, x, mid + v * amp, fill=color)
        for pos, text, col, faint in self.markers:
            x = pos / span * w
            if faint:
                self.create_line(x, 24, x, h, fill=T.SURFACE_3, dash=(2, 3))
                continue
            self.create_line(x, 22, x, h, fill=col, width=2)
            self.create_text(x, 11, text=text, fill=col, font=("", 12, "bold"))


class LineChart(_Canvas):
    """Accuracy per epoch; hover shows the exact values."""

    def __init__(self, master, height: int = 220):
        super().__init__(master, height)
        self.series: list[tuple[str, list, str]] = []
        self.x_max = 1
        self.empty_text = "Start training to see the learning curve"
        self.hover_x: int | None = None
        self.bind("<Motion>", self._motion)
        self.bind("<Leave>", lambda e: self._set_hover(None))

    def set(self, series: list[tuple[str, list, str]], x_max: int):
        self.series, self.x_max = series, max(1, x_max)
        self.redraw()

    def _geom(self):
        w, h = self.size
        return 44, 30, w - 64, h - 28          # left, top, right, bottom

    def _motion(self, e):
        l, _, r, _ = self._geom()
        if not self.series or not any(v for _, v, _ in self.series):
            return
        epoch = round((e.x - l) / max(1, r - l) * (self.x_max - 1)) + 1
        n = max(len(v) for _, v, _ in self.series)
        self._set_hover(min(max(1, epoch), n))

    def _set_hover(self, epoch):
        if epoch != self.hover_x:
            self.hover_x = epoch
            self.redraw()

    def redraw(self):
        self.delete("all")
        w, h = self.size
        l, t, r, b = self._geom()
        for frac in (0, 0.5, 1):
            y = b - frac * (b - t)
            self.create_line(l, y, r, y, fill=T.BORDER)
            self.create_text(l - 8, y, text=f"{frac:.0%}", fill=T.FAINT, anchor="e", font=("", 10))
        self.create_text(r, b + 14, text="epoch", fill=T.FAINT, anchor="e", font=("", 10))
        if not self.series or not any(v for _, v, _ in self.series):
            self.create_text((l + r) / 2, (t + b) / 2, text=self.empty_text, fill=T.FAINT,
                             font=("", 12))
            return

        def xy(i, v):
            x = l + (i / max(1, self.x_max - 1)) * (r - l)
            return x, b - v * (b - t)

        # legend (top left) – identity is never colour-only
        lx = l
        for name, _, col in self.series:
            self.create_line(lx, 12, lx + 16, 12, fill=col, width=2)
            tid = self.create_text(lx + 22, 12, text=name, fill=T.MUTED, anchor="w", font=("", 11))
            lx = self.bbox(tid)[2] + 18
        for name, values, col in self.series:
            if not values:
                continue
            pts = [c for i, v in enumerate(values) for c in xy(i, v)]
            if len(pts) >= 4:
                self.create_line(*pts, fill=col, width=2, smooth=False)
            ex, ey = xy(len(values) - 1, values[-1])
            self.create_oval(ex - 4, ey - 4, ex + 4, ey + 4, fill=col, outline=T.SURFACE, width=2)
            self.create_text(ex + 8, ey, text=f"{values[-1]:.0%}", fill=T.TEXT, anchor="w",
                             font=("", 11, "bold"))
        if self.hover_x:
            i = self.hover_x - 1
            x, _ = xy(i, 0)
            self.create_line(x, t, x, b, fill=T.FAINT, dash=(2, 2))
            lines = [f"epoch {self.hover_x}"] + [f"{name}: {v[i]:.1%}" for name, v, _ in self.series
                                                  if i < len(v)]
            tx = x + 10 if x < (l + r) / 2 else x - 10
            tid = self.create_text(tx, t + 6, text="\n".join(lines), fill=T.TEXT,
                                   anchor="nw" if x < (l + r) / 2 else "ne", font=("", 11))
            x0, y0, x1, y1 = self.bbox(tid)
            bg = self.create_rectangle(x0 - 8, y0 - 6, x1 + 8, y1 + 6, fill=T.SURFACE_2,
                                       outline=T.BORDER)
            self.tag_lower(bg, tid)


class ConfusionMatrix(_Canvas):
    """Rows = true digit, columns = predicted digit. Hover for details."""

    def __init__(self, master, height: int = 330):
        super().__init__(master, height)
        self.matrix: np.ndarray | None = None
        self.labels: list[str] = []
        self.hover: tuple[int, int] | None = None
        self.bind("<Motion>", self._motion)
        self.bind("<Leave>", lambda e: self._set_hover(None))

    def set(self, matrix, labels):
        self.matrix = None if matrix is None else np.asarray(matrix)
        self.labels = labels
        self.redraw()

    def _geom(self):
        w, h = self.size
        n = max(1, len(self.labels))
        cell = max(10, min((w - 60) / n, (h - 56) / n))
        x0 = (w - cell * n) / 2 + 14
        return x0, 30, cell, n

    def _motion(self, e):
        if self.matrix is None:
            return
        x0, y0, cell, n = self._geom()
        c, r = int((e.x - x0) // cell), int((e.y - y0) // cell)
        self._set_hover((r, c) if 0 <= r < n and 0 <= c < n else None)

    def _set_hover(self, rc):
        if rc != self.hover:
            self.hover = rc
            self.redraw()

    def redraw(self):
        self.delete("all")
        w, h = self.size
        if self.matrix is None:
            self.create_text(w / 2, h / 2, text="No results yet", fill=T.FAINT, font=("", 12))
            return
        x0, y0, cell, n = self._geom()
        rows = self.matrix.sum(1, keepdims=True)
        share = self.matrix / np.maximum(1, rows)
        self.create_text(x0 + cell * n / 2, 12, text="predicted digit →", fill=T.MUTED,
                         font=("", 11))
        self.create_text(x0 - 34, y0 + cell * n / 2, text="true digit →", fill=T.MUTED,
                         font=("", 11), angle=90)
        for i, lab in enumerate(self.labels):
            self.create_text(x0 + (i + 0.5) * cell, y0 + n * cell + 12, text=lab, fill=T.MUTED,
                             font=("", 11))
            self.create_text(x0 - 12, y0 + (i + 0.5) * cell, text=lab, fill=T.MUTED, font=("", 11))
        for r in range(n):
            for c in range(n):
                v = share[r, c]
                fill = T.mix(T.SURFACE_2, T.ACCENT, v ** 0.7) if self.matrix[r, c] else T.SURFACE_2
                gx, gy = x0 + c * cell, y0 + r * cell
                self.create_rectangle(gx + 1, gy + 1, gx + cell - 1, gy + cell - 1, fill=fill,
                                      outline=T.TEXT if self.hover == (r, c) else "")
                if self.matrix[r, c] and cell >= 22:
                    self.create_text(gx + cell / 2, gy + cell / 2, text=str(self.matrix[r, c]),
                                     fill=T.BG if v > 0.6 else T.TEXT, font=("", 10))
        if self.hover:
            r, c = self.hover
            txt = (f"pressed {self.labels[r]} → heard {self.labels[c]}: "
                   f"{self.matrix[r, c]}× ({share[r, c]:.0%} of all {self.labels[r]}s)")
            tid = self.create_text(w / 2, h - 10, text=txt, fill=T.TEXT, font=("", 11))
            bx0, by0, bx1, by1 = self.bbox(tid)
            bg = self.create_rectangle(bx0 - 8, by0 - 4, bx1 + 8, by1 + 4, fill=T.SURFACE_2,
                                       outline=T.BORDER)
            self.tag_lower(bg, tid)
