"""Zoomable waveform with clickable keystroke markers.

Mouse
    wheel / pinch ........ zoom around the cursor
    shift + wheel ........ scroll left / right (trackpad: swipe sideways)
    drag ................. scroll
    click on a marker .... select it
    double-click ......... add a keystroke at this position
    overview bar (bottom)  click or drag to jump
Keys (after clicking into the waveform)
    ← / → ................ previous / next keystroke
    Delete / Backspace ... delete or restore the selected keystroke
    Space ................ play the selected keystroke
    + / − / 0 ............ zoom in / out / show everything
"""
from __future__ import annotations

import tkinter as tk
from dataclasses import dataclass

import numpy as np

from .. import config as C
from . import theme as T

TOP = 24          # label strip above the waveform
AXIS = 18         # time axis below the waveform
MINI = 34         # overview bar at the bottom
MIN_VIEW = 0.05   # seconds – maximum zoom


@dataclass
class Marker:
    position: int           # sample index
    text: str               # label drawn above the line
    color: str
    style: str = "normal"   # normal | hidden | deleted


def _nice_step(seconds: float, target: int = 8) -> float:
    for step in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300):
        if seconds / step <= target:
            return step
    return 600


class WaveEditor(tk.Canvas):
    def __init__(self, master, height: int = 250, on_select=None, on_toggle=None,
                 on_add=None, on_play=None):
        super().__init__(master, height=height, bg=T.BG, highlightthickness=1,
                         highlightbackground=T.BG, highlightcolor=T.ACCENT, bd=0,
                         takefocus=True, cursor="crosshair")
        self.on_select, self.on_toggle = on_select, on_toggle
        self.on_add, self.on_play = on_add, on_play
        self.sr = C.SAMPLE_RATE
        self.audio = np.zeros(0, np.float32)
        self.overview = np.zeros(0, np.float32)
        self.scale = 1.0
        self.markers: list[Marker] = []
        self.selected: int | None = None
        self.view0, self.view_len = 0, 1
        self.hover_x: int | None = None
        self.placeholder = "No audio yet"
        self._press: tuple[int, int, str] | None = None   # (x, view0 at press, area)
        self._dragged = False

        self.bind("<Configure>", lambda e: self.redraw())
        self.bind("<ButtonPress-1>", self._down)
        self.bind("<B1-Motion>", self._drag)
        self.bind("<ButtonRelease-1>", self._up)
        self.bind("<Double-Button-1>", self._double)
        self.bind("<Motion>", self._motion)
        self.bind("<Leave>", lambda e: self._set_hover(None))
        self.bind("<MouseWheel>", self._wheel)
        self.bind("<Shift-MouseWheel>", lambda e: self._wheel(e, pan=True))
        self.bind("<Button-4>", lambda e: self._zoom_at(e.x, 1 / 1.25))   # Linux
        self.bind("<Button-5>", lambda e: self._zoom_at(e.x, 1.25))
        for key in ("<Delete>", "<BackSpace>"):
            self.bind(key, lambda e: self._toggle_selected())
        self.bind("<Left>", lambda e: self.step(-1))
        self.bind("<Right>", lambda e: self.step(1))
        self.bind("<space>", lambda e: self.on_play and self.on_play())
        for key in ("<plus>", "<equal>", "<KP_Add>"):
            self.bind(key, lambda e: self.zoom(1 / 1.5))
        for key in ("<minus>", "<KP_Subtract>"):
            self.bind(key, lambda e: self.zoom(1.5))
        self.bind("<Key-0>", lambda e: self.fit())

    # ------------------------------------------------------------- data
    @property
    def size(self):
        return max(10, self.winfo_width()), max(10, self.winfo_height())

    def set_audio(self, audio: np.ndarray, keep_view: bool = False):
        self.audio = audio
        n = len(audio)
        if n:
            bins = min(n, 4000)
            edges = np.linspace(0, n, bins + 1).astype(int)
            self.overview = np.maximum.reduceat(np.abs(audio), edges[:-1])
            self.scale = float(self.overview.max()) + 1e-9
        else:
            self.overview = np.zeros(0, np.float32)
        if not keep_view:
            self.selected = None
            self.fit(redraw=False)
        self._clamp()
        self.redraw()

    def set_markers(self, markers: list[Marker], selected: int | None = None):
        self.markers = markers
        self.selected = selected if selected is not None and selected < len(markers) else None
        self.redraw()

    # ------------------------------------------------------------ view
    def fit(self, redraw: bool = True):
        self.view0, self.view_len = 0, max(1, len(self.audio))
        if redraw:
            self.redraw()

    def _clamp(self):
        n = max(1, len(self.audio))
        self.view_len = int(min(max(self.view_len, MIN_VIEW * self.sr), n))
        self.view0 = int(min(max(self.view0, 0), n - self.view_len))

    def zoom(self, factor: float, center: int | None = None):
        if center is None:
            center = (self.markers[self.selected].position if self.selected is not None
                      else self.view0 + self.view_len // 2)
        rel = (center - self.view0) / self.view_len
        self.view_len = int(self.view_len * factor)
        self._clamp()
        self.view0 = int(center - rel * self.view_len)
        self._clamp()
        self.redraw()

    def _zoom_at(self, x: int, factor: float):
        self.zoom(factor, self._x_to_sample(x))

    def show_sample(self, pos: int):
        """Scroll (and zoom in if everything is shown) so that `pos` is visible."""
        if self.view_len >= len(self.audio) and len(self.audio) > 6 * self.sr:
            self.view_len = 4 * self.sr
        if not (self.view0 + 0.1 * self.view_len < pos < self.view0 + 0.9 * self.view_len):
            self.view0 = pos - self.view_len // 2
        self._clamp()
        self.redraw()

    def select(self, idx: int | None, notify: bool = False, scroll: bool = True):
        self.selected = idx
        if idx is not None and scroll:
            self.show_sample(self.markers[idx].position)
        else:
            self.redraw()
        if notify and self.on_select:
            self.on_select(idx)

    def step(self, direction: int):
        if not self.markers:
            return
        if self.selected is None:
            centre = self.view0 + self.view_len // 2
            order = [i for i, m in enumerate(self.markers) if
                     (m.position >= centre if direction > 0 else m.position <= centre)]
            idx = (order[0] if direction > 0 else order[-1]) if order else None
        else:
            idx = min(max(self.selected + direction, 0), len(self.markers) - 1)
        if idx is not None:
            self.select(idx, notify=True)

    # ------------------------------------------------------------ geometry
    def _wave_box(self):
        w, h = self.size
        return 0, TOP, w, h - AXIS - MINI           # left, top, right, bottom

    def _x_to_sample(self, x: float) -> int:
        w, _ = self.size
        return int(self.view0 + x / w * self.view_len)

    def _sample_to_x(self, s: float) -> float:
        w, _ = self.size
        return (s - self.view0) / self.view_len * w

    def _area(self, y: int) -> str:
        _, h = self.size
        return "mini" if y >= h - MINI else "wave"

    # ------------------------------------------------------------ events
    def _down(self, e):
        self.focus_set()
        self._press = (e.x, self.view0, self._area(e.y))
        self._dragged = False
        if self._press[2] == "mini":
            self._jump(e.x)

    def _drag(self, e):
        if not self._press or not len(self.audio):
            return
        x0, v0, area = self._press
        if area == "mini":
            self._jump(e.x)
            return
        if abs(e.x - x0) > 3:
            self._dragged = True
        if self._dragged:
            w, _ = self.size
            self.view0 = int(v0 - (e.x - x0) / w * self.view_len)
            self._clamp()
            self.redraw()

    def _up(self, e):
        press, self._press = self._press, None
        if not press or press[2] != "wave" or self._dragged or not len(self.audio):
            return
        best, best_d = None, 8.0
        for i, m in enumerate(self.markers):
            d = abs(self._sample_to_x(m.position) - e.x)
            if d < best_d:
                best, best_d = i, d
        self.select(best, notify=True, scroll=False)

    def _double(self, e):
        if self._area(e.y) == "wave" and len(self.audio) and self.on_add:
            self.on_add(self._x_to_sample(e.x))

    def _jump(self, x):
        w, _ = self.size
        self.view0 = int(x / w * len(self.audio) - self.view_len / 2)
        self._clamp()
        self.redraw()

    def _wheel(self, e, pan: bool = False):
        if not len(self.audio) or e.delta == 0:
            return
        if pan:
            self.view0 -= int(np.sign(e.delta) * 0.1 * self.view_len)
            self._clamp()
            self.redraw()
        else:
            self._zoom_at(e.x, 1 / 1.15 if e.delta > 0 else 1.15)

    def _motion(self, e):
        self._set_hover(e.x if self._area(e.y) == "wave" else None)

    def _set_hover(self, x):
        if x != self.hover_x:
            self.hover_x = x
            self.redraw()

    def _toggle_selected(self):
        if self.selected is not None and self.on_toggle:
            self.on_toggle(self.selected)

    # ------------------------------------------------------------ drawing
    def redraw(self):
        self.delete("all")
        w, h = self.size
        l, t, r, b = self._wave_box()
        n = len(self.audio)
        if n == 0:
            self.create_text(w / 2, h / 2, text=self.placeholder, fill=T.FAINT, font=("", 12))
            return
        sr = self.sr

        # selected clip region (what the model actually looks at)
        if self.selected is not None:
            pos = self.markers[self.selected].position
            x0 = self._sample_to_x(pos - C.CLIP_PRE * sr)
            x1 = self._sample_to_x(pos - C.CLIP_PRE * sr + C.CLIP_LEN * sr)
            self.create_rectangle(x0, t, max(x1, x0 + 2), b, fill=T.SURFACE_2, outline="")

        # waveform (peak per pixel column)
        a = self.audio[self.view0:self.view0 + self.view_len]
        cols = max(2, int(w))
        edges = np.linspace(0, len(a), cols + 1).astype(int)
        edges = np.minimum(edges, len(a) - 1)
        peaks = np.maximum.reduceat(np.abs(a), edges[:-1]) / self.scale
        mid, amp = (t + b) / 2, (b - t) / 2 - 4
        color = T.mix(T.BG, T.MUTED, 0.6)
        for x, v in enumerate(peaks):
            v = max(float(v), 0.006)
            self.create_line(x, mid - v * amp, x, mid + v * amp, fill=color)

        # markers
        for i, m in enumerate(self.markers):
            x = self._sample_to_x(m.position)
            if x < -20 or x > w + 20:
                continue
            sel = i == self.selected
            if m.style == "deleted":
                self.create_line(x, t, x, b, fill=T.mix(T.BG, T.BAD, 0.45), dash=(3, 3))
                self.create_text(x, TOP / 2, text="×", fill=T.mix(T.BG, T.BAD, 0.7),
                                 font=("", 13, "bold"))
            elif m.style == "hidden":
                self.create_line(x, t, x, b, fill=T.SURFACE_3, dash=(2, 3))
                self.create_text(x, TOP / 2, text="·", fill=T.FAINT, font=("", 13, "bold"))
            else:
                self.create_line(x, t, x, b, fill=m.color, width=3 if sel else 2)
                self.create_text(x, TOP / 2, text=m.text, fill=m.color,
                                 font=("", 14 if sel else 12, "bold"))
            if sel:
                self.create_rectangle(x - 11, 1, x + 11, TOP - 1, outline=T.TEXT, width=1)

        # hover cursor
        if self.hover_x is not None:
            hx = self.hover_x
            self.create_line(hx, t, hx, b, fill=T.FAINT)
            self.create_text(hx + 5, t + 4, anchor="nw", fill=T.MUTED, font=("", 10),
                             text=f"{self._x_to_sample(hx) / sr:.2f} s")

        # time axis
        self.create_line(0, b, w, b, fill=T.BORDER)
        start, length = self.view0 / sr, self.view_len / sr
        step = _nice_step(length)
        tick = np.ceil(start / step) * step
        digits = 2 if step < 0.1 else (1 if step < 1 else 0)
        while tick <= start + length:
            x = self._sample_to_x(tick * sr)
            self.create_line(x, b, x, b + 4, fill=T.FAINT)
            self.create_text(x + 2, b + 4, anchor="nw", text=f"{tick:.{digits}f} s",
                             fill=T.FAINT, font=("", 10))
            tick += step

        # overview bar with the visible window
        y0, y1 = h - MINI + 6, h - 2
        self.create_rectangle(0, y0, w, y1, fill=T.SURFACE, outline="")
        ov = self.overview / self.scale
        if len(ov):
            xs = np.linspace(0, w, len(ov), endpoint=False)
            cols = np.minimum((xs).astype(int), int(w) - 1)
            col_peak = np.zeros(int(w))
            np.maximum.at(col_peak, cols, ov)
            ymid, yamp = (y0 + y1) / 2, (y1 - y0) / 2 - 1
            for x, v in enumerate(col_peak):
                if v > 0.01:
                    self.create_line(x, ymid - v * yamp, x, ymid + v * yamp, fill=T.FAINT)
        for m in self.markers:
            if m.style == "normal":
                x = m.position / n * w
                self.create_line(x, y0, x, y0 + 4, fill=m.color)
        vx0, vx1 = self.view0 / n * w, (self.view0 + self.view_len) / n * w
        if vx1 - vx0 < w - 1:
            self.create_rectangle(vx0, y0, max(vx1, vx0 + 3), y1, outline=T.ACCENT, width=2)
