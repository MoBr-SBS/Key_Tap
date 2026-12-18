"""The "HEARD" box shared by both detect modes: result text, expected digits, score."""
from __future__ import annotations

import customtkinter as ctk

from ...compare import UNSURE, compare
from .. import theme as T
from ..widgets import secondary_button

KIND_COLOR = {"ok": T.GOOD, "wrong": T.BAD, "unsure": T.WARN, "missed": T.FAINT,
              "plain": T.TEXT}


class ResultPanel(ctk.CTkFrame):
    def __init__(self, master, on_change):
        super().__init__(master, fg_color="transparent")
        self.on_change = on_change
        self.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(self, text="HEARD", font=T.font(11, "bold"), text_color=T.MUTED,
                     anchor="w").grid(row=0, column=0, sticky="w")
        self.out = ctk.CTkTextbox(self, height=64, font=T.mono(34, "bold"), fg_color=T.BG,
                                  corner_radius=10, wrap="char", activate_scrollbars=False)
        self.out.grid(row=1, column=0, sticky="ew", pady=(4, 0))
        for kind, col in KIND_COLOR.items():
            self.out.tag_config(kind, foreground=col)
        self.out.tag_config("missed", foreground=T.FAINT, overstrike=True)
        self.out.configure(state="disabled")

        row = ctk.CTkFrame(self, fg_color="transparent")
        row.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        row.grid_columnconfigure(0, weight=1)
        self.expected = ctk.CTkEntry(row, placeholder_text="What did you type? Enter the digits "
                                     "to check the result (optional)", font=T.mono(15),
                                     height=38, fg_color=T.BG, border_color=T.BORDER,
                                     corner_radius=10)
        self.expected.grid(row=0, column=0, sticky="ew")
        self.expected.bind("<KeyRelease>", lambda e: self.on_change())
        secondary_button(row, "Clear", self.clear).grid(row=0, column=1, padx=(8, 0))
        self.score = ctk.CTkLabel(self, text="", font=T.font(14, "bold"), text_color=T.TEXT,
                                  anchor="w", justify="left")
        self.score.grid(row=3, column=0, sticky="w", pady=(10, 0))
        self.hint = ctk.CTkLabel(self, text="", font=T.font(12), text_color=T.WARN, anchor="w",
                                 justify="left")
        self.hint.grid(row=4, column=0, sticky="w")

    def clear(self):
        self.expected.delete(0, "end")
        self.on_change()

    def show(self, pred: str, too_many_hint: str) -> list[bool | None]:
        """Display the predicted digits; returns per-digit correctness (None = unknown)."""
        expected = "".join(ch for ch in self.expected.get() if ch.isdigit())
        n_unsure = pred.count(UNSURE)
        status: list[bool | None] = [None] * len(pred)
        hint = ""
        self.out.configure(state="normal")
        self.out.delete("1.0", "end")
        if expected:
            cmp = compare(expected, pred)
            status = cmp.status
            for text, kind in cmp.segments:
                self.out.insert("end", text, kind)
            self.score.configure(text=f"{cmp.correct} of {cmp.expected_len} digits correct  "
                                      f"·  {cmp.accuracy:.0%}",
                                 text_color=T.GOOD if cmp.accuracy >= 0.8 else T.TEXT)
            if cmp.predicted_len > cmp.expected_len:
                hint = (f"{cmp.predicted_len} keystrokes heard but {cmp.expected_len} typed → "
                        + too_many_hint)
            elif cmp.predicted_len < cmp.expected_len:
                hint = (f"Only {cmp.predicted_len} of {cmp.expected_len} keystrokes heard → "
                        "lower the minimum loudness")
        else:
            for ch in pred:
                self.out.insert("end", ch, "unsure" if ch == UNSURE else "plain")
            if not pred:
                self.out.insert("end", "–", "missed")
            text = (f"{len(pred)} keystrokes" + (f" · {n_unsure} uncertain" if n_unsure else "")
                    if pred else "")
            self.score.configure(text=text, text_color=T.TEXT)
        self.out.configure(state="disabled")
        self.hint.configure(text=hint)
        return status
