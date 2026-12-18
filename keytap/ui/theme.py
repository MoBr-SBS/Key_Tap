"""Colours, fonts and widget styles – the app's design system."""
from __future__ import annotations

from tkinter import ttk

import customtkinter as ctk

# surfaces (dark theme)
BG = "#0e1015"
SIDEBAR = "#12151b"
SURFACE = "#181b22"
SURFACE_2 = "#20242d"
SURFACE_3 = "#2a2f3a"
BORDER = "#262b35"

# text
TEXT = "#eceef2"
MUTED = "#8b919c"
FAINT = "#5d636e"

# accent & chart series (validated dark-mode categorical slots 1 and 2)
ACCENT = "#338ced"
ACCENT_HOVER = "#2b78cc"
SERIES_1 = "#338ced"      # training accuracy
SERIES_2 = "#e76624"      # validation accuracy

# status – always shown together with a text label, never colour alone
GOOD = "#30c46c"
BAD = "#f0524f"
WARN = "#f2a33a"
RECORD = "#e5484d"
RECORD_HOVER = "#c93c41"

MONO = "Menlo"
RADIUS = 14
PAD = 16


def font(size: int = 13, weight: str = "normal") -> ctk.CTkFont:
    return ctk.CTkFont(size=size, weight=weight)


def mono(size: int = 13, weight: str = "normal") -> ctk.CTkFont:
    return ctk.CTkFont(family=MONO, size=size, weight=weight)


def mix(c1: str, c2: str, t: float) -> str:
    """Blend two hex colours (t=0 -> c1, t=1 -> c2)."""
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b))


def apply(root) -> None:
    ctk.set_appearance_mode("dark")
    root.configure(fg_color=BG)
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure("Treeview", background=SURFACE, fieldbackground=SURFACE, foreground=TEXT,
                    rowheight=30, borderwidth=0, relief="flat", font=("", 12))
    style.configure("Treeview.Heading", background=SURFACE_2, foreground=MUTED,
                    borderwidth=0, relief="flat", font=("", 11, "bold"), padding=(8, 6))
    style.map("Treeview", background=[("selected", SURFACE_3)],
              foreground=[("selected", TEXT)])
    style.map("Treeview.Heading", background=[("active", SURFACE_3)])
    style.layout("Treeview", [("Treeview.treearea", {"sticky": "nswe"})])
