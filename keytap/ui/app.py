"""Main window: sidebar navigation + the four pages."""
from __future__ import annotations

import tkinter as tk

import customtkinter as ctk

from .. import __version__
from .. import config as C
from .. import dataset as D
from ..audio import default_input_device, input_devices
from ..model import Predictor
from . import theme as T
from .page_dataset import DatasetPage
from .detect import DetectPage
from .page_record import RecordPage
from .page_train import TrainPage

PAGES = (("record", RecordPage), ("dataset", DatasetPage), ("train", TrainPage),
         ("detect", DetectPage))


class KeyTapApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("KeyTap – acoustic keystroke recognition")
        self.geometry("1380x900")
        self.minsize(1200, 800)
        T.apply(self)

        self._busy = 0
        self.devices = input_devices()
        self.mic_var = tk.StringVar(value=self._default_mic_label())
        self.predictor: Predictor | None = None
        self.model_error = ""
        self._load_model()

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self._build_sidebar()
        self.content = ctk.CTkFrame(self, fg_color="transparent")
        self.content.grid(row=0, column=1, sticky="nsew", padx=28, pady=24)
        self.content.grid_columnconfigure(0, weight=1)
        self.content.grid_rowconfigure(0, weight=1)

        self.pages: dict[str, ctk.CTkFrame] = {}
        for key, cls in PAGES:
            page = cls(self.content, self)
            page.grid(row=0, column=0, sticky="nsew")
            self.pages[key] = page
        self.show("detect" if self.predictor else "record")
        self._update_footer()

        self.bind_all("<KeyPress>", self._key_down, add="+")
        self.bind_all("<KeyRelease>", self._key_up, add="+")
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # -------------------------------------------------------------- sidebar
    def _build_sidebar(self):
        bar = ctk.CTkFrame(self, fg_color=T.SIDEBAR, corner_radius=0, width=230)
        bar.grid(row=0, column=0, sticky="nsw")
        bar.grid_propagate(False)
        brand = ctk.CTkFrame(bar, fg_color="transparent")
        brand.pack(fill="x", padx=20, pady=(26, 30))
        ctk.CTkLabel(brand, text="⌨  KeyTap", font=T.font(22, "bold"), text_color=T.TEXT
                     ).pack(anchor="w")
        ctk.CTkLabel(brand, text="Acoustic keystroke recognition", font=T.font(12),
                     text_color=T.MUTED).pack(anchor="w")

        self.nav: dict[str, ctk.CTkButton] = {}
        for key, cls in PAGES:
            btn = ctk.CTkButton(bar, text=f"  {cls.icon}   {cls.title}", anchor="w", height=42,
                                corner_radius=10, font=T.font(14), fg_color="transparent",
                                hover_color=T.SURFACE_2, text_color=T.MUTED,
                                command=lambda k=key: self.show(k))
            btn.pack(fill="x", padx=12, pady=2)
            self.nav[key] = btn

        steps = ctk.CTkFrame(bar, fg_color="transparent")
        steps.pack(fill="x", padx=20, pady=(26, 0))
        ctk.CTkLabel(steps, text="WORKFLOW", font=T.font(11, "bold"), text_color=T.FAINT
                     ).pack(anchor="w", pady=(0, 6))
        for n, text in enumerate(("Record typing sessions", "Check your dataset",
                                  "Train the model", "Test it live"), 1):
            ctk.CTkLabel(steps, text=f"{n}. {text}", font=T.font(12), text_color=T.MUTED
                         ).pack(anchor="w")

        footer = ctk.CTkFrame(bar, fg_color=T.SURFACE, corner_radius=12)
        footer.pack(side="bottom", fill="x", padx=12, pady=16)
        self.footer_data = ctk.CTkLabel(footer, text="", font=T.font(12), text_color=T.MUTED,
                                        anchor="w", justify="left")
        self.footer_data.pack(fill="x", padx=12, pady=(10, 0))
        self.footer_model = ctk.CTkLabel(footer, text="", font=T.font(12), text_color=T.MUTED,
                                         anchor="w", justify="left", wraplength=180)
        self.footer_model.pack(fill="x", padx=12)
        self.footer_msg = ctk.CTkLabel(footer, text=f"v{__version__}", font=T.font(11),
                                       text_color=T.FAINT, anchor="w", justify="left",
                                       wraplength=180)
        self.footer_msg.pack(fill="x", padx=12, pady=(4, 10))

    def show(self, key: str):
        current = getattr(self, "current", None)
        if current and current != key and self._capturing_audio():
            self.flash("Stop the recording first.")
            return
        self.current = key
        for k, btn in self.nav.items():
            active = k == key
            btn.configure(fg_color=T.SURFACE_2 if active else "transparent",
                          text_color=T.TEXT if active else T.MUTED)
        page = self.pages[key]
        page.tkraise()
        page.on_show()

    def flash(self, text: str, color: str = T.WARN):
        self.footer_msg.configure(text=text, text_color=color)
        self.after(3000, lambda: self.footer_msg.configure(text=f"v{__version__}",
                                                           text_color=T.FAINT))

    def _update_footer(self):
        counts = D.clip_counts()
        self.footer_data.configure(text=f"{sum(counts.values())} clips · "
                                        f"{len(D.list_sessions())} sessions")
        if self.predictor is None:
            self.footer_model.configure(text=self.model_error or "No model trained yet",
                                        text_color=T.WARN)
        elif self.predictor.cross_acc is not None:
            self.footer_model.configure(text=f"Model ready · honest {self.predictor.cross_acc:.0%}",
                                        text_color=T.GOOD)
        else:
            self.footer_model.configure(text="Model ready", text_color=T.GOOD)

    # ------------------------------------------------------------ shared state
    def _default_mic_label(self) -> str:
        if not self.devices:
            return "No microphone found"
        default = default_input_device()
        for i, name in self.devices:
            if i == default:
                return name
        return self.devices[0][1]

    def mic_menu(self, master) -> ctk.CTkOptionMenu:
        names = [n for _, n in self.devices] or ["No microphone found"]
        return ctk.CTkOptionMenu(master, values=names, variable=self.mic_var, height=34,
                                 corner_radius=10, fg_color=T.SURFACE_2,
                                 button_color=T.SURFACE_3, button_hover_color=T.FAINT,
                                 dropdown_fg_color=T.SURFACE_2, font=T.font(13))

    def selected_mic(self) -> int | None:
        for i, name in self.devices:
            if name == self.mic_var.get():
                return i
        return None

    def _load_model(self):
        self.predictor, self.model_error = None, ""
        if C.MODEL_PATH.exists():
            try:
                self.predictor = Predictor(C.MODEL_PATH)
            except Exception as e:  # noqa: BLE001
                self.model_error = f"Model could not be loaded: {e}"

    def model_changed(self):
        self._load_model()
        self.pages["detect"].model_changed()
        self._update_footer()
        self.flash("New model loaded.", T.GOOD)

    def data_changed(self):
        self.pages["dataset"].refresh()
        self._update_footer()

    def set_busy(self, busy: bool):
        self._busy = max(0, self._busy + (1 if busy else -1))

    def _capturing_audio(self) -> bool:
        return self.pages["record"].recording or self.pages["detect"].listening

    # ------------------------------------------------------------------ keys
    def _key_down(self, event):
        return self.pages["record"].key_down(event)

    def _key_up(self, event):
        self.pages["record"].key_up(event)

    def _on_close(self):
        rec, det, train = self.pages["record"], self.pages["detect"], self.pages["train"]
        if rec.mic:
            rec.mic.stop()
        det.stop_all()
        if train.running:
            train._stop.set()
        self.destroy()


def run():
    app = KeyTapApp()
    app.mainloop()
