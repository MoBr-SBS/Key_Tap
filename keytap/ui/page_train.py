"""Train page: train the model in the background and show honest results."""
from __future__ import annotations

import queue
import threading

import customtkinter as ctk

from .. import config as C
from .. import training as TR
from . import theme as T
from .widgets import (Card, ConfusionMatrix, LabeledSlider, LineChart, LogBox, StatTile,
                      page_header, primary_button, switch)


class TrainPage(ctk.CTkFrame):
    title = "Train"
    icon = "◆"

    def __init__(self, master, app):
        super().__init__(master, fg_color="transparent")
        self.app = app
        self._q: queue.Queue = queue.Queue()
        self._stop: threading.Event | None = None
        self._thread: threading.Thread | None = None
        self._curve: dict[str, list] = {"train": [], "val": []}
        self._build()
        self.show_result(TR.load_result(C.MODEL_PATH))

    # ------------------------------------------------------------------ UI
    def _build(self):
        self.grid_columnconfigure(0, weight=2)
        self.grid_columnconfigure(1, weight=3)
        page_header(self, "Train model",
                    "Teach the network what each key sounds like. The honest test shows how "
                    "well it works on a recording it has never heard."
                    ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 16))

        left = ctk.CTkFrame(self, fg_color="transparent")
        left.grid(row=1, column=0, sticky="nsew", padx=(0, 12))
        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(2, weight=1)
        self.grid_rowconfigure(1, weight=1)

        settings = Card(left, "Training")
        settings.grid(row=0, column=0, sticky="ew")
        s = settings.body
        self.epochs = LabeledSlider(s, "Epochs", 10, 200, C.DEFAULT_EPOCHS, "{:.0f}", steps=19,
                                    hint="Passes over the data. 80 is a good default.")
        self.epochs.pack(fill="x", pady=(0, 10))
        sw, self.cross = switch(s, "Honest test across sessions", True)
        sw.pack(anchor="w")
        ctk.CTkLabel(s, text="Trains one extra model per session (takes longer).",
                     font=T.font(11), text_color=T.FAINT).pack(anchor="w", pady=(0, 10))
        adv = ctk.CTkFrame(s, fg_color="transparent")
        adv.pack(fill="x", pady=(0, 12))
        ctk.CTkLabel(adv, text="Batch size", font=T.font(12), text_color=T.MUTED
                     ).grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(adv, text="Learning rate", font=T.font(12), text_color=T.MUTED
                     ).grid(row=0, column=1, sticky="w", padx=(12, 0))
        self.batch = ctk.CTkSegmentedButton(adv, values=["16", "32", "64"],
                                            selected_color=T.ACCENT,
                                            selected_hover_color=T.ACCENT_HOVER)
        self.batch.set(str(C.DEFAULT_BATCH))
        self.batch.grid(row=1, column=0, sticky="w")
        self.lr = ctk.CTkSegmentedButton(adv, values=["0.0005", "0.001", "0.002"],
                                         selected_color=T.ACCENT,
                                         selected_hover_color=T.ACCENT_HOVER)
        self.lr.set("0.001")
        self.lr.grid(row=1, column=1, sticky="w", padx=(12, 0))
        self.start_btn = primary_button(s, "▶  Start training", self.toggle)
        self.start_btn.pack(fill="x")

        progress = Card(left, "Progress")
        progress.grid(row=1, column=0, sticky="ew", pady=(12, 0))
        p = progress.body
        self.stage_lbl = ctk.CTkLabel(p, text="Idle", font=T.font(13, "bold"),
                                      text_color=T.TEXT, anchor="w")
        self.stage_lbl.pack(fill="x")
        self.detail_lbl = ctk.CTkLabel(p, text="", font=T.font(12), text_color=T.MUTED,
                                       anchor="w")
        self.detail_lbl.pack(fill="x")
        self.bar = ctk.CTkProgressBar(p, height=10, corner_radius=5, fg_color=T.SURFACE_3,
                                      progress_color=T.ACCENT)
        self.bar.set(0)
        self.bar.pack(fill="x", pady=(8, 0))

        log = Card(left, "Log")
        log.grid(row=2, column=0, sticky="nsew", pady=(12, 0))
        self.log = LogBox(log.body)
        self.log.pack(fill="both", expand=True)

        right = ctk.CTkFrame(self, fg_color="transparent")
        right.grid(row=1, column=1, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(2, weight=1)

        tiles = ctk.CTkFrame(right, fg_color="transparent")
        tiles.grid(row=0, column=0, sticky="ew")
        for i in range(3):
            tiles.grid_columnconfigure(i, weight=1, uniform="t")
        self.t_honest = StatTile(tiles, "Honest accuracy", note="on sessions it never heard")
        self.t_val = StatTile(tiles, "Validation", note="same sessions – optimistic")
        self.t_data = StatTile(tiles, "Training data")
        for i, t in enumerate((self.t_honest, self.t_val, self.t_data)):
            t.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else 12, 0))

        chart = Card(right, "Learning curve")
        chart.grid(row=1, column=0, sticky="ew", pady=(12, 0))
        self.chart = LineChart(chart.body, height=190)
        self.chart.pack(fill="x")

        bottom = ctk.CTkFrame(right, fg_color="transparent")
        bottom.grid(row=2, column=0, sticky="nsew", pady=(12, 0))
        bottom.grid_columnconfigure(0, weight=3)
        bottom.grid_columnconfigure(1, weight=2)
        bottom.grid_rowconfigure(0, weight=1)
        cm = Card(bottom, "Which digits get confused?")
        cm.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        self.cm_note = ctk.CTkLabel(cm.body, text="", font=T.font(11), text_color=T.FAINT,
                                    anchor="w")
        self.cm_note.pack(fill="x")
        self.matrix = ConfusionMatrix(cm.body, height=300)
        self.matrix.pack(fill="both", expand=True)

        conf = Card(bottom, "How much to trust the confidence",
                    "From the honest test: hide guesses below a level and see how many "
                    "remaining ones are right.")
        conf.grid(row=0, column=1, sticky="nsew")
        self.conf_frame = conf.body

    # ------------------------------------------------------------ results
    def show_result(self, r: TR.TrainResult | None):
        if r is None:
            has_model = C.MODEL_PATH.exists()
            self.t_honest.set("–", "train with ≥ 2 sessions")
            self.t_val.set("–")
            self.t_data.set("–", "existing model without report" if has_model else "no model yet")
            self.chart.set([], 1)
            self.matrix.set(None, [])
            self.cm_note.configure(text="")
            self._conf_table([])
            return
        if r.cross_acc is not None:
            self.t_honest.set(f"{r.cross_acc:.0%}", " · ".join(
                f"{s[-6:-4]}:{s[-4:-2]} → {a:.0%}" for s, a in r.cross_per_session.items()),
                color=T.TEXT)
        else:
            self.t_honest.set("–", "needs ≥ 2 sessions and the switch turned on")
        self.t_val.set(f"{r.val_acc:.0%}")
        self.t_data.set(str(sum(r.counts.values())),
                        f"clips · {len(r.sessions)} session(s) · {r.trained_at.replace('T', ' ')}")
        self.chart.set([("Training", r.history.get("train_acc", []), T.SERIES_1),
                        ("Validation", r.history.get("val_acc", []), T.SERIES_2)],
                       len(r.history.get("train_acc", [])))
        if r.cross_confusion is not None:
            self.matrix.set(r.cross_confusion, r.labels)
            self.cm_note.configure(text="Honest test – every clip from a session the model never heard.")
        else:
            self.matrix.set(r.val_confusion, r.labels)
            self.cm_note.configure(text="Validation clips (same sessions as training).")
        self._conf_table(r.confidence_table)

    def _conf_table(self, rows):
        for w in self.conf_frame.winfo_children():
            w.destroy()
        if not rows:
            ctk.CTkLabel(self.conf_frame, text="Available after an honest test.",
                         font=T.font(12), text_color=T.FAINT).pack(anchor="w", pady=8)
            return
        g = ctk.CTkFrame(self.conf_frame, fg_color="transparent")
        g.pack(fill="x", pady=(4, 0))
        for c, head in enumerate(("Min. confidence", "Shown", "Correct")):
            g.grid_columnconfigure(c, weight=1)
            ctk.CTkLabel(g, text=head, font=T.font(11, "bold"), text_color=T.MUTED
                         ).grid(row=0, column=c, sticky="w", pady=(0, 6))
        for i, (level, shown, correct) in enumerate(rows, 1):
            is_default = round(level * 100) == C.DEFAULT_MIN_CONFIDENCE
            color = T.TEXT if not is_default else T.ACCENT
            ctk.CTkLabel(g, text=f"{level:.0%}" + ("  (app)" if is_default else ""),
                         font=T.font(12), text_color=color).grid(row=i, column=0, sticky="w")
            ctk.CTkLabel(g, text=f"{shown:.0%}", font=T.font(12), text_color=color
                         ).grid(row=i, column=1, sticky="w")
            ctk.CTkLabel(g, text="–" if correct is None else f"{correct:.0%}", font=T.font(12),
                         text_color=color).grid(row=i, column=2, sticky="w")

    # ------------------------------------------------------------ training
    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def toggle(self):
        if self.running:
            self._stop.set()
            self.start_btn.configure(state="disabled", text="Stopping …")
            return
        cfg = TR.TrainConfig(epochs=int(self.epochs.get()), batch=int(self.batch.get()),
                             lr=float(self.lr.get()), cross_session=self.cross.get())
        self._stop = threading.Event()
        self._curve = {"train": [], "val": []}
        self.log.write(f"— Training started: {cfg.epochs} epochs, batch {cfg.batch}, "
                       f"lr {cfg.lr}, honest test {'on' if cfg.cross_session else 'off'}")
        self.start_btn.configure(text="■  Stop training", fg_color=T.SURFACE_3,
                                 hover_color=T.FAINT)
        self.app.set_busy(True)

        def emit(kind, payload):
            self._q.put((kind, payload))

        def work():
            try:
                emit("done", TR.run_training(cfg, emit, self._stop))
            except TR.TrainingCancelled:
                emit("cancelled", None)
            except Exception as e:  # noqa: BLE001
                emit("error", str(e))

        self._thread = threading.Thread(target=work, daemon=True)
        self._thread.start()
        self._poll()

    def _poll(self):
        finished = False
        while not self._q.empty():
            kind, p = self._q.get_nowait()
            if kind == "log":
                self.log.write(p)
            elif kind == "stage":
                self._curve = {"train": [], "val": []}
                self.stage_lbl.configure(text=p["name"])
                self.detail_lbl.configure(text=p["detail"])
            elif kind == "epoch":
                self._curve["train"].append(p["train_acc"])
                if p["val_acc"] is not None:
                    self._curve["val"].append(p["val_acc"])
                done = (p["stage"] - 1 + p["epoch"] / p["epochs"]) / p["stages"]
                self.bar.set(done)
                self.detail_lbl.configure(text=f"Epoch {p['epoch']}/{p['epochs']} · "
                                               f"training accuracy {p['train_acc']:.0%} · "
                                               f"{done:.0%} overall")
                series = [("Training", self._curve["train"], T.SERIES_1)]
                if self._curve["val"]:
                    series.append(("Validation", self._curve["val"], T.SERIES_2))
                self.chart.set(series, p["epochs"])
            elif kind == "done":
                self.show_result(p)
                self.stage_lbl.configure(text="Finished")
                self.bar.set(1)
                self.app.model_changed()
                finished = True
            elif kind == "cancelled":
                self.log.write("Training stopped – the previous model was kept.")
                self.stage_lbl.configure(text="Stopped")
                finished = True
            elif kind == "error":
                self.log.write(f"⚠ {p}")
                self.stage_lbl.configure(text="Failed")
                finished = True
        if finished:
            self.start_btn.configure(state="normal", text="▶  Start training",
                                     fg_color=T.ACCENT, hover_color=T.ACCENT_HOVER)
            self.app.set_busy(False)
            return
        self.after(100, self._poll)

    def on_show(self):
        pass
