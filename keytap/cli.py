"""Command line interface.

    python -m keytap                 open the app (same as: python main.py)
    python -m keytap train [--epochs 80] [--no-cross]
    python -m keytap recut [SESSION ...] [--min-loudness 25]
    python -m keytap stats
"""
from __future__ import annotations

import argparse

from . import config as C


def _train(args):
    from .training import TrainConfig, run_training

    def emit(kind, p):
        if kind == "log":
            print(p)
        elif kind == "stage":
            print(f"\n=== {p['name']} – {p['detail']} ===")
        elif kind == "epoch" and (p["epoch"] % 10 == 0 or p["epoch"] == p["epochs"]):
            val = f"  val {p['val_acc']:.1%}" if p["val_acc"] is not None else ""
            print(f"  epoch {p['epoch']:3d}/{p['epochs']}  train {p['train_acc']:.1%}{val}")

    r = run_training(TrainConfig(epochs=args.epochs, batch=args.batch, lr=args.lr,
                                 cross_session=not args.no_cross, cpu=args.cpu), emit)
    print("\nConfusion matrix (rows = true digit, columns = predicted)")
    matrix = r.cross_confusion if r.cross_confusion is not None else r.val_confusion
    print("     " + " ".join(f"{l:>4}" for l in r.labels))
    for l, row in zip(r.labels, matrix):
        print(f"{l:>4} " + " ".join(f"{v:>4}" for v in row))
    if r.confidence_table:
        print("\nmin. confidence   shown   correct")
        for level, shown, correct in r.confidence_table:
            print(f"      {level:4.0%}       {shown:5.0%}   "
                  + ("  –" if correct is None else f"{correct:5.0%}"))


def _recut(args):
    from . import dataset as D
    sessions = args.sessions or [s.name for s in D.list_sessions()]
    if not sessions:
        raise SystemExit(f"No sessions in {C.RAW_DIR}")
    for s in sessions:
        print("\n".join(D.recut_session(s, sensitivity_db=args.trigger,
                                        min_peak_db=args.min_loudness,
                                        drop_overlapping=not args.keep_overlap).summary()))
    print("Clips per digit:", D.clip_counts())


def _stats(_):
    from . import dataset as D
    for s in D.list_sessions():
        print(f"{s.name}  {s.duration / 60:5.1f} min  {s.keys:4d} keys  {s.clips:4d} clips")
    counts = D.clip_counts()
    print(f"Total: {sum(counts.values())} clips  {counts}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="keytap", description="KeyTap – acoustic keystroke "
                                 "recognition. Without a command the app opens.")
    sub = ap.add_subparsers(dest="cmd")
    t = sub.add_parser("train", help="train the model")
    t.add_argument("--epochs", type=int, default=C.DEFAULT_EPOCHS)
    t.add_argument("--batch", type=int, default=C.DEFAULT_BATCH)
    t.add_argument("--lr", type=float, default=C.DEFAULT_LR)
    t.add_argument("--no-cross", action="store_true", help="skip the honest cross-session test")
    t.add_argument("--cpu", action="store_true", help="do not use the GPU")
    r = sub.add_parser("recut", help="cut raw sessions into clips again")
    r.add_argument("sessions", nargs="*")
    r.add_argument("--trigger", type=float, default=C.DEFAULT_SENSITIVITY_DB)
    r.add_argument("--min-loudness", type=float, default=C.DEFAULT_MIN_PEAK_DB)
    r.add_argument("--keep-overlap", action="store_true")
    sub.add_parser("stats", help="show the dataset")
    args = ap.parse_args(argv)

    if args.cmd == "train":
        _train(args)
    elif args.cmd == "recut":
        _recut(args)
    elif args.cmd == "stats":
        _stats(args)
    else:
        from .ui.app import run
        run()
