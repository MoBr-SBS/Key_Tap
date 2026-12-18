"""Regenerate the charts in docs/images from the trained model (models/keystroke_cnn.pt).

Usage:  python docs/make_figures.py   (run from the project root)
"""
import torch, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
c = torch.load("models/keystroke_cnn.pt", weights_only=False); m = c["meta"]
out = "docs/images/"
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#d95f1a", "#1f2328", "#59636e", "#e6e8eb"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "font.family": ["Helvetica", "Arial", "DejaVu Sans"]})

# confusion matrix (row-normalised)
cm = np.array(m["cross_confusion"], float); n = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(6.4, 5.6), dpi=150)
ax.imshow(n, cmap="Blues", vmin=0, vmax=1)
for i in range(10):
    for j in range(10):
        if cm[i, j]:
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=9,
                    color="white" if n[i, j] > 0.55 else INK)
ax.set_xticks(range(10)); ax.set_yticks(range(10))
ax.set_xlabel("Predicted digit"); ax.set_ylabel("Typed digit")
ax.set_title("Cross-session confusion matrix (994 keystrokes)", color=INK, loc="left", pad=12)
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0)
fig.tight_layout(); fig.savefig(out + "confusion_matrix.png"); plt.close(fig)

# per-session honest accuracy
ps = {str(k): v for k, v in m["cross_per_session"].items()}
names = [f"{k[6:8]}.{k[4:6]}. {k[9:11]}:{k[11:13]}" for k in ps]
fig, ax = plt.subplots(figsize=(6.4, 3.0), dpi=150)
y = np.arange(len(ps))[::-1]
ax.barh(y, list(ps.values()), color=BLUE, height=0.55)
for yi, v in zip(y, ps.values()):
    ax.text(v + 0.01, yi, f"{v:.0%}", va="center", color=INK, fontsize=10)
ax.axvline(m["cross_acc"], color=MUTED, ls="--", lw=1)
ax.set_ylim(-0.9, len(ps) - 0.5); ax.text(m["cross_acc"], -0.75, f" overall {m['cross_acc']:.1%}", color=MUTED, fontsize=9)
ax.set_yticks(y, names); ax.set_xlim(0, 1.12); ax.set_xticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
ax.grid(axis="x", color=GRID); ax.set_axisbelow(True); ax.tick_params(length=0)
ax.set_title("Accuracy on a session the model has never heard", color=INK, loc="left")
fig.tight_layout(); fig.savefig(out + "accuracy_per_session.png"); plt.close(fig)

# confidence trade-off
t = np.array(m["confidence_table"])
fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=150)
ax.plot(t[:, 0], t[:, 2], color=BLUE, lw=2, marker="o", ms=6)
ax.plot(t[:, 0], t[:, 1], color=ORANGE, lw=2, marker="o", ms=6)
ax.text(t[-1, 0] + .01, t[-1, 2], "correct among shown", color=INK, va="center", fontsize=9)
ax.text(t[-1, 0] + .01, t[-1, 1], "keystrokes shown", color=INK, va="center", fontsize=9)
ax.set_xlim(.28, .95); ax.set_ylim(.4, 1.02)
ax.set_xticks(t[:, 0], [f"{v:.0%}" for v in t[:, 0]])
ax.set_yticks([.4, .6, .8, 1], ["40%", "60%", "80%", "100%"])
ax.set_xlabel("Minimum confidence"); ax.grid(axis="y", color=GRID); ax.tick_params(length=0)
ax.set_title("Higher threshold: fewer but more reliable predictions", color=INK, loc="left")
fig.tight_layout(); fig.savefig(out + "confidence_tradeoff.png"); plt.close(fig)

# learning curve
h = m["history"]
fig, ax = plt.subplots(figsize=(6.4, 3.0), dpi=150)
e = np.arange(1, len(h["train_acc"]) + 1)
ax.plot(e, h["train_acc"], color=BLUE, lw=2); ax.plot(e, h["val_acc"], color=ORANGE, lw=2)
ax.text(e[-1] + 1, h["train_acc"][-1] - .04, "training", color=INK, fontsize=9)
ax.text(e[-1] + 1, h["val_acc"][-1] + .02, "validation", color=INK, fontsize=9)
ax.set_xlim(1, e[-1] + 14); ax.set_ylim(0, 1.05); ax.set_xlabel("Epoch")
ax.set_yticks([0, .5, 1], ["0%", "50%", "100%"]); ax.grid(axis="y", color=GRID); ax.tick_params(length=0)
ax.set_title("Learning curve of the final model", color=INK, loc="left")
fig.tight_layout(); fig.savefig(out + "learning_curve.png"); plt.close(fig)
print("ok")
