<div align="center">

# ⌨️ KeyTap

### Recognising keystrokes from their sound

*A school project on acoustic side-channel attacks*

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CNN-EE4C2C?logo=pytorch&logoColor=white)
![GUI](https://img.shields.io/badge/GUI-customtkinter-338ced)
![Platform](https://img.shields.io/badge/platform-macOS%20%7C%20Windows%20%7C%20Linux-lightgrey)
![Honest accuracy](https://img.shields.io/badge/honest%20accuracy-89.6%25-30c46c)

</div>

---

Every key on a keyboard sounds slightly different – depending on its position, the
mechanics underneath and the distance to the microphone. **KeyTap** shows that this is
enough for a small neural network to tell which digit key **(0 – 9)** was pressed, using
nothing but a laptop microphone.

The project contains everything needed for the experiment in one desktop app:

| | Step | What happens |
|---|---|---|
| 🎙️ | **Record** | Type digits while KeyTap records. Every keystroke is cut out automatically and labelled with the key you pressed. |
| 📊 | **Dataset** | See how many clips you have per digit and per recording session. |
| 🧠 | **Train** | Train a convolutional neural network and get an *honest* accuracy on recordings it has never heard. |
| 🎯 | **Detect** | Type on a keyboard that is **not even connected** – KeyTap listens and shows what you typed, live or from a recording. |

<p align="center">
  <img src="docs/images/screenshots/detect-live.png" width="90%" alt="KeyTap detecting typed digits live">
  <br><sub><i>Live detection: the keyboard is not connected – KeyTap heard “22368” and got all five digits right.</i></sub>
</p>

## Results

With **994 keystrokes** from **4 recording sessions** (≈ 100 per digit), the model
recognises **89.6 %** of the keystrokes in a session it was *not* trained on.
Guessing randomly would give 10 %.

<p align="center">
  <img src="docs/images/confusion_matrix.png" width="49%" alt="Confusion matrix">
  <img src="docs/images/confidence_tradeoff.png" width="49%" alt="Confidence trade-off">
</p>

Almost all mistakes are **neighbouring keys** (5 ↔ 6, 8 ↔ 9, 1 ↔ 2): keys that are
close together sound alike. If only predictions with at least 60 % confidence are
shown, **97.5 %** of them are correct. → [Detailed results](docs/results.md)

## Screenshots

<table>
  <tr>
    <td width="50%"><img src="docs/images/screenshots/record.png" alt="Record page"></td>
    <td width="50%"><img src="docs/images/screenshots/dataset.png" alt="Dataset page"></td>
  </tr>
  <tr>
    <td><b>Record</b> – type digits while KeyTap records; every keystroke becomes a labelled training clip.</td>
    <td><b>Dataset</b> – clips per digit and all recording sessions at a glance.</td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/images/screenshots/train.png" alt="Train page"></td>
    <td width="50%"><img src="docs/images/screenshots/detect-file.png" alt="Detect page, recording / file mode"></td>
  </tr>
  <tr>
    <td><b>Train</b> – learning curve, honest accuracy, confusion matrix and confidence table.</td>
    <td><b>Detect · recording / file</b> – zoomable waveform: listen to single keystrokes, delete false detections, add missed ones.</td>
  </tr>
</table>

## How it works

```mermaid
flowchart LR
    A["🎙️ Microphone<br/>44.1 kHz"] --> B["Keystroke<br/>detection"]
    B --> C["0.3 s clip per<br/>keystroke"]
    C --> D["Log-mel<br/>spectrogram<br/>64 × 104"]
    D --> E["CNN<br/>~73k parameters"]
    E --> F["Digit 0–9<br/>+ confidence"]
```

1. **Detection** – a keystroke is a short, loud peak in the energy of the signal.
2. **Labelling** – while recording training data, the real key presses are logged and
   matched with the sounds automatically.
3. **Features** – each clip becomes a log-mel spectrogram, an "image" of the sound.
4. **Classification** – a small convolutional neural network decides which key it was.

→ [How it works in detail](docs/how-it-works.md)

## Quick start

Requirements: **Python 3.10+** and a microphone.

```bash
git clone https://github.com/MoBr-SBS/Key_Tap.git
cd Key_Tap
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

> [!NOTE]
> **macOS:** the app that starts KeyTap (Terminal, PyCharm, …) needs microphone access
> under *System Settings → Privacy & Security → Microphone*. Without it the recording is
> silent – KeyTap warns you when that happens.

> [!IMPORTANT]
> Recordings and the trained model are **not** part of the repository. A model only
> works for the keyboard, microphone and position it was trained with, so you record
> your own data first: **Record → Train → Detect**. About 50 – 100 keystrokes per digit
> (10 – 20 minutes of typing) are enough for a first model.

→ [User guide with every page and setting](docs/user-guide.md)

## The Detect page

The Detect page has two modes:

- **Live** – shows the digits while you type. Only confident predictions appear;
  uncertain ones are printed to the terminal.
- **Recording / file** – record or open an audio file and inspect it on a zoomable
  waveform. Listen to single keystrokes, **delete false detections** (a mouse click, a
  bump on the desk) and add missed ones with a double-click.

Enter what you actually typed and KeyTap colours the result:
🟩 correct · 🟥 wrong or extra · 🟧 uncertain · ⬜ missed.

## Command line

Everything except recording also works without the GUI:

```bash
python -m keytap stats               # sessions and clips per digit
python -m keytap train               # train incl. the honest cross-session test
python -m keytap train --epochs 120  # more epochs
python -m keytap recut --min-loudness 28   # cut the raw recordings again
```

## Project structure

```
.
├── main.py                  # starts the app
├── requirements.txt
├── keytap/                  # Python package
│   ├── config.py            # all settings and paths
│   ├── audio.py             # microphone, keystroke detection, features
│   ├── dataset.py           # matching keys with sounds, cutting clips
│   ├── model.py             # CNN and predictor
│   ├── training.py          # training and cross-session evaluation
│   ├── compare.py           # typed vs. recognised digits
│   ├── cli.py               # command line interface
│   └── ui/                  # desktop app (customtkinter)
│       ├── app.py           # main window
│       ├── page_record.py · page_dataset.py · page_train.py
│       ├── detect/          # Detect page (live + file mode)
│       ├── wave_editor.py   # zoomable waveform editor
│       ├── widgets.py       # cards, charts, tables
│       └── theme.py         # colours and fonts
├── docs/                    # documentation and charts
├── data/                    # your recordings (created automatically, not in git)
└── models/                  # trained model (not in git)
```

→ [Architecture and file formats](docs/architecture.md)

## Documentation

| Document | Contents |
|---|---|
| [User guide](docs/user-guide.md) | Installation, every page and setting, troubleshooting |
| [How it works](docs/how-it-works.md) | Detection, labelling, features, model and training |
| [Results](docs/results.md) | Dataset, accuracy, errors and what we learned |
| [Architecture](docs/architecture.md) | Code structure, data flow and file formats |
| [Background & ethics](docs/background.md) | Side-channel attacks, related research, countermeasures |

## Limitations

- Only the digits **0 – 9**, one key at a time with short pauses.
- The model learns **one keyboard, one microphone and one position**. Moving the laptop
  a few centimetres or using another keyboard lowers the accuracy a lot.
- Fast typing with overlapping keystrokes is not supported.

## Ethics

This is an educational project. It demonstrates a known security risk so that it can
be understood and defended against. Only record yourself or people who have agreed to
it. → [Background & ethics](docs/background.md)

---

<div align="center">
<sub>School project · 2026 · built with Python, PyTorch and customtkinter</sub>
</div>
