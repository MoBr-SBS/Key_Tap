# User guide

← [Documentation overview](README.md)

## Contents

1. [Installation](#1-installation)
2. [Workflow at a glance](#2-workflow-at-a-glance)
3. [Record](#3-record)
4. [Dataset](#4-dataset)
5. [Train](#5-train)
6. [Detect](#6-detect)
7. [Command line](#7-command-line)
8. [Troubleshooting](#8-troubleshooting)

---

## 1. Installation

You need **Python 3.10 or newer** and a microphone (the built-in laptop microphone works well).

```bash
git clone https://github.com/MoBr-SBS/Key_Tap.git
cd Key_Tap
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

| Package | Used for |
|---|---|
| `customtkinter` | the desktop interface |
| `sounddevice`, `soundfile` | recording, playback and audio files |
| `numpy`, `scipy` | signal processing |
| `torch` | the neural network (uses the GPU / Apple Silicon automatically if available) |

**macOS microphone permission.** The program that starts KeyTap (Terminal, PyCharm, …)
must be allowed to use the microphone: *System Settings → Privacy & Security →
Microphone*. Restart that program afterwards. Without permission macOS delivers
pure silence and KeyTap shows a warning.

## 2. Workflow at a glance

```mermaid
flowchart LR
    R["1 · Record<br/>type digits"] --> D["2 · Dataset<br/>check balance"]
    D --> T["3 · Train<br/>build the model"]
    T --> X["4 · Detect<br/>test it"]
    X -. "not good enough?<br/>record more" .-> R
```

The sidebar on the left follows exactly this order. Its footer always shows how many
clips you have and whether a model is ready.

## 3. Record

![Record page](images/screenshots/record.png)


Collects training data.

1. Choose your microphone and press **Start recording**.
2. Type digits **one at a time** with a short pause (about half a second). The big
   orange digit suggests what to type next so all digits stay balanced – but every
   digit you type counts.
3. Press **Stop & save**.

KeyTap then automatically

- finds every keystroke sound in the recording,
- pairs each logged key press with its sound (the delay between key event and sound is
  measured automatically – about 230 ms on a MacBook),
- ignores sounds without a key press (coughing, knocking) and the release sound of each key,
- saves one 0.3 s clip per keystroke in `data/clips/<digit>/`.

The complete recording and the key log are kept in `data/raw/`, so a session can be
cut again later with different settings.

| Setting | Default | Meaning |
|---|---|---|
| Trigger level | 15 dB | How far above the background noise a sound has to rise to start a keystroke |
| Minimum loudness | 25 dB | How loud a keystroke has to get – quieter sounds are ignored |
| Skip overlapping keystrokes | on | Drop clips that contain a second key press |

**Good practice**

- Type in **mixed order**, not ten times the same digit in a row.
- Keep the laptop and keyboard **in the same place** for all sessions.
- Several shorter sessions (5 – 10 minutes) are better than one long one.

## 4. Dataset

![Dataset page](images/screenshots/dataset.png)


- **Clips per digit** with the goal of 100 each; the weakest digit is highlighted.
- **Sessions table**: date, length, number of key presses and how many became usable clips.
- **Re-cut all sessions**: cut the raw recordings again with new detection settings –
  no need to record again.
- **Open data folder** opens `data/` in the file manager.

## 5. Train

![Train page](images/screenshots/train.png)


Press **Start training**. Training runs in the background and shows the learning curve live.

| Setting | Default | Meaning |
|---|---|---|
| Epochs | 80 | How often the network sees the whole dataset |
| Cross-session test | on | Measure the honest accuracy (takes about *sessions + 1* times as long) |
| Batch size / learning rate | 32 / 0.001 | Only for experiments |

What the results mean:

- **Honest accuracy** – for every session, a model is trained on all *other* sessions and
  tested on this one. This answers the real question: *does it work on a recording it
  has never heard?* Needs at least two sessions.
- **Validation accuracy** – random clips from the same sessions as the training data.
  Usually far too optimistic (often 100 %), because two clips recorded seconds apart
  sound almost identical.
- **Confusion matrix** – which digits get mixed up (hover a cell for details).
- **Confidence table** – for each minimum confidence: how many predictions remain and
  how many of those are correct.

The model is saved to `models/keystroke_cnn.pt`. Stopping a run keeps the previous model.

## 6. Detect

Tests the model. Choose the mode at the top right.

### Live mode

![Detect page, live mode](images/screenshots/detect-live.png)


Press **Start listening** and type digits – the keyboard does not have to be connected.

- Only **confident** keystrokes appear in the app.
- **Uncertain** keystrokes (below the minimum confidence) are printed **only to the
  terminal** KeyTap was started from, together with the three best guesses:

  ```
  [KeyTap live]    3.07 s   uncertain (15%)   guesses: 3  15%    0  12%    4  12%
  ```

- When you stop, the recording is saved to `data/tests/`.
  **Edit this recording →** opens it in recording/file mode.

### Recording / file mode

![Detect page, recording / file mode](images/screenshots/detect-file.png)


Press **Record** (and stop when done) or **Open audio file …** (WAV, FLAC, OGG, MP3).
Every detected keystroke appears as a marker on a zoomable waveform.

| Action | Mouse / buttons | Keyboard (click into the waveform first) |
|---|---|---|
| Zoom | mouse wheel or pinch, **− + Fit** | `+` `−` `0` |
| Move | drag, shift + wheel, click the overview bar at the bottom | |
| Select a keystroke | click its marker or its table row | `←` `→` |
| Listen | **▶ Keystroke**, **▶ Visible part** | `Space` |
| Delete a false detection | **Delete keystroke** | `Delete` / `Backspace` |
| Restore it | press again, or **Restore all** | `Delete` / `Backspace` |
| Add a missed keystroke | double-click on the waveform | |

The grey band around the selected marker is exactly the 0.3 s clip the model looks at.
Deleted keystrokes stay deleted when you change the detection sliders.

**Typical use:** you typed digits and clicked the mouse in between. The click shows up
as an extra keystroke – select it, listen to it with `Space`, and press `Delete`.

### Checking the result

Type the digits you actually entered into the box below the result:

| Colour | Meaning |
|---|---|
| 🟩 green | correct |
| 🟥 red | wrong or extra |
| 🟧 orange `?` | uncertain (below minimum confidence) |
| ⬜ grey, crossed out | typed but not heard |

### Settings

| Setting | Default | Meaning |
|---|---|---|
| Minimum loudness | 25 dB | Raise it if random noises are detected, lower it if keystrokes are missed |
| Trigger level | 15 dB | Rarely needs changing |
| Minimum confidence | 35 % | Below this a keystroke counts as uncertain |
| Hide uncertain ones | off | Recording/file mode: drop `?` instead of showing it |

## 7. Command line

```bash
python -m keytap                       # open the app (same as python main.py)
python -m keytap stats                 # sessions and clips per digit
python -m keytap train                 # train with honest cross-session test
python -m keytap train --epochs 120 --no-cross --cpu
python -m keytap recut                 # cut all sessions again
python -m keytap recut 20261218_200242 --min-loudness 28 --keep-overlap
```

## 8. Troubleshooting

| Problem | Solution |
|---|---|
| "Microphone delivers silence" | Give the starting program microphone permission and restart it (see Installation) |
| Nothing is detected | Lower **Minimum loudness**; check the level meter on the Record page |
| Random noises are detected | Raise **Minimum loudness** or **Minimum confidence**; in file mode delete them |
| Many keystrokes become `?` | The setup has changed (other room, laptop moved) – record a new session there and retrain |
| Only few clips saved after recording | Type slower with clear pauses; see the log on the Record page |
| Honest accuracy much lower than validation | Normal with little data – record more sessions in mixed order |
