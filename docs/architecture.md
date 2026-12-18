# Architecture

← [Documentation overview](README.md)

## Overview

The code is split into a **core** that has no user interface (audio, dataset, model,
training) and a **UI** layer on top of it. The command line interface uses the same core,
so everything except recording also works without the app.

```mermaid
flowchart TB
    subgraph UI["keytap/ui – desktop app"]
        APP["app.py<br/>window + sidebar"]
        REC["page_record.py"]
        DS["page_dataset.py"]
        TR["page_train.py"]
        DET["detect/<br/>live_view · file_view"]
        WE["wave_editor.py"]
        WID["widgets.py · theme.py"]
    end
    CLI["cli.py<br/>python -m keytap"]
    subgraph CORE["keytap – core"]
        CFG["config.py"]
        AUD["audio.py"]
        DAT["dataset.py"]
        MOD["model.py"]
        TRN["training.py"]
        CMP["compare.py"]
    end
    APP --> REC & DS & TR & DET
    DET --> WE
    REC --> DAT
    DS --> DAT
    TR --> TRN
    DET --> MOD & CMP
    CLI --> DAT & TRN
    DAT --> AUD
    TRN --> MOD & DAT
    MOD --> AUD
    AUD --> CFG
```

## Modules

### Core – `keytap/`

| Module | Responsibility |
|---|---|
| `config.py` | Every path and parameter in one place. Recording, training and detection must use the same audio settings. |
| `audio.py` | `MicStream` (microphone in a background thread), `detect_keystrokes`, `extract_clip`, `log_mel`, `load_audio` (any sample rate → 44.1 kHz mono). |
| `dataset.py` | `estimate_offset` and `match_events` (pairing key presses with sounds), `cut_session`, `save_session`, `recut_session`, `list_sessions`, `load_clips`. |
| `model.py` | `KeystrokeCNN` (the network) and `Predictor` (loads a checkpoint and classifies audio). |
| `training.py` | `run_training`: cross-session evaluation, final training, confusion matrices, confidence table. Reports progress through a callback, so the UI and the CLI can both display it. Can be cancelled. |
| `compare.py` | Aligns typed and recognised digits (`difflib`) and marks every character as correct, wrong, uncertain or missed. |
| `cli.py` | `stats`, `train`, `recut` commands; no arguments starts the app. |

### UI – `keytap/ui/`

| Module | Responsibility |
|---|---|
| `app.py` | Main window, sidebar navigation, shared microphone selection and model, keyboard events. Blocks page changes while recording. |
| `theme.py` | Colours, fonts, table styling (dark theme). |
| `widgets.py` | Cards, sliders, buttons, tables and the canvas charts (digit bars, learning curve, confusion matrix, simple waveform). |
| `page_record.py` | Records audio + key log, shows level meter, suggests the next digit. |
| `page_dataset.py` | Overview of clips and sessions, re-cutting. |
| `page_train.py` | Runs `run_training` in a background thread and shows its events live. |
| `detect/page.py` | Mode switch (live / file) and the shared settings. |
| `detect/live_view.py` | Continuous listening; prints uncertain keystrokes to the terminal. |
| `detect/file_view.py` | Recording or opening a file; deleting, restoring and adding keystrokes; playback. |
| `detect/result_panel.py` | Result text, expected digits and score – shared by both modes. |
| `wave_editor.py` | Zoomable, scrollable waveform canvas with selectable markers and an overview bar. |

### Threads

Audio arrives in a `sounddevice` callback thread and is collected in a queue; the UI
reads it every 200 ms with Tk's `after`. Training runs in a separate thread and sends
events through a queue that the Train page polls. Tk widgets are only touched from the
main thread.

## Data and file formats

```
data/
├── raw/
│   ├── 20261218_200242.wav          # complete session, 44.1 kHz mono
│   └── 20261218_200242_keys.csv     # key log
├── clips/
│   ├── 0/20261218_200242_0007.wav   # 0.3 s clip: <session>_<index>.wav
│   ├── 1/ …
│   └── 9/
└── tests/
    └── test_20261218_181155.wav     # recordings from the Detect page
models/
└── keystroke_cnn.pt
```

**Key log** (`*_keys.csv`) – one row per key press:

| Column | Meaning |
|---|---|
| `index` | running number |
| `label` | the digit pressed |
| `key_time_s` | time of the key event in the recording (seconds) |
| `matched_onset_s` | time of the matched sound, empty if none was found |

**Clips** belong to the session in their file name. Training uses this prefix to group
clips for the leave-one-session-out test.

**Model checkpoint** (`keystroke_cnn.pt`, a PyTorch dictionary):

| Key | Contents |
|---|---|
| `state_dict` | network weights |
| `labels` | class names `"0"` … `"9"` |
| `feature_config` | audio parameters used for training – the app refuses a model with different settings |
| `val_acc`, `cross_session_acc` | accuracies |
| `meta` | learning curve, confusion matrices, per-session accuracy, confidence table, date – shown on the Train page |

`data/` and `models/` are excluded from git (`.gitignore`): recordings are personal and
large, and a model only fits the keyboard it was trained on.
