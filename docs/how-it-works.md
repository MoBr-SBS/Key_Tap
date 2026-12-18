# How it works

← [Documentation overview](README.md)

KeyTap turns sound into digits in five steps. The same code path is used for
recording training data, for training and for detection, so the model always sees
exactly the kind of input it was trained on. All parameters live in
[`keytap/config.py`](../keytap/config.py).

```mermaid
flowchart TB
    subgraph REC["Recording training data"]
        M1["Microphone"] --> W1["Full recording"]
        K["Key log<br/>(which key, when)"] --> MATCH
        W1 --> DET1["Keystroke detection"] --> MATCH["Match keys ↔ sounds"]
        MATCH --> CLIPS["Labelled clips<br/>data/clips/0 … 9"]
    end
    subgraph TRAIN["Training"]
        CLIPS --> AUG["Augmentation"] --> FEAT1["Log-mel spectrogram"] --> CNN1["CNN"]
    end
    subgraph DETECT["Detection"]
        M2["Microphone or file"] --> DET2["Keystroke detection"] --> FEAT2["Log-mel spectrogram"] --> CNN2["Trained CNN"] --> OUT["Digit + confidence"]
    end
    CNN1 -. "keystroke_cnn.pt" .-> CNN2
```

## 1. Keystroke detection

A keystroke is a very short, loud event. KeyTap computes the **energy envelope** of the
signal – the loudness in dB in 5 ms windows, every 2.5 ms – and looks for sudden rises.

| Rule | Value | Why |
|---|---|---|
| Noise floor | 20th percentile of the envelope | Adapts to quiet and noisy rooms automatically |
| Trigger | floor + 15 dB | Start of a possible keystroke |
| Minimum loudness | floor + 25 dB within 60 ms | Rustling, breathing and echoes never get that loud |
| Anchor point | loudest point within 15 ms after the trigger | The key hitting the bottom – the most typical part of the sound |
| Dead time | 150 ms | The *release* of the key makes a second, quieter sound – it must not count as a new keystroke |

A keyboard key actually makes two sounds when pressed: a soft *touch* when the finger
hits the key cap and a loud *bottom-out* about 20 ms later. The 60 ms window makes sure
the soft touch is not rejected before the loud part arrives.

## 2. Automatic labelling

While recording training data, KeyTap logs every key press together with the exact
sample position of the audio stream at that moment. Key events and sounds do not
arrive at the same time, though: audio buffering adds a delay (about **230 ms** on a
MacBook). KeyTap measures this delay automatically:

1. For every pair of key press and detected sound, the time difference is calculated.
2. These differences are collected in a histogram (10 ms bins). The true delay appears
   as a clear peak, because it is the same for every keystroke; wrong pairs are spread out.
3. The earliest strong peak is the delay (later peaks come from release sounds).
4. Each key press is then paired with the nearest sound within ± 60 ms of the expected
   position; every sound can only be used once.

Sounds without a key press (coughing, the mouse) are ignored. Clips that contain a
*different* keystroke are dropped, so every clip contains exactly one key.

## 3. Features: log-mel spectrograms

From each keystroke, a **0.3 s clip** is cut (30 ms before the anchor point, 270 ms after).
It is converted into a **log-mel spectrogram** – an image showing which frequencies are
loud at which moment, with a frequency scale similar to human hearing:

| Parameter | Value |
|---|---|
| Sample rate | 44.1 kHz, mono |
| FFT size / hop | 1024 / 128 samples |
| Mel bands | 64 (from 50 Hz) |
| Image size | 64 × 104 |
| Normalisation | relative to the loudest point (so distance to the microphone matters less) |

## 4. The neural network

A small **convolutional neural network** (CNN), the kind of network used for image
recognition – here it "looks" at the spectrogram.

```mermaid
flowchart LR
    I["Spectrogram<br/>1 × 64 × 104"] --> B1["Conv block<br/>16 filters"]
    B1 --> B2["Conv block<br/>32 filters"]
    B2 --> B3["Conv block<br/>64 filters"]
    B3 --> P["Global average<br/>pooling"]
    P --> D["Dropout 0.3"]
    D --> L["Linear 64 → 10"]
    L --> S["Softmax<br/>P(0) … P(9)"]
```

Each block is *conv 3×3 → batch norm → ReLU → conv 3×3 → batch norm → ReLU → max-pool 2×2*.
The whole network has only **about 73,000 parameters** – small enough to train in a few
minutes on a laptop.

The output is a probability for every digit. The highest one is the prediction, its
value the **confidence**. Low confidence usually means the sound was noise, or two
neighbouring keys sound very alike.

## 5. Training

| Setting | Value |
|---|---|
| Optimiser | AdamW, weight decay 0.001 |
| Learning rate | 0.001 with a one-cycle schedule |
| Loss | cross-entropy with label smoothing 0.05 |
| Epochs / batch size | 80 / 32 |
| Device | CUDA, Apple Silicon (MPS) or CPU – chosen automatically |

**Data augmentation** makes the model robust against small changes. Each time a clip is
used, it is changed randomly:

- shifted by up to ± 12 ms,
- mixed with background noise (signal-to-noise ratio 15 – 40 dB),
- parts of the spectrogram are masked (*SpecAugment*: random frequency bands and time steps).

### Honest evaluation

The obvious test – hold back 20 % of the clips at random – is misleading here. Two
keystrokes of the same key recorded a few seconds apart sound almost identical, so the
model only has to "recognise" a clip it has practically already seen. That test gives
100 %.

KeyTap therefore uses **leave-one-session-out cross-validation**: for every recording
session, a model is trained on all other sessions and tested on this one. This is the
situation that matters in practice – a new recording on another day. The final model
is then trained on all data.

```mermaid
flowchart LR
    subgraph Round1["Round 1"]
        direction TB
        a1["Session A: test"]
        a2["Sessions B, C, D: train"]
    end
    subgraph Round2["Round 2"]
        direction TB
        b1["Session B: test"]
        b2["Sessions A, C, D: train"]
    end
    subgraph RoundN["…"]
        direction TB
        c1["one session per round"]
    end
    Round1 --> Round2 --> RoundN --> F["Average = honest accuracy<br/>then: final model on all sessions"]
```

## 6. Detection

On the Detect page, the same detection and feature steps run on the live microphone
signal (every 200 ms) or on a file. A keystroke is classified as soon as its full 0.3 s
clip has been recorded. Predictions below the **minimum confidence** (default 35 %) are
treated as uncertain: in live mode they only go to the terminal, in file mode they are
shown as `?`.
