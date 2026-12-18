# Background & ethics

← [Documentation overview](README.md)

## What is a side-channel attack?

Normally, an attacker tries to break the *intended* protection of a system – guess a
password, find a bug in the software. A **side-channel attack** does something else: it
observes physical side effects of a device while it works – power consumption,
electromagnetic radiation, timing, or **sound**.

A keyboard is a good example. It is not designed to transmit anything except to the
computer, but every keystroke produces a sound, and that sound depends on *which* key
was pressed. Whoever can hear the keyboard can, in principle, find out what was typed –
without any access to the computer itself.

## Why do keys sound different?

- **Position:** the sound travels through the keyboard case and the desk differently
  depending on where the key sits, and arrives at the microphone from a slightly
  different direction and distance.
- **Mechanics:** springs, switches and key caps differ slightly from key to key.
- **Typing:** the finger hits different keys at different angles.

KeyTap's results support the first point: almost all mistakes are neighbouring keys
(see [results](results.md#which-digits-get-confused)).

## Related research

KeyTap reproduces, on a small scale, a well-known line of research:

| Year | Work | Key result |
|---|---|---|
| 2004 | D. Asonov, R. Agrawal – *Keyboard Acoustic Emanations*, IEEE Symposium on Security and Privacy | First demonstration: a neural network can distinguish keys by their sound. |
| 2005 | L. Zhuang, F. Zhou, J. D. Tygar – *Keyboard Acoustic Emanations Revisited*, ACM CCS | Works even without labelled training data, using language statistics. |
| 2017 | A. Compagno et al. – *Don't Skype & Type!*, ACM AsiaCCS | Keystrokes can be recognised from the audio of a voice call. |
| 2023 | J. Harrison, E. Toreini, M. Mehrnezhad – *A Practical Deep Learning-Based Acoustic Side Channel Attack on Keyboards*, IEEE EuroS&P Workshops | About 95 % accuracy with a nearby smartphone and about 93 % from a Zoom recording, using spectrograms and a deep network – the same basic idea as KeyTap. |

Compared with these works, KeyTap is deliberately small: only 10 keys, one keyboard,
one fixed position and a network with ~73,000 parameters. It shows that the basic
effect is real and can be reproduced with a laptop and an afternoon of recording.

## Countermeasures

What makes this kind of attack harder:

- **Two-factor authentication** – a stolen password alone is not enough.
- **Password managers and autofill** – passwords that are not typed cannot be heard.
- **Background noise** or muting the microphone in calls while typing sensitive data.
- **Quieter keyboards** and changing the typing rhythm make the sounds less distinct.
- **Changing position:** as our results show, even a small change of the setup lowers
  the accuracy a lot – a model must be trained for exactly this keyboard and setup.

## Ethics

This project was created for **educational purposes** as a school project. It shows a
known risk so that it can be understood and defended against.

- Only record **yourself** or people who have explicitly agreed to it.
- Do not use the software to find out what other people type.
- Recording other people without their consent may be illegal.

The recordings made for this project contain only digits typed by the author for
training purposes and are not published.
