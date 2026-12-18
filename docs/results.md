# Results

← [Documentation overview](README.md)

All numbers come from the model trained on 18 December 2026
(`python -m keytap train`, 80 epochs). Charts: [`make_figures.py`](make_figures.py).

## Setup

| | |
|---|---|
| Keyboard | external keyboard, digit row 0 – 9 |
| Microphone | built-in MacBook microphone |
| Position | keyboard and laptop on the same desk for all sessions |
| Typing | one digit at a time with short pauses |

## Dataset

| Session | Length | Key presses | Usable clips |
|---|---|---|---|
| 16.12. 19:21 | 5.9 min | 300 | 283 |
| 16.12. 19:55 | 3.6 min | 205 | 205 |
| 18.12. 19:55 | 2.4 min | 124 | 123 |
| 18.12. 20:02 | 5.5 min | 389 | 383 |
| **Total** | **17.4 min** | **1018** | **994** |

The clips are almost perfectly balanced: 98 – 100 per digit.
98 % of all key presses were matched with their sound automatically.

## Accuracy

| Measurement | Result |
|---|---|
| Random guessing | 10.0 % |
| **Honest accuracy** (leave-one-session-out) | **89.6 %** |
| Validation (random 20 % of the clips) | 100 % – too optimistic, see [how it works](how-it-works.md#honest-evaluation) |

![Accuracy per session](images/accuracy_per_session.png)

The session from 16.12. 19:55 is clearly the hardest one (73 %). Its mistakes are
systematically shifted to the neighbouring key, which suggests that the keyboard or
the laptop was moved slightly before this session.

## Which digits get confused?

![Confusion matrix](images/confusion_matrix.png)

| Digit | Correct | Most common mistake |
|---|---|---|
| 0 | 98 % | 9 / 8 |
| 1 | 93 % | 2 (7×) |
| 2 | 95 % | 1 (5×) |
| 3 | 94 % | 4 (4×) |
| 4 | 97 % | – |
| 5 | 88 % | 6 (8×) |
| 6 | 82 % | 5 (14×) |
| 7 | 80 % | 5 (14×) |
| 8 | 89 % | 9 (9×) |
| 9 | 81 % | 8 (14×) |

Almost every mistake is a **neighbouring key**. This shows what the model actually
learns: mostly *where* on the keyboard the sound comes from, because that changes how
the sound travels through the case to the microphone. The keys in the middle of the row
(5 – 7) are the hardest; the outer keys 0 and 1 – 4 are recognised best.

## Confidence

![Confidence trade-off](images/confidence_tradeoff.png)

| Minimum confidence | Keystrokes shown | Correct among those shown |
|---|---|---|
| 30 % | 97 % | 91 % |
| 40 % | 93 % | 93 % |
| 50 % | 85 % | 95 % |
| 60 % | 77 % | 98 % |
| 70 % | 66 % | 99 % |
| 80 % | 52 % | 100 % |

The confidence is meaningful: the higher it is, the more reliable the prediction.
The app's default of 35 % also filters out most random noises (their confidence was
14 – 28 % in our tests).

## Learning curve

![Learning curve](images/learning_curve.png)

The training accuracy rises slowly at first (the one-cycle learning rate starts low),
then quickly from epoch 15 on and reaches ~99 % after 60 epochs. The jumps in the
validation curve come from the high learning rate in the middle of training.

## Lessons learned

1. **Random validation lies.** Our first model reached 100 % validation accuracy but
   only 53 – 58 % on a new session. Typing the same digit many times in a row made it
   even worse – the model recognised the *moment* of the recording, not the key.
   Leave-one-session-out testing fixed the measurement; typing in mixed order and more
   sessions fixed the model.
2. **More sessions help most.** Two sessions: 70 % honest accuracy. Four sessions:
   89.6 %.
3. **The position matters.** Moving the laptop a little shifts predictions to
   neighbouring keys. A test recording with a changed setup came out almost entirely "uncertain".
4. **Noise must be filtered before the model.** Without the minimum-loudness rule the
   app reported digits while nobody was typing. A model trained only on keystrokes
   will always pick *some* digit – it has no "no key" class.
5. **Check the boring things first.** When nothing was detected at all, the cause was
   simply missing microphone permission on macOS – the recordings were pure zeros.

## Ideas for future work

- A "no keystroke" class trained on mouse clicks and desk noises.
- Recording in several places to make the model position-independent.
- All letter keys, and fast typing with overlapping keystrokes.
- A language model that corrects unlikely sequences (as used in research).
