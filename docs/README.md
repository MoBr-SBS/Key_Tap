# KeyTap documentation

| Document | For whom | Contents |
|---|---|---|
| [User guide](user-guide.md) | everyone | Installation, the four pages of the app, every setting, troubleshooting |
| [How it works](how-it-works.md) | curious readers | Keystroke detection, automatic labelling, spectrograms, the neural network, training |
| [Results](results.md) | teachers, reviewers | Dataset, accuracy, typical errors and lessons learned |
| [Architecture](architecture.md) | developers | Code structure, data flow and file formats |
| [Background & ethics](background.md) | everyone | What a side-channel attack is, related research, how to protect yourself |

The charts in [`images/`](images) are generated from the trained model with

```bash
pip install matplotlib
python docs/make_figures.py
```
