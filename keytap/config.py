"""Central settings and paths.

Recording, training and detection must all use exactly the same audio
parameters, so they live in one place.
"""
from pathlib import Path

# ------------------------------------------------------------------ paths
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CLIPS_DIR = DATA_DIR / "clips"      # one sub-folder per digit with 0.3 s clips
RAW_DIR = DATA_DIR / "raw"          # full session recordings + key logs
TESTS_DIR = DATA_DIR / "tests"      # recordings made on the Detect page
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "keystroke_cnn.pt"

LABELS = [str(d) for d in range(10)]

# ------------------------------------------------------------------ audio
SAMPLE_RATE = 44100        # Hz, mono
CLIP_PRE = 0.03            # s of audio kept before the keystroke peak
CLIP_LEN = 0.30            # s total clip length

# ------------------------------------------------------ keystroke detection
ENV_WIN = 0.005            # s window of the energy envelope
ENV_HOP = 0.0025           # s hop of the energy envelope
DEFAULT_SENSITIVITY_DB = 15    # trigger: this many dB above the noise floor
DEFAULT_MIN_GAP = 0.15         # s minimum distance between two keystrokes
DEFAULT_MIN_PEAK_DB = 25       # a keystroke must get at least this loud ...
PEAK_CHECK_WIN = 0.06          # ... within this many seconds after the trigger
ABS_MIN_THRESHOLD_DB = -75     # never trigger below this level (digital silence)

# ------------------------------------------------------------- features
N_FFT = 1024
HOP = 128
N_MELS = 64
FMIN = 50.0

# --------------------------------------------------------------- matching
MATCH_MAX_DIST = 0.06      # s tolerance when pairing key presses with sounds

# -------------------------------------------------------------- detection
DEFAULT_MIN_CONFIDENCE = 35    # % – below this the app shows "?" instead of a digit

# --------------------------------------------------------------- training
DEFAULT_EPOCHS = 80
DEFAULT_BATCH = 32
DEFAULT_LR = 1e-3
DEFAULT_VAL_FRACTION = 0.2
CONFIDENCE_LEVELS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)

MIC_SILENT_MESSAGE = (
    "The microphone only delivers silence (every sample is 0).\n\n"
    "This usually means the program you started KeyTap from (Terminal, PyCharm, …) "
    "has no microphone permission.\n\n"
    "System Settings → Privacy & Security → Microphone → enable it, "
    "then quit and restart that program."
)
