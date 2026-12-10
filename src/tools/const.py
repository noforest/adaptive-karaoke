import os
from pathlib import Path

# Vraies données : /data1/nforest001/karaoke-project/data sur deepeirb, sinon <repo>/data (sas).
# Toy dataset : toujours <repo>/toydata, choisi avec  KARAOKE_TOY=1 python ...
# Rien n'est créé automatiquement.
REPO_DIR = Path(__file__).resolve().parents[2]
TOY_DATA_DIR = REPO_DIR / "toydata"
_DEEPEIRB_DATA = Path("/data1/nforest001/karaoke-project/data")
if os.environ.get("KARAOKE_TOY"):
    DATA_DIR = TOY_DATA_DIR
else:
    DATA_DIR = _DEEPEIRB_DATA if _DEEPEIRB_DATA.is_dir() else REPO_DIR / "data"

# dali-reader.py
ANNOT_DIR = DATA_DIR / "annot_tismir"
F0_DIR = DATA_DIR / "f0_tismir"
SONGS_DIR = DATA_DIR / "songs"
LOGS_DIR = DATA_DIR / "logs"
ANNOTATIONS = DATA_DIR / "annot"
BASE_URL = "https://www.youtube.com/watch?v="
FAIL_LOG = LOGS_DIR / "log_fail.txt"
UNAVAILABLE_LOG = LOGS_DIR / "unavailable.txt"
RATE_LIMIT_PATTERNS = ("429", "too many requests", "try again later", "not a bot", "rate-limit")
UNAVAILABLE_PATTERNS = ("unavailable", "private video", "removed", "terminated",
                        "copyright", "your country", "confirm your age")

# audio-preprocessing
SPECTRO_DIR = DATA_DIR / "spectro"


# audio_slices
SEGMENT_LENGTH = 30  # durée d'un clip en secondes
SEGMENT_STEP = 10    # pas entre deux clips en secondes (overlap = 30 - 10)


# audio-splitter
UMX_SR = 44100

# parameters of papers:
PARK_2024 = {"sr": 16000, "fft": 1280, "hop": 640, "bin": 66}
BRAZIER_2021 = {"sr":16000, "fft": 320, "hop": 160, "bin": 80}
