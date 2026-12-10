import os
from pathlib import Path

# Dossier des données, premier qui existe :
#   1. $KARAOKE_DATA                     (forcer un chemin à la main)
#   2. /data1/nforest001/karaoke-data    (deepeirb)
#   3. <repo>/data                       (sas, défaut, même s'il n'existe pas : rien n'est créé)
REPO_DIR = Path(__file__).resolve().parents[2]
_CANDIDATES = [os.environ.get("KARAOKE_DATA"), "/data1/nforest001/karaoke-data"]
DATA_DIR = next((Path(c) for c in _CANDIDATES if c and Path(c).is_dir()), REPO_DIR / "data")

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
