import getpass
import os
import socket
from pathlib import Path

# deepeirb : vraies données dans /data1/nforest001/karaoke-project/data
#            (KARAOKE_TOY=1 python ...  pour utiliser le toy dataset à la place)
# ailleurs (sas) : toujours le toy dataset <repo>/toydata
# Rien n'est créé automatiquement.
REPO_DIR = Path(__file__).resolve().parents[1]
TOY_DATA_DIR = REPO_DIR / "toydata"
_DEEPEIRB_DATA = Path("/data1/nforest001/karaoke-project/data")
if _DEEPEIRB_DATA.is_dir() and not os.environ.get("KARAOKE_TOY"):
    DATA_DIR = _DEEPEIRB_DATA
else:
    DATA_DIR = TOY_DATA_DIR

# codecarbon : un fichier par utilisateur et par machine, ex. emissions/emissions_nforest001_deepeirb.csv.
# Chacun n'écrit que dans le sien, donc les CSV sont versionnés sans conflit de merge.
# Chemin absolu : marche quel que soit le dossier d'où on lance le script.
os.environ.setdefault("CODECARBON_OUTPUT_DIR", str(REPO_DIR / "emissions"))
os.environ.setdefault("CODECARBON_OUTPUT_FILE", f"emissions_{getpass.getuser()}_{socket.gethostname()}.csv")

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
