import getpass
import os
import socket
from pathlib import Path

# Tout ce que les scripts créent est partagé entre nous sur deepeirb : dossiers en 777, fichiers en
# 666 (rw pour tous, le x ne sert à rien sur des données). Tous les scripts importent const, donc
# ça couvre spectros, clips, csv, checkpoints, logs... Les fichiers déjà existants ne changent pas.
os.umask(0)

# deepeirb: vraies données dans /data1/nforest001/karaoke-project/data
#            (KARAOKE_TOY=1 python ...  pour utiliser le toy dataset à la place)
# ailleurs (sas): toujours le toy dataset <repo>/toydata
REPO_DIR = Path(__file__).resolve().parents[1]
TOY_DATA_DIR = REPO_DIR / "toydata"
_DEEPEIRB_DATA = Path("/data1/nforest001/karaoke-project/data")
if _DEEPEIRB_DATA.is_dir() and not os.environ.get("KARAOKE_TOY"):
    DATA_DIR = _DEEPEIRB_DATA
else:
    DATA_DIR = TOY_DATA_DIR

# codecarbon: un fichier par utilisateur et par machine, ex. emissions/emissions_nforest001_deepeirb.csv.
os.environ.setdefault("CODECARBON_OUTPUT_DIR", str(REPO_DIR / "emissions"))
os.environ.setdefault("CODECARBON_OUTPUT_FILE", f"emissions_{getpass.getuser()}_{socket.gethostname()}.csv")

# dali-reader.py
ANNOT_DIR = DATA_DIR / "annot_tismir"
F0_DIR = DATA_DIR / "f0_tismir"
SONGS_DIR = DATA_DIR / "songs"
LOGS_DIR = DATA_DIR / "logs"
BASE_URL = "https://www.youtube.com/watch?v="
FAIL_LOG = LOGS_DIR / "log_fail.txt"
UNAVAILABLE_LOG = LOGS_DIR / "unavailable.txt"
RATE_LIMIT_PATTERNS = ("429", "too many requests", "try again later", "not a bot", "rate-limit")
UNAVAILABLE_PATTERNS = ("unavailable", "private video", "removed", "terminated",
                        "copyright", "your country", "confirm your age")

# audio-preprocessing
SPECTRO_DIR = DATA_DIR / "spectro"

# lyrics_preprocessing : un <id>.json par chanson (mots + timestamps + phonèmes)
PHONES_DIR = DATA_DIR / "phones"

# make_clips : clips/<preset>/<id>_<k>.npz + index.csv
CLIPS_DIR = DATA_DIR / "clips"

# Inventaire de jhuang448 (LyricsAlignment-Multilingual, data.py, phone_dict), à garder
# identique pour pouvoir distiller leur modèle : 69 phonèmes + espace (69), inconnu (70),
# blank CTC (71) = 72 classes. Les voyelles nasales ont un tilde combinant (U+0303).
# On ajoute instrumental (72), la cible des clips sans paroles (consigne du prof)

PHONES = ['a', 'aɪ', 'aʊ', 'b', 'd', 'dʒ', 'e', 'ee', 'eɪ', 'eː', 'f', 'h', 'i', 'iː', 'j', 
          'k', 'l', 'm', 'n', 'o', 'oʊ', 'oː', 'p', 'r', 's', 'ss', 't', 'ts', 'tʃ', 'tː', 
          'u', 'uː', 'v', 'w', 'x', 'y', 'z', 'æ', 'ç', 'ð', 'ŋ', 'ɐ', 'ɑː', 'ɑːɹ', 'ɑ̃', 
          'ɔ', 'ɔː', 'ɔ̃', 'ə', 'ɚ', 'ɛ', 'ɛ̃', 'ɜ', 'ɜː', 'ɡ', 'ɣ', 'ɪ', 'ɲ', 'ɹ', 'ɾ', 'ʁ', 
          'ʃ', 'ʊ', 'ʊɹ', 'ʌ', 'ʒ', 'ʝ', 'β', 'θ', ' '] # 70 + unk = 71 in total 72, epsilon id is 71, + instrumental 72 = 73


PHONE2ID = {p: i for i, p in enumerate(PHONES)}
SPACE_ID, UNK_ID, BLANK_ID, INSTRU_ID = 69, 70, 71, 72
N_CLASSES = 73
assert len(PHONES) == 70 and PHONE2ID[' '] == SPACE_ID


# audio_slices
SEGMENT_LENGTH = 30  # durée d'un clip en secondes
SEGMENT_STEP = 10    # pas entre deux clips en secondes (overlap = 30 - 10)


# parameters of papers:
PARK_2024 = {"sr": 16000, "fft": 1280, "hop": 640, "bin": 66}
BRAZIER_2021 = {"sr":16000, "fft": 320, "hop": 160, "bin": 80}
