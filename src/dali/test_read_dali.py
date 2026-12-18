import sys
import random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/, pour lancer avec python src/.../script.py
from dali_reader import read_annotation, list_ids

"""
    annot
    ├── "info"                 → infos sur le morceau
    │   ├── "artist"           → "Francesco Renga"
    │   ├── "title"            → "Alba"
    │   ├── "audio"            → {"url": id YouTube, "path": ..., "working": ...}
    │   ├── "metadata"         → {"album", "release_date", "genres", "language", ...}
    │   └── "scores", "id", ...
    ├── "annotations"
    │   ├── "type"             → "horizontal"
    │   ├── "annot_param"      → {"fr": ..., "offset": ...}
    │   └── "annot"            → LES PAROLES
    │       ├── "notes"        → liste de segments
    │       ├── "words"        → liste de segments
    │       ├── "lines"        → liste de segments
    │       ├── "paragraphs"   → liste de segments
    │       └── "phonemes"     → liste de segments
    └── "errors"               → None
"""

if __name__ == "__main__":
    SEED = 0
    random.seed(SEED)
    random_song_id = list_ids()[random.randint(0, len(list_ids())-1)]
    song = read_annotation(random_song_id)
    print(f'title: {song["info"]["title"]} - artist: {song["info"]["artist"]}')
    print()
    print(f'1 ligne avec que des mots PAS de phonèmes: {song["annotations"]["annot"]["lines"][0]}')
    print(f'2 ligne avec que des mots PAS de phonèmes: {song["annotations"]["annot"]["lines"][1]}')
    print(f'MOT : {song["annotations"]["annot"]["words"][0]}')
    print(f'MOT : {song["annotations"]["annot"]["words"][1]}')
    print(f'MOT : {song["annotations"]["annot"]["words"][20]}')

