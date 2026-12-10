import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/, pour lancer avec python src/.../script.py
import tqdm
from preprocessing.lyrics_preprocessing import phenomize_song
import os
from const import SONGS_DIR, LOGS_DIR
from codecarbon import EmissionsTracker


def main():
    logs =  [filename for filename in os.listdir(LOGS_DIR) if "phonemize" in filename][0]
    ids = open(LOGS_DIR / logs, 'r').readlines()
    ids = [s.strip() for s in ids]
    for id in tqdm.tqdm(ids):
        phenomize_song(id, w=True)


if __name__ == "__main__":
    with EmissionsTracker(project_name=Path(__file__).stem) as tracker:
        main()
