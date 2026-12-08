from operator import contains

import tqdm
from lyrics_preprocessing import phenomize_song
import os
from pathlib import Path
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
