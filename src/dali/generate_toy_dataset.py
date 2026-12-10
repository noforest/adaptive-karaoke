import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/, pour lancer avec python src/.../script.py
import random
from const import *
import shutil
import os
from codecarbon import EmissionsTracker

# à lancer sur deepeirb (data/ -> toydata/), puis rsync de toydata/ vers <repo>/toydata sur sas
subfolders = ['annot_tismir', 'songs']  # spectros : relancer audio_preprocessing.py avec KARAOKE_TOY=1

SAMPLE_SIZE = 50


def copy_files_to_local(id):
    ext = [".gz", ".wav"]
    path_str =  [str(DATA_DIR / s) + '/' + id + e for (s, e) in zip(subfolders, ext)]
    dest_path_str = [str(TOY_DATA_DIR / s) + "/" + id +  e for (s, e) in zip(subfolders, ext)]
    for src, dst in zip(path_str, dest_path_str):
        shutil.copyfile(src, dst)


def main():
    for s in subfolders:
        p = TOY_DATA_DIR / s
        p.mkdir(parents=True, exist_ok=True)

    idx = os.listdir(SONGS_DIR)
    idx = [f.split('.')[0] for f in idx]

    for cnt in range(SAMPLE_SIZE):
        id = random.choice(idx)
        # try:
        copy_files_to_local(id)
        # except:
        #     cnt = cnt - 1
        #     print("id not downloaded")


if __name__ == "__main__":
    with EmissionsTracker(project_name=Path(__file__).stem) as tracker:
        main()
