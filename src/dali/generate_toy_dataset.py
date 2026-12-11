import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/, pour lancer avec python src/.../script.py

from preprocessing.lyrics_preprocessing import LANG_TRANSLATION
from dali.dali_reader import read_annotation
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
    random.shuffle(idx)  # ordre au hasard, sans doublon

    n_copied = 0
    for id in idx:
        if n_copied == SAMPLE_SIZE:
            break
        lang = read_annotation(id)["info"]["metadata"]["language"]
        if lang in LANG_TRANSLATION:  # seulement les langues phonémisées
            copy_files_to_local(id)
            n_copied += 1


if __name__ == "__main__":
    with EmissionsTracker(project_name=Path(__file__).stem) as tracker:
        main()
