import random
from const import *
import dali_reader as dr
import shutil
import os

#
# if subprocess.check_output("hostname", shell=True).decode().strip() == "deepeirb":
#     print("must be run on local")
#     sys.exit(1)

TOY_DATA_DIR = Path("/home/lhenkel/karaoke/toydata")
subfolders = ['annot_tismir', 'songs', 'spectro']

for s in subfolders:
    p = TOY_DATA_DIR / s
    p.mkdir(parents=True, exist_ok=True)

SAMPLE_SIZE = 50

idx = os.listdir(SONGS_DIR)
idx = [f.split('.')[0] for f in idx]


def copy_files_to_local(id):
    ext = [".gz", ".wav", ".npy"]
    path_str =  [str(DATA_DIR / s) + '/' + id + e for (s, e) in zip(subfolders, ext)]
    dest_path_str = [str(TOY_DATA_DIR / s) + "/" + id +  e for (s, e) in zip(subfolders, ext)]
    for src, dst in zip(path_str, dest_path_str):
        shutil.copyfile(src, dst)


for cnt in range(SAMPLE_SIZE):
    id = random.choice(idx)
    # try:
    copy_files_to_local(id)
    # except:
    #     cnt = cnt - 1
    #     print("id not downloaded")
