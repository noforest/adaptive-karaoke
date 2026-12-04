from operator import contains

import tqdm
from lyrics_preprocessing import phenomize_song
import os
from const import SONGS_DIR, LOGS_DIR

logs =  [filename for filename in os.listdir(LOGS_DIR) if "phonemize" in filename][0]
ids = open(LOGS_DIR / logs, 'r').readlines()
ids = [s.strip() for s in ids]
print(ids)
for id in tqdm.tqdm(ids):
    phenomize_song(id, words=True)
