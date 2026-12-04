from operator import contains

import tqdm
from lyrics_preprocessing import phenomize_song
import os
from const import SONGS_DIR, LOGS_DIR

logs =  [filename for filename in os.listdir(LOGS_DIR) if filename.contains("phonemize")][0]
ids = open(LOGS_DIR / logs, 'r').readlines()
print(ids)
# for id in tqdm.tqdm(ids):
#     phenomize_song(id)
