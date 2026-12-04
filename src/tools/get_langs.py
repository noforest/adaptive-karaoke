import tqdm
from lyrics_preprocessing import phenomize_song
import os
from const import SONGS_DIR

ids = [os.path.splitext(filename)[0] for filename in os.listdir(SONGS_DIR)]
for id in tqdm.tqdm(ids):
    phenomize_song(id)




# arr = read_text_from_timestamp('0a0a723686924d228daef2a2f692d437', 24)
# print(arr[0])

# annot = read_annotation('0a0a723686924d228daef2a2f692d437')

# print(annot['annotations']['annot'].keys())
# print(annot['annotations']['annot']['words'][0])
