import tqdm
from collections import defaultdict
from lyrics_preprocessing import read_text_from_timestamp
from dali_reader import list_ids

lst = list_ids()
langs = defaultdict(int)
for id in tqdm.tqdm(lst):
    langs[(read_text_from_timestamp(id))] += 1

print(langs)

# arr = read_text_from_timestamp('0a0a723686924d228daef2a2f692d437', 0)
#
# print(arr)
