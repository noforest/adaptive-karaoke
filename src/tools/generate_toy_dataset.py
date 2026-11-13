import random
import os
from const import *
import dali_reader as dr


SAMPLE_SIZE = 50

idx = dr.list_ids()
for _ in range(SAMPLE_SIZE):
    id = random.choice(idx)
    print(id)

def move_file_to_local_dir(filename):
    pass
