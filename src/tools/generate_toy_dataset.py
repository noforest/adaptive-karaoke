import random
import os
from const import *
import dali_reader as dr
import sys

if subprocess.check_output("hostname", shell=True).decode().strip() == "deepeirb":
    print("must be run on local")
    sys.exit(1)


SAMPLE_SIZE = 50

idx = dr.list_ids()

for _ in range(SAMPLE_SIZE):
    id = random.choice(idx)
    

