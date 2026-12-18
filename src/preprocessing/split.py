import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/, pour lancer avec python src/.../script.py

import json
import random
from collections import Counter
import csv
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from dali.dali_reader import list_ids, read_annotation
from preprocessing.lyrics_preprocessing import LANG_TRANSLATION
from const import (SONGS_DIR, PHONES_DIR, CLIPS_DIR, BLANK_ID, SEGMENT_LENGTH,
                   PHONE2ID, SPACE_ID, UNK_ID, INSTRU_ID)


class ClipDataset(Dataset):
    """Clips and the words fully contained within each clip."""

    def __init__(self, clips_dir, song_ids, parameters=None):
        if parameters is None:
            parameters = {"clip_dir" : "brazier"}
        index = clips_dir / parameters["clip_dir"] /"index.csv"
        if not index.exists():
            raise FileNotFoundError(
                f"{index} : lancer d'abord src/preprocessing/make_clips.py"
            )

        wanted = set(song_ids)
        self.rows = []

        with open(index, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["song"] not in wanted:
                    continue

                # index.csv : "t0" = début du clip en secondes
                start = float(row["t0"])
                end = start + SEGMENT_LENGTH

                self.rows.append({
                    "file": clips_dir / row["file"],
                    "song": row["song"],
                    "start": start,
                    "end": end,
                })

        # Load each song's annotations once, rather than once per clip.
        self.words_by_song = {}
        for song_id in wanted:
            path = PHONES_DIR / f"{song_id}.json"
            if path.exists():
                with open(path, encoding="utf-8") as f:
                    self.words_by_song[song_id] = json.load(f)["words"]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]

        with np.load(row["file"]) as npz:
            spectro = torch.from_numpy(
                npz["spectro"].astype(np.float32)
            )

        # mots entièrement dans le clip (les clips du index.csv ont déjà été validés
        # par make_clips : cibles identiques à make_clips.clip_target)
        words = [
            word for word in self.words_by_song.get(row["song"], [])
            if word["start"] >= row["start"] and word["end"] <= row["end"]
        ]
        ids = []
        for word in words:
            if ids:
                ids.append(SPACE_ID)
            for phone in word["phones"]:
                ids.append(PHONE2ID.get(phone, UNK_ID))
        target = ids if ids else [INSTRU_ID]  # aucun mot dans le clip : instrumental

        return spectro, torch.tensor(target, dtype=torch.long)


def kept_song_ids():
    """Ids des chansons à garder (étape 4 du README) : langue présente dans
    LANG_TRANSLATION et un fichier .wav dans songs/. Les autres entrées du
    dataset sont écartées."""
    kept = []
    for song_id in list_ids():
        if not (SONGS_DIR / f"{song_id}.wav").exists():
            continue
        lang = read_annotation(song_id)["info"]["metadata"]["language"]
        if lang in LANG_TRANSLATION and (PHONES_DIR / f"{song_id}.json").exists():
            kept.append(song_id)
    return kept



def get_dataset_info():
    phonems = Counter({})
    langs = Counter({})
    for song_id in kept_song_ids():
        with open(PHONES_DIR / f"{song_id}.json", "r") as f:
            annot = json.load(f)
            lyrics = annot["words"]
            for word in lyrics:
                for p in word["phones"]:
                    phonems[p] += 1
            lang = annot["lang"]
            langs[lang] += 1
    return phonems, langs


def train_split(share):
    """Répartition train/test par chanson (jamais par clip, README étape 4).
    Pour chaque langue, une part `share` des chansons va au train et le reste au
    test : la proportion de chaque langue du dataset est conservée entre train
    et test. Renvois (train, test) et remplit `splits`."""
    ids_by_lang = {}
    splits = {}
    for song_id in kept_song_ids():
        with open(PHONES_DIR / f"{song_id}.json", encoding="utf-8") as f:
            lang = json.load(f)["lang"]
        ids_by_lang.setdefault(lang, []).append(song_id)

    train, test = [], []
    for lang in sorted(ids_by_lang):
        ids = ids_by_lang[lang]
        random.shuffle(ids)
        n_train = round(share * len(ids))
        train.extend(ids[:n_train])
        test.extend(ids[n_train:])
        print(f"{lang:6} {len(ids):6} chansons -> train {n_train}, test {len(ids) - n_train}")

    splits["train"], splits["test"] = train, test
    return train, test


def collate_clips(batch):
    """Batch de clips : spectros padées à la plus longue sur le axe du temps, ids padés
    avec BLANK_ID. Renvoie spectro [B, n_mels, T], ids [B, n], spectro_len et ids_len
    (longueurs réelles, pour la CTC)."""
    spectro, ids = zip(*batch)
    t_max = max(s.shape[1] for s in spectro)
    n_max = max(i.shape[0] for i in ids)
    spec = torch.zeros(len(batch), spectro[0].shape[0], t_max)
    tgt = torch.full((len(batch), n_max), BLANK_ID, dtype=torch.long)
    for b, (s, i) in enumerate(zip(spectro, ids)):
        spec[b, :, : s.shape[1]] = s
        tgt[b, : i.shape[0]] = i
    lengths = (torch.tensor([s.shape[1] for s in spectro]),
               torch.tensor([i.shape[0] for i in ids]))
    return spec, tgt, *lengths


def make_dataloaders(share=0.95, batch_size=16, preset="brazier"):
    """DataLoaders train/test à partir du split par chanson (train_split) et des clips
    de clips/<preset>/. Shuffle pour le train (les clips se chevauchent mais le split
    est par chanson), pas de shuffle pour le test."""
    train_ids, test_ids = train_split(share)
    parameters = {"clip_dir": preset}  # ClipDataset lit clips/<preset>/index.csv
    train = DataLoader(ClipDataset(CLIPS_DIR, train_ids, parameters), batch_size=batch_size,
                       shuffle=True, collate_fn=collate_clips)
    test = DataLoader(ClipDataset(CLIPS_DIR, test_ids, parameters), batch_size=batch_size,
                      shuffle=False, collate_fn=collate_clips)
    return train, test
