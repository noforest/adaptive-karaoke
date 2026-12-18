"""
Splits train / valid : python src/preprocessing/split.py [--preset brazier] [--valid 0.05]
- lit clips/<preset>/index.csv (écrit par make_clips.py), qui ne contient déjà que les chansons
  gardées (wav + spectro + json dans une langue de LANG_TRANSLATION)
- split par chanson, jamais par clip (deux clips voisins se chevauchent de 20 s). Pour chaque
  langue, une part --valid des chansons va en valid : les proportions de langues sont gardées
- graine fixe (--seed) : même split à chaque lancement, une reprise d'entraînement ne mélange rien
- --ncc T : affiche la distribution du score NCC de DALI et écarte les chansons sous T
  (--ncc 0 pour seulement regarder). Appliqué après le split, qui ne bouge donc pas
- --instru-max P : retire au hasard des clips instrumentaux du train pour en garder au plus une part P
- écrit clips/<preset>/train.csv, valid.csv (mêmes colonnes que index.csv) et stats.npz
  (moyenne et écart-type par bande mel sur le train, pour standardiser l'entrée du modèle)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/, pour lancer avec python src/.../script.py
import argparse
import csv
import random

import numpy as np
import tqdm

from const import CLIPS_DIR


def split_songs(rows, valid_share, rng):
    """Chansons de valid : par langue, une part valid_share des chansons tirées au hasard."""
    songs_by_lang = {}
    for row in rows:
        songs_by_lang.setdefault(row["lang"], set()).add(row["song"])
    valid = set()
    for lang in sorted(songs_by_lang):
        songs = sorted(songs_by_lang[lang])  # trié : le tirage ne dépend que de la graine
        rng.shuffle(songs)
        n_valid = max(round(valid_share * len(songs)), int(len(songs) > 1))  # au moins 1 en valid (toy dataset)
        valid.update(songs[:n_valid])
        print(f"{lang:6} {len(songs):6} chansons -> train {len(songs) - n_valid}, valid {n_valid}")
    return valid


def ncc_scores(songs):
    """Score NCC de DALI (qualité de l'alignement des annotations) de chaque chanson."""
    from dali.dali_reader import read_annotation  # lent : dézippe chaque annotation
    return {s: float(read_annotation(s)["info"]["scores"]["NCC"]) for s in tqdm.tqdm(songs, desc="NCC")}


def cap_instrumental(rows, max_share, rng):
    """Retire au hasard des clips instrumentaux pour qu'ils soient au plus une part max_share."""
    instru = [r for r in rows if r["instrumental"] == "1"]
    sung = [r for r in rows if r["instrumental"] != "1"]
    n_max = int(max_share * len(sung) / (1 - max_share))
    return sung + rng.sample(instru, min(n_max, len(instru)))


def spectro_stats(clip_dir, rows, rng, n_max=2000):
    """Moyenne et écart-type de chaque bande mel, sur les frames d'au plus n_max clips."""
    # ponytail: échantillon de 2000 clips, large pour 80 moyennes. Tout lire = ~60 Go sur DALI
    total, total_sq, n = 0.0, 0.0, 0
    for row in tqdm.tqdm(rng.sample(rows, min(n_max, len(rows))), desc="stats"):
        with np.load(clip_dir / row["file"]) as npz:
            S = npz["spectro"].astype(np.float64)
        total = total + S.sum(axis=1)
        total_sq = total_sq + (S ** 2).sum(axis=1)
        n += S.shape[1]
    mean = total / n
    std = np.sqrt(np.maximum(total_sq / n - mean ** 2, 0))
    return mean.astype(np.float32), np.maximum(std, 1e-3).astype(np.float32)


def summary(name, rows):
    n_instru = sum(r["instrumental"] == "1" for r in rows)
    songs = len({r["song"] for r in rows})
    print(f"{name:6} {songs:6} chansons {len(rows):8} clips, "
          f"dont {n_instru} instrumentaux ({100 * n_instru / max(len(rows), 1):.1f} %)")


def main():
    ap = argparse.ArgumentParser(description="clips/<preset>/index.csv -> train.csv, valid.csv, stats.npz")
    ap.add_argument("--preset", default="brazier", help="dossier de clips/ (brazier, park, sr16000_fft320_...)")
    ap.add_argument("--valid", type=float, default=0.05, help="part des chansons en valid (défaut 0.05)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ncc", type=float, help="écarte les chansons au score NCC sous ce seuil")
    ap.add_argument("--instru-max", type=float, help="part max de clips instrumentaux dans le train, ex. 0.1")
    args = ap.parse_args()

    clip_dir = CLIPS_DIR / args.preset
    index = clip_dir / "index.csv"
    if not index.exists():
        sys.exit(f"{index} absent : lancer d'abord src/preprocessing/make_clips.py")
    with open(index, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fields = reader.fieldnames

    rng = random.Random(args.seed)
    valid_songs = split_songs(rows, args.valid, rng)

    if args.ncc is not None:
        ncc = ncc_scores(sorted({r["song"] for r in rows}))
        print("NCC quantiles 0/10/25/50/75/100 % :",
              np.percentile(list(ncc.values()), [0, 10, 25, 50, 75, 100]).round(3))
        rows = [r for r in rows if ncc[r["song"]] >= args.ncc]
        print(f"NCC >= {args.ncc} : {len({r['song'] for r in rows})}/{len(ncc)} chansons gardées")

    train = [r for r in rows if r["song"] not in valid_songs]
    valid = [r for r in rows if r["song"] in valid_songs]
    summary("train", train)
    summary("valid", valid)
    if args.instru_max is not None:
        train = cap_instrumental(train, args.instru_max, rng)
        summary("train", train)

    for name, split in [("train", train), ("valid", valid)]:
        with open(clip_dir / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(split)

    mean, std = spectro_stats(clip_dir, train, rng)
    np.savez(clip_dir / "stats.npz", mean=mean, std=std)
    print(f"-> {clip_dir}/train.csv, valid.csv, stats.npz")


if __name__ == "__main__":
    main()
