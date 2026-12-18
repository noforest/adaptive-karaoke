"""
Découpe les chansons en clips de 30 s : python src/preprocessing/make_clips.py [--preset park]
- pour chaque spectro de spectro/<preset>/ qui a son phones/<id>.json dans une langue de LANG_TRANSLATION
- un clip complet toutes les 10 s, plus un dernier calé sur la fin (pas de padding)
- cible : ids des phonèmes des mots entièrement dans le clip, espace (69) entre deux mots.
  Un mot coupé par un bord est retiré de la cible (il est entier dans un clip voisin)
- aucun mot ne touche le clip : cible [72] (instrumental). Que des mots coupés : clip jeté
- écrit clips/<preset>/<id>_<k>.npz (spectro float16, ids, text, t0) et clips/<preset>/index.csv.
  text = les mots de la cible séparés par des espaces ("" si instrumental), pour le debug et le DTW
- relancer reprend où il s'est arrêté (les clips déjà écrits sont sautés)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/, pour lancer avec python src/.../script.py
import csv
import json

import numpy as np
import tqdm
from codecarbon import EmissionsTracker

from const import CLIPS_DIR, PHONES_DIR, PHONE2ID, SPACE_ID, UNK_ID, INSTRU_ID, SEGMENT_LENGTH
from preprocessing.audio_preprocessing import spectro_dir, model_params_from_cli
from preprocessing.audio_slices import clip_starts, get_clip
from preprocessing.lyrics_preprocessing import LANG_TRANSLATION


def clip_target(words, t0, t1):
    """Cible CTC du clip [t0, t1] : (liste d'ids, texte des mots), ([INSTRU_ID], "") si aucun
    mot ne touche le clip, None si ses seuls mots sont coupés par les bords (on y chante, cible vide)."""
    inside = [w for w in words if w["start"] >= t0 and w["end"] <= t1]
    touching = [w for w in words if w["end"] > t0 and w["start"] < t1]
    if not touching:
        return [INSTRU_ID], ""
    if not inside:
        return None

    ids = []
    for word in inside:
        if ids:
            ids.append(SPACE_ID)
        for phone in word["phones"]:
            ids.append(PHONE2ID.get(phone, UNK_ID))
    return ids, " ".join(word["text"] for word in inside)


def ctc_ok(ids, n_frames):
    """La CTC a besoin d'une frame par id, plus un blank entre deux ids identiques."""
    repeats = 0
    for a, b in zip(ids, ids[1:]):
        if a == b:
            repeats += 1
    return n_frames >= len(ids) + repeats


def make_clips(model_params):
    in_dir = spectro_dir(model_params)
    out_dir = CLIPS_DIR / in_dir.name  # clips/brazier/, clips/park/, ...
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{in_dir} -> {out_dir}")

    counts = {"chansons": 0, "sans json": 0, "langue écartée": 0, "trop courtes": 0,
              "clips": 0, "dont instrumentaux": 0, "jetés (mots coupés)": 0, "jetés (CTC)": 0}
    rows = []

    for spectro_path in tqdm.tqdm(sorted(in_dir.glob("*.npy"))):
        song_id = spectro_path.stem
        json_path = PHONES_DIR / f"{song_id}.json"
        if not json_path.exists():
            counts["sans json"] += 1
            continue
        song = json.loads(json_path.read_text(encoding="utf-8"))
        if song["lang"] not in LANG_TRANSLATION.values():  # garde-fou contre un vieux json
            counts["langue écartée"] += 1
            continue

        S = np.load(spectro_path, mmap_mode="r")  # ne lit du disque que les clips à écrire
        starts = clip_starts(S.shape[1], model_params)
        if not starts:
            counts["trop courtes"] += 1
            continue
        counts["chansons"] += 1
        words = sorted(song["words"], key=lambda w: w["start"])

        for k, start in enumerate(starts):
            clip, t0 = get_clip(S, start, model_params)
            target = clip_target(words, t0, t0 + SEGMENT_LENGTH)
            if target is None:
                counts["jetés (mots coupés)"] += 1
                continue
            ids, text = target
            if not ctc_ok(ids, clip.shape[1]):
                counts["jetés (CTC)"] += 1
                continue

            name = f"{song_id}_{k}.npz"
            clip_path = out_dir / name
            if not clip_path.exists():
                # écrit dans un .tmp puis renomme : un arrêt en plein milieu ne laisse pas de clip corrompu
                tmp_path = clip_path.with_suffix(".tmp")
                with open(tmp_path, "wb") as f:
                    np.savez(f, spectro=clip.astype(np.float16), ids=np.array(ids, dtype=np.int16), text=text, t0=t0)
                tmp_path.rename(clip_path)

            instrumental = ids == [INSTRU_ID]
            counts["clips"] += 1
            counts["dont instrumentaux"] += instrumental
            rows.append([name, song_id, song["lang"], f"{t0:.2f}", len(ids), int(instrumental)])

    # réécrit en entier à chaque lancement, donc complet même après une reprise
    with open(out_dir / "index.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "song", "lang", "t0", "n_ids", "instrumental"])
        writer.writerows(rows)

    print()
    for name, n in counts.items():
        print(f"{name:22} {n}")
    print(f"index -> {out_dir / 'index.csv'}")


if __name__ == "__main__":
    model_params = model_params_from_cli("Clips de 30 s : spectro/<params>/ + phones/ -> clips/<params>/")
    with EmissionsTracker(project_name=Path(__file__).stem) as tracker:
        make_clips(model_params)
