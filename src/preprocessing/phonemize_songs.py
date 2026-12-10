"""
Phonémise toutes les chansons : python src/preprocessing/phonemize_songs.py
- pour chaque wav de songs/ : phonemize_song(id) -> phones/<id>.json
- langue non supportée : sautée. Erreur : notée dans logs/phonemize_failed.txt
- à la fin : tableau par langue (% de lignes refaites mot par mot, % de phonèmes inconnus)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/, pour lancer avec python src/.../script.py
import json
from collections import Counter

import tqdm
from codecarbon import EmissionsTracker

from const import SONGS_DIR, PHONES_DIR, LOGS_DIR, PHONE2ID
from preprocessing.lyrics_preprocessing import phonemize_song


def print_stats(stats):
    """Par langue : nb de chansons, % de lignes refaites mot par mot, % de phonèmes inconnus
    (hors inventaire jhuang448, donc classe 70) et les inconnus les plus fréquents."""
    print("\nlangue  chansons  lignes_repli  phonèmes  inconnus  top inconnus")
    for lang, s in sorted(stats.items()):
        n_phones = sum(s["phones"].values())
        unk = Counter({p: n for p, n in s["phones"].items() if p not in PHONE2ID})
        print(f"{lang:6} {s['songs']:9} {100 * s['fallback'] / max(s['lines'], 1):11.1f}% "
              f"{n_phones:9} {100 * sum(unk.values()) / max(n_phones, 1):7.1f}%  {unk.most_common(10)}")


def main():
    PHONES_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    # chansons annotées dont on a l'audio
    ids = sorted(p.stem for p in SONGS_DIR.glob("*.wav"))
    stats = {}  # langue -> compteurs
    skipped_lang, failed = 0, []

    for song_id in tqdm.tqdm(ids):
        out_path = PHONES_DIR / f"{song_id}.json"
        if out_path.exists():  # déjà fait
            song = json.loads(out_path.read_text(encoding="utf-8"))
        else:
            try:
                song = phonemize_song(song_id)
            except Exception as e:
                failed.append(f"{song_id} {e!r}")
                continue
            if song is None:
                skipped_lang += 1
                continue
            out_path.write_text(json.dumps(song, ensure_ascii=False), encoding="utf-8")

        if song["lang"] not in stats:
            stats[song["lang"]] = {"songs": 0, "lines": 0, "fallback": 0, "phones": Counter()}
        s = stats[song["lang"]]
        s["songs"] += 1
        s["lines"] += song["n_lines"]
        s["fallback"] += song["n_fallback"]
        for w in song["words"]:
            s["phones"].update(w["phones"])

    print(f"\n{len(ids)} chansons, {skipped_lang} langue non supportée, {len(failed)} échecs")
    if failed:
        (LOGS_DIR / "phonemize_failed.txt").write_text("\n".join(failed) + "\n")
        print(f"échecs -> {LOGS_DIR / 'phonemize_failed.txt'}")
    print_stats(stats)


if __name__ == "__main__":
    with EmissionsTracker(project_name=Path(__file__).stem) as tracker:
        main()
