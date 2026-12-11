import sys
sys.path.insert(0, "src")
from dali.dali_reader import list_ids, read_annotation
from preprocessing.lyrics_preprocessing import group_by_line

n_lines, n_bad, n_lost = 0, 0, 0
for song_id in list_ids():
    a = read_annotation(song_id)["annotations"]["annot"]
    groups = group_by_line(a["words"], a["lines"])
    n_lost += len(a["words"]) - sum(len(g) for g in groups)
    for line, group in zip(a["lines"], groups):
        n_lines += 1
        joined = " ".join(w["text"] for w in group)
        if joined.replace(" ", "") != line["text"].replace(" ", ""):
            n_bad += 1
            if n_bad <= 10:
                print(f"{song_id}\n  ligne : {line['text']!r}\n  mots  : {joined!r}")

print(f"{n_lines} lignes, {n_bad} différentes, {n_lost} mots perdus (négatif = mots en double)")
