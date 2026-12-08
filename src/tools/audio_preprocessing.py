import librosa
import os
import sys
import tqdm
import numpy as np
from pathlib import Path
from const import *
from codecarbon import EmissionsTracker

## WARNING!
# Reecript les fichiers npz si on run le fichier encore une fois
# Si on veux tester les deux architectures on doit enregister le preprocessing encore une fois pour creeer les fichers .npz
#
# TODO: DALI parameters Skip

def wav_to_spectro():
    """
    Save a log-mel spectrogram (80, frames) per song, 1 frame = 10 ms.

    temps (ms)   0    10   20   30   40   50   60
                 |----|----|----|----|----|----|
    colonne 0    [=========32 ms=====]
    colonne 1         [=========32 ms=====]
    colonne 2              [=========32 ms=====]
    colonne 3                   [=========32 ms=====]
                 <-->
                 10 ms = hop_length

    - sr=16000 : 16 000 échantillons/s, fréquences jusqu'à 8 kHz. Pourquoi : la
      voix tient sous 8 kHz, c'est le standard parole (Whisper, wav2vec) et ~3x
      moins de données qu'en 44,1 kHz.
    - n_fft=512, soit 32 ms : 512 valeurs par cloche, taille de la fenêtre
      d'audio pour calculer une colonne. Pourquoi : la voix est quasi stable
      sur 20-40 ms, donc bon compromis précision fréquence / temps.
    - hop_length=160, soit 10 ms : décalage entre deux colonnes, donc 100
      colonnes/s.
    - n_mels=80 : nombre de bandes de fréquence gardées, espacées comme
      l'oreille (fines en grave, larges en aigu). Pourquoi : compresse les 257
      bins FFT en 80 sans perdre l'info utile, standard (Whisper, Tacotron).
    """
    SPECTRO_DIR.mkdir(exist_ok=True)
    songs_path = os.listdir(SONGS_DIR)
    for song in tqdm.tqdm(songs_path):
        if not song.endswith(".wav"):
            continue
        spectro_path = SPECTRO_DIR / f"{Path(song).stem}.npy"
        if not spectro_path.exists():
            y, _ = librosa.load(SONGS_DIR / song, sr=model_params["sr"]) #sample_rate=16000 (on peut représenter jusqu'à la moitié de sr donc 8Khz)
            ## load le clip de 30 secondes et pas le song en entier
            # ++ si on unitlise les timestamp du text pour debut et la fin
            S = librosa.feature.melspectrogram(y=y, sr=model_params["sr"], n_fft=model_params["fft"], hop_length=model_params["hop"], n_mels=model_params["bin"])
            S_db = librosa.power_to_db(S, ref=np.max)
            np.save(spectro_path, S_db.astype(np.float32))


if __name__ == "__main__":

    with EmissionsTracker(project_name=Path(__file__).stem) as tracker:
        if len(sys.argv) == 5:
            model_params = {'sr': int(sys.argv[1]), 'fft': int(sys.argv[2]), 'hop': int(sys.argv[3]), 'bin': int(sys.argv[4])}
        elif len(sys.argv) == 2 and sys.argv[1] == "park":
            model_params = PARK_2024
        else:
            print("Using default parameters")
            model_params = BRAZIER_2021


        str_mod_params = "".join([str(k) + ': ' + str(v) + ' ' for k, v in model_params.items()])
        print(f"Using model parameters:\n {str_mod_params}")
        wav_to_spectro()
