import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/, pour lancer avec python src/.../script.py
import argparse
import librosa
import tqdm
import numpy as np
from const import *
from codecarbon import EmissionsTracker


def spectro_dir(model_params):
    """Un sous-dossier par jeu de paramètres : spectro/brazier/, spectro/park/, sinon
    spectro/sr16000_fft320_hop160_mel80/ pour des paramètres à la main.
    Changer de paramètres écrit donc ailleurs au lieu de réutiliser d'anciens fichiers."""
    p = model_params
    if p == BRAZIER_2021:
        return SPECTRO_DIR / "brazier"
    if p == PARK_2024:
        return SPECTRO_DIR / "park"
    return SPECTRO_DIR / f"sr{p['sr']}_fft{p['fft']}_hop{p['hop']}_mel{p['bin']}"


def wav_to_spectro(model_params):
    """
    Sauve un log-mel spectrogramme [n_mels, frames] float32 par chanson de songs/ (le mix).
    Les fichiers déjà calculés sont sautés, relancer le script reprend où il s'est arrêté.

    Avec BRAZIER_2021 (défaut) :

    temps (ms)   0    10   20   30   40
                 |----|----|----|----|
    colonne 0    [==20 ms==]
    colonne 1         [==20 ms==]
    colonne 2              [==20 ms==]
                 <-->
                 10 ms = hop

    - sr=16000 : fréquences jusqu'à 8 kHz. La voix tient sous 8 kHz, c'est le standard
      parole (Whisper, wav2vec) et ~3x moins de données qu'en 44,1 kHz.
    - n_fft=320, soit 20 ms : taille de la fenêtre d'audio pour calculer une colonne.
      La voix est quasi stable sur 20-40 ms.
    - hop=160, soit 10 ms : décalage entre deux colonnes, donc 100 colonnes/s.
    - n_mels=80 : bandes de fréquence espacées comme l'oreille (fines en grave, larges
      en aigu), compresse les 161 bins FFT en 80.
    - ref=np.max : 0 dB = le maximum de la chanson, normalise le volume entre chansons.
    """
    out_dir = spectro_dir(model_params)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{SONGS_DIR} -> {out_dir}")
    for song in tqdm.tqdm(sorted(SONGS_DIR.glob("*.wav"))):
        spectro_path = out_dir / f"{song.stem}.npy"
        if spectro_path.exists():
            continue
        y, _ = librosa.load(song, sr=model_params["sr"])
        S = librosa.feature.melspectrogram(y=y, sr=model_params["sr"], n_fft=model_params["fft"],
                                           hop_length=model_params["hop"], n_mels=model_params["bin"])
        S_db = librosa.power_to_db(S, ref=np.max)
        np.save(spectro_path, S_db.astype(np.float32))


def model_params_from_cli(description):
    """--preset brazier|park (défaut brazier) ou --params SR FFT HOP BIN -> model_params.
    Partagé avec make_clips.py pour choisir le même dossier de spectros."""
    ap = argparse.ArgumentParser(description=description)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--preset", choices=["brazier", "park"], default="brazier",
                       help="paramètres d'un papier (défaut : brazier)")
    group.add_argument("--params", nargs=4, type=int, metavar=("SR", "FFT", "HOP", "BIN"),
                       help="paramètres à la main, ex. --params 16000 512 160 80")
    args = ap.parse_args()

    if args.params:
        model_params = dict(zip(["sr", "fft", "hop", "bin"], args.params))
    else:
        model_params = {"brazier": BRAZIER_2021, "park": PARK_2024}[args.preset]
    print(f"Paramètres : {model_params}")
    return model_params


if __name__ == "__main__":
    model_params = model_params_from_cli("Log-mel spectrogrammes de songs/ -> spectro/<params>/")
    with EmissionsTracker(project_name=Path(__file__).stem) as tracker:
        wav_to_spectro(model_params)
