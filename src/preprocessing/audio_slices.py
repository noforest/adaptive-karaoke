import matplotlib.pyplot as plt
import librosa.display
from const import *


def fps(model_params):
    """Frames par seconde du spectrogramme (100 pour sr=16000, hop=160)."""
    return model_params["sr"] / model_params["hop"]


def clip_starts(n_frames, model_params, seg_s=SEGMENT_LENGTH, step_s=SEGMENT_STEP):
    """Frames de début des clips, tous complets (pas de padding) : un toutes les step_s
    secondes, plus un dernier calé sur la fin pour ne pas perdre les dernières secondes.
    Liste vide si la chanson est plus courte qu'un clip."""
    seg = int(seg_s * fps(model_params))
    step = int(step_s * fps(model_params))
    if n_frames < seg:
        return []
    starts = list(range(0, n_frames - seg + 1, step))
    if starts[-1] + seg < n_frames:
        starts.append(n_frames - seg)
    return starts


def get_clip(S, start, model_params, seg_s=SEGMENT_LENGTH):
    """S: [n_mels, frames] -> (clip [n_mels, seg], t0 en secondes)"""
    f = fps(model_params)
    return S[:, start:start + int(seg_s * f)], start / f


def plot_spectrogram(S, model_params, title="Spectrogramme (clip)"):
    """Affiche un spectrogramme (ou un clip) [n_mels, frames]."""
    plt.figure(figsize=(10, 4))
    librosa.display.specshow(S, sr=model_params["sr"], hop_length=model_params["hop"],
                             x_axis="time", y_axis="mel")
    plt.colorbar(format="%+2.0f dB")
    plt.title(title)
    plt.tight_layout()
    plt.show()