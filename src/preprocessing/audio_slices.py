import numpy as np
import matplotlib.pyplot as plt
import librosa.display
from const import *


def fps(model_params):
    """Frames par seconde du spectrogramme (100 pour sr=16000, hop=160)."""
    return model_params["sr"] / model_params["hop"]


def clip_starts(n_frames, model_params, step_s=SEGMENT_STEP):
    """Indices de frame de début de chaque clip."""
    step = int(step_s * fps(model_params))
    # on garde un clip seulement s'il apporte plus de step_s de contenu nouveau
    return [s for s in range(0, n_frames, step) if s == 0 or n_frames - s > step]


def get_clip(S, start, model_params, seg_s=SEGMENT_LENGTH):
    """S: [n_mels, frames] -> (clip [n_mels, seg], n_valid, t0 en secondes)"""
    f = fps(model_params)
    seg = int(seg_s * f)
    clip = S[:, start:start + seg]
    n_valid = clip.shape[1]
    if n_valid < seg:  # dernier clip : padding avec le silence (min en dB), pas 0
        clip = np.pad(clip, ((0, 0), (0, seg - n_valid)), constant_values=S.min())
    return clip, n_valid, start / f


def plot_spectrogram(S, model_params, title="Spectrogramme (clip)"):
    """Affiche un spectrogramme (ou un clip) [n_mels, frames]."""
    plt.figure(figsize=(10, 4))
    librosa.display.specshow(S, sr=model_params["sr"], hop_length=model_params["hop"],
                             x_axis="time", y_axis="mel")
    plt.colorbar(format="%+2.0f dB")
    plt.title(title)
    plt.tight_layout()
    plt.show()