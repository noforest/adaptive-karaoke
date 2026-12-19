import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/, pour lancer avec python src/.../script.py
import librosa
import tqdm
import numpy as np
import sounddevice as sd
from collections import deque

from const import *
from codecarbon import EmissionsTracker
from preprocessing.audio_preprocessing import model_params_from_cli

# Le flux doit produire les mêmes spectros que l'entraînement du modèle (défaut : brazier).
# Des fft/hop/bin différents donneraient une entrée (n_mels, résolution temporelle) que le
# CRNN n'a jamais vue : impossible de l'exécuter en temps réel sur ce flux.
params = model_params_from_cli("Flux audio du micro -> features du modèle (défaut brazier)")

window_seconds = 1.0       # Audio context used for each feature calculation
interval_seconds = 0.25    # How often to calculate features

window_samples = int(window_seconds * params["sr"])
interval_samples = int(interval_seconds * params["sr"])
block_samples = 512        # Microphone callback block size

audio_buffer = deque(maxlen=window_samples)
samples_since_feature = 0

def process_block(indata):
    global samples_since_feature

    # Use mono float32 samples. For stereo input, average the channels.
    mono = indata.mean(axis=1).astype(np.float32)
    audio_buffer.extend(mono)

    samples_since_feature += len(mono)
    if len(audio_buffer) < window_samples or samples_since_feature < interval_samples:
        return

    samples_since_feature %= interval_samples
    y = np.asarray(audio_buffer, dtype=np.float32)

    S = librosa.feature.melspectrogram(
        y=y,
        sr=params["sr"],
        n_fft=params["fft"],
        hop_length=params["hop"],
        n_mels=params["bin"],
        center=False,
    )
    S_db = librosa.power_to_db(S, ref=np.max)

    # S_db has shape (n_mels, time_frames).
    # Send it to your model, save it, or otherwise process it here.
    print(S_db.shape)

def callback(indata, frames, time_info, status):
    if status:
        print(status)
    process_block(indata)

with sd.InputStream(
    samplerate=params["sr"],
    channels=1,
    dtype="float32",
    blocksize=block_samples,
    callback=callback,
):
    print("Listening; press Ctrl+C to stop.")
    try:
        while True:
            sd.sleep(1000)
    except KeyboardInterrupt:
        pass
