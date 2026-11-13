import numpy as np

arr = np.load('/home/lhenkel/Projects/karaoke/data/f0_tismir/0a0a723686924d228daef2a2f692d437.f0.npz')


# for k in arr.keys():
#     print(k)
#     print(arr[k])
sample_rate = 22050
f0 = arr['f0']
corr_vector = arr['corr_vector']
time_r = arr['time_r']

calculated_hop_length = int(time_r * sample_rate)

import numpy as np
import librosa

# 1. Apply the correlation vector to the magnitudes
# f0: (72, 3370), corr_vector: (3370,)
# We multiply each column (time frame) by its corresponding correlation value
reconstructed_spectrogram = f0 * corr_vector

# 2. Estimate phase using Griffin-Lim
# librosa.griffinlim expects (frequency, time)
audio_waveform = librosa.griffinlim(reconstructed_spectrogram)

# 3. Save or play the result
import soundfile as sf
sf.write('reconstructed_audio.wav', audio_waveform, samplerate=22050)
