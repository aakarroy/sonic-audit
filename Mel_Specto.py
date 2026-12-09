import librosa
import numpy as np
import matplotlib.pyplot as plt

violin, sr = librosa.load(r"audio_resources\voice.wav",sr=16000)

mel_spec = librosa.feature.melspectrogram(
    y=violin,
    sr=sr,
    n_fft=1024,
    hop_length=512,
    n_mels = 64
)
filter_bands = librosa.filters.mel(
    n_fft=1024,sr=sr,n_mels=64
)
librosa.display.specshow(filter_bands,sr=sr)
plt.colorbar()

# log_mel_spec = librosa.power_to_db(mel_spec,ref=np.max)
# # librosa.display.waveshow(log_mel_spec)
# librosa.display.specshow(
#     log_mel_spec,
#     sr = sr,
#     hop_length=512,
#     x_axis="time",
#     y_axis="mel"
# )
plt.show()
