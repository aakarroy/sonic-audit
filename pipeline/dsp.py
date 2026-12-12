import librosa
import numpy as np
import matplotlib.pyplot as plt


def digital_signal_processing(signal,sr):
    s = np.abs(librosa.stft(signal,n_fft=2048,hop_length=512))
    freqs = librosa.fft_frequencies(sr=sr,n_fft=2048)
    a_weights_db = librosa.A_weighting(freqs)
    a_weights_amp = librosa.db_to_amplitude(a_weights_db)
    S_a_weighted = s * a_weights_amp[:, np.newaxis]
    rms_raw_frames = librosa.feature.rms(S=s,frame_length=2048)[0]
    rms_a_frames = librosa.feature.rms(S=S_a_weighted,frame_length=2048)[0]
    frame_times = librosa.frames_to_time(np.arange(len(rms_raw_frames)),sr=sr,hop_length=512)
    total_secs = max(1,int(np.ceil(len(signal)/sr)))
    seconds, raw_1s, a_1s = [], [], []
    for sec in range(total_secs):
        mask = (frame_times >= sec) & (frame_times < sec + 1)   # Boolean filter for all frames inside [sec, sec+1)
        if np.any(mask):
            raw_1s.append(np.sqrt(np.mean(rms_raw_frames[mask] ** 2)))  # Exact RMS pooling
            a_1s.append(np.sqrt(np.mean(rms_a_frames[mask] ** 2)))
            seconds.append(sec)
    raw_dbfs = librosa.amplitude_to_db(np.array(raw_1s), ref=1.0, amin=1e-5, top_db=None)
    a_dbfs = librosa.amplitude_to_db(np.array(a_1s), ref=1.0, amin=1e-5, top_db=None)
    plt.plot(seconds, raw_dbfs, label="Raw RMS (dBFS)", linestyle="--", alpha=0.8)
    plt.plot(seconds, a_dbfs, label="A-Weighted RMS (dBFS)", linewidth=2)
    plt.savefig("plots raw vs. A-weighted loudness")

    return np.array(seconds),a_dbfs,total_secs


