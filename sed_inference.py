import librosa
import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch
from tqdm import tqdm
from transformers import ASTFeatureExtractor, ASTForAudioClassification
import json
from scipy.ndimage import median_filter


MODEL_NAME = "MIT/ast-finetuned-audioset-10-10-0.4593"

device = "cuda" if torch.cuda.is_available() else "cpu"

class Data(Dataset):
    def __init__(self,windows:list,start_secs:list) -> None:
        super().__init__()
        self.windows = windows
        self.start_secs = start_secs

    def __len__(self):
        return len(self.start_secs)

    def __getitem__(self,idx):
        return self.windows[idx], self.start_secs[idx]

def load_model(model_path,model_name):
    model = ASTForAudioClassification.from_pretrained(
            model_name,
            num_labels = 10,
            ignore_mismatched_sizes = True
        )
    model_path = model_path
    state_dict = torch.load(model_path,map_location=device,weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    return model

def slice_audio(signal:np.ndarray, sr, window_sec:int, hop_sec:int):
    windows = []
    start_secs = []
    window_samples = window_sec*sr
    hop_samples = hop_sec*sr
    for start_sample in range(0,len(signal),hop_samples):
        chunk = signal[start_sample : start_sample + window_samples]
        # print(f"Start Sample: {start_sample} -> End Sample: {start_sample + window_samples}")
        if(len(chunk)<window_samples):
            chunk = np.pad(chunk,(0,window_samples-len(chunk)))
        windows.append(chunk)
        start_secs.append(start_sample // sr)

        if(start_sample + window_samples >= len(signal)):
            break
    return windows, start_secs

def waveforms_to_ast_inputs(signals, augment: bool = False) -> torch.Tensor:
    """
    Convert raw waveforms (B, 1, 64000) -> AST input_values (B, 1024, 128) on GPU.
    """
    feature_extractor = ASTFeatureExtractor.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593")
    waveforms_np = [w.numpy() for w in signals.squeeze(1)]
    inputs = feature_extractor(
        waveforms_np,
        sampling_rate=16000,
        return_tensors="pt",
    )["input_values"].to(device, non_blocking=True)
    return inputs.to(device,non_blocking=True)

def predict_windows(windows, start_secs,model_path):
    data = Data(windows,start_secs)
    data_loader = DataLoader(data,batch_size=8,shuffle=False)
    model = load_model(model_path,MODEL_NAME)
    model.eval()
    window_prob = []
    with torch.inference_mode():
        for window, start_sec in tqdm(data_loader,desc=f"Model Inference"):
            input_value = waveforms_to_ast_inputs(window,augment=False)
            with torch.amp.autocast(device_type=device,enabled=device=="cuda"):
                outputs = model(input_value)
                probs = torch.sigmoid(outputs.logits)
            window_prob.append(probs.float().cpu().numpy())
    return np.vstack(window_prob)

CLASS_NAMES = [
    "air_conditioner",
    "car_horn",
    "children_playing",
    "dog_bark",
    "drilling",
    "engine_idling",
    "gun_shot",
    "jackhammer",
    "siren",
    "street_music",
]

def aggregate_timeline(windows_prob: np.ndarray, start_secs: list, total_seconds: int, window_sec: int = 4) -> np.ndarray:
    prob_sum = np.zeros((total_seconds, windows_prob.shape[1]), dtype=np.float32)
    counts = np.zeros((total_seconds, 1), dtype=np.float32)

    for i in range(len(windows_prob)):
        s = start_secs[i]
        end = min(s + window_sec, total_seconds)
        prob_sum[s:end] += windows_prob[i]
        counts[s:end] += 1.0

    timeline = prob_sum / np.maximum(counts, 1.0)
    return timeline


def postprocess_timeline(
    timeline: np.ndarray,
    high_thresh: float = 0.55,
    low_thresh: float = 0.35,
    median_size: int = 3,
):
    smoothed = median_filter(timeline, size=(median_size, 1))

    total_seconds, num_classes = smoothed.shape
    active = np.zeros((total_seconds, num_classes), dtype=int)

    for c in range(num_classes):
        is_on = False
        for t in range(total_seconds):
            p = smoothed[t, c]
            if not is_on and p >= high_thresh:
                is_on = True
            elif is_on and p < low_thresh:
                is_on = False
            active[t, c] = int(is_on)

    return smoothed, active


def extract_events(active: np.ndarray, smoothed: np.ndarray, class_names: list) -> list[dict]:
    events = []
    total_seconds, num_classes = active.shape

    for c in range(num_classes):
        in_event = False
        start_sec = 0

        for t in range(total_seconds):
            if active[t, c] == 1 and not in_event:
                in_event = True
                start_sec = t
            elif active[t, c] == 0 and in_event:
                in_event = False
                peak = float(smoothed[start_sec:t, c].max())
                events.append({
                    "sound": class_names[c],
                    "start_sec": int(start_sec),
                    "end_sec": int(t),
                    "peak_confidence": round(peak, 3),
                })

        if in_event:
            peak = float(smoothed[start_sec:total_seconds, c].max())
            events.append({
                "sound": class_names[c],
                "start_sec": int(start_sec),
                "end_sec": int(total_seconds),
                "peak_confidence": round(peak, 3),
            })

    events.sort(key=lambda e: (e["start_sec"], -e["peak_confidence"]))
    return events


def inference(audio,sr,model_path,output_json):
    windows, start_secs = slice_audio(audio, sr, window_sec=4, hop_sec=1)
    window_prob = predict_windows(windows, start_secs,model_path)
    total_seconds = int(np.ceil(len(audio) / sr))
    timeline = aggregate_timeline(window_prob, start_secs, total_seconds, window_sec=4)
    smoothed, active = postprocess_timeline(timeline, high_thresh=0.55, low_thresh=0.35, median_size=3)
    events = extract_events(active, smoothed, CLASS_NAMES)

    with open(output_json, "w") as f:
        json.dump(events, f, indent=2)

    print(f"\nDetected {len(events)} sound events (saved to {output_json}):")
    return events

# 'dog_bark' 0 'children_playing' 1 'car_horn' 2 'air_conditioner' 3 'street_music' 4
# 'gun_shot' 5 'siren' 6 'engine_idling' 7 'jackhammer' 8 'drilling' 9 


# with open("/kaggle/working/sed_events.json","r") as f:
#     predictions = json.load(f)

# print(predictions)
# total_seconds = int(np.ceil(len(audio) / sr))
# output_seconds = 0
# per_class_seconds = {}
# for pred in predictions:
#     output_seconds += pred["end_sec"] - pred["start_sec"]
#     if(pred["sound"] not in per_class_seconds.keys()):
#         per_class_seconds[pred["sound"]] = pred["end_sec"] - pred["start_sec"]
#     else :
#         per_class_seconds[pred["sound"]]+= pred["end_sec"] - pred["start_sec"]
# print(output_seconds)
# print(per_class_seconds)
# percentage_of_quiet = (output_seconds/total_seconds)*100
# print(percentage_of_quiet)
# percentage_of_each_class = {}
# for i in per_class_seconds:
#    percentage_of_each_class[i] = round((per_class_seconds[i]/output_seconds)*100,2)
# print(percentage_of_each_class)

# ANNOYANCE_WEIGHTS = {
#     "jackhammer":       1.00,
#     "drilling":         0.95,
#     "gun_shot":         1.00,
#     "siren":            0.90,
#     "car_horn":         0.85,
#     "dog_bark":         0.65,
#     "engine_idling":    0.55,
#     "air_conditioner":  0.40,
#     "street_music":     0.45,
#     "children_playing": 0.30,
# }
# score = 0
# for i in percentage_of_each_class:
#     score += weights[i]*percentage_of_each_class[i]
# print(score)


# import librosa
# import numpy as np
# import matplotlib.pyplot as plt

# signal, sr = librosa.load(r"audio_resources\noise.wav",sr=16000,mono=True)

# s = np.abs(librosa.stft(signal,n_fft=2048,hop_length=512))

# freqs = librosa.fft_frequencies(sr=sr,n_fft=2048)
# a_weights_db = librosa.A_weighting(freqs)
# a_weights_amp = librosa.db_to_amplitude(a_weights_db)

# S_a_weighted = s * a_weights_amp[:, np.newaxis]

# rms_raw_frames = librosa.feature.rms(S=s,frame_length=2048)[0]
# rms_a_frames = librosa.feature.rms(S=S_a_weighted,frame_length=2048)[0]
# frame_times = librosa.frames_to_time(np.arange(len(rms_raw_frames)),sr=sr,hop_length=512)

# total_secs = max(1,int(np.ceil(len(signal)/sr)))
# seconds, raw_1s, a_1s = [], [], []
# for sec in range(total_secs):
#     mask = (frame_times >= sec) & (frame_times < sec + 1)   # Boolean filter for all frames inside [sec, sec+1)
#     if np.any(mask):
#         raw_1s.append(np.sqrt(np.mean(rms_raw_frames[mask] ** 2)))  # Exact RMS pooling
#         a_1s.append(np.sqrt(np.mean(rms_a_frames[mask] ** 2)))
#         seconds.append(sec)
# raw_dbfs = librosa.amplitude_to_db(np.array(raw_1s), ref=1.0, amin=1e-5, top_db=None)
# a_dbfs = librosa.amplitude_to_db(np.array(a_1s), ref=1.0, amin=1e-5, top_db=None)

# mel_spec = librosa.feature.melspectrogram(
#     y = signal,
#     sr = sr,
#     n_fft= 2048,
#     hop_length=512,
#     n_mels = 64
# )
# # fig, axs = plt.subplots(2,1)
# # axs[0].plot(seconds, raw_dbfs, label="Raw RMS (dBFS)", linestyle="--", alpha=0.8)
# # axs[0].plot(seconds, a_dbfs, label="A-Weighted RMS (dBFS)", linewidth=2)

# log_mel_spec = librosa.power_to_db(mel_spec,ref=np.max)
# img = librosa.display.specshow(log_mel_spec,sr=sr,hop_length=512,)
# plt.colorbar(img)
# plt.show()