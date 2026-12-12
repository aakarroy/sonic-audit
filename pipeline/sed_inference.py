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
