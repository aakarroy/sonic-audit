import os
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchaudio
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import classification_report, f1_score, average_precision_score

ANNOTATIONS_FILE = r"UrbanSound8K.csv"
AUDIO_DIR = r"urbansound8k"
TARGET_SR = 16000
NUM_SAMPLES = TARGET_SR * 4
checkpoint_path = Path(r"Trial-2\(i)")
NUM_CLASSES = 10


class UrbanSound(Dataset):
    def __init__(self, annotations_file, audio_dir, folds, target_sr, num_samples, transformations=None):
        df = pd.read_csv(annotations_file)
        self.annotations = df[df["fold"].isin(folds)].reset_index(drop=True)
        self.audio_dir = audio_dir
        self.target_sr = target_sr
        self.num_samples = num_samples
        self.transformations = transformations
        self._resampler = {}

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        audio_sample_path = self._get_audio_sample_path(idx)
        label = self._get_audio_sample_label(idx)
        target = torch.zeros(10,dtype=torch.float32)
        target[label] = 1.0
        signal, sr = torchaudio.load(audio_sample_path)

        signal = self._resample(signal, sr)
        signal = self._mono(signal)
        signal = self._cut(signal)
        signal = self._right_pad(signal)
        if self.transformations is not None:
            signal = self.transformations(signal)
        return signal, target

    def _get_audio_sample_path(self, idx):
        fold = f"fold{self.annotations.iloc[idx, 5]}"
        return os.path.join(self.audio_dir, fold, str(self.annotations.iloc[idx, 0]))

    def _get_audio_sample_label(self, idx):
        return int(self.annotations.iloc[idx]["classID"])

    def _resample(self, signal, sr):
        if sr != self.target_sr:
            if sr not in self._resampler:
                self._resampler[sr] = torchaudio.transforms.Resample(sr, self.target_sr)
            signal = self._resampler[sr](signal)
        return signal

    def _mono(self, signal):
        if signal.shape[0] > 1:
            return torch.mean(signal, dim=0, keepdim=True)
        return signal

    def _cut(self, signal):
        if signal.shape[1] > self.num_samples:
            return signal[:, : self.num_samples]
        return signal

    def _right_pad(self, signal):
        if signal.shape[1] < self.num_samples:
            num_missing = self.num_samples - signal.shape[1]
            return F.pad(signal, (0, num_missing))
        return signal


class CNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.NN = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            # Block 2
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            # Block 3
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            # Block 4
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.NN(x)


train_dataset = UrbanSound(ANNOTATIONS_FILE, AUDIO_DIR, [1, 2, 3, 4, 5, 6, 7, 8], TARGET_SR, NUM_SAMPLES)
val_dataset   = UrbanSound(ANNOTATIONS_FILE, AUDIO_DIR, [9], TARGET_SR, NUM_SAMPLES,)
test_dataset  = UrbanSound(ANNOTATIONS_FILE, AUDIO_DIR, [10], TARGET_SR, NUM_SAMPLES,)

train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2)
val_dataloader   = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)
test_dataloader  = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2)

base_mel= nn.Sequential(
    torchaudio.transforms.MelSpectrogram(
        sample_rate=TARGET_SR,
        n_fft=2048,
        hop_length=512,
        n_mels=64,
    ),
    torchaudio.transforms.AmplitudeToDB(stype="power", top_db=80.0),
)
spec_augment = nn.Sequential(
    torchaudio.transforms.FrequencyMasking(freq_mask_param=20,iid_masks=True),
    torchaudio.transforms.TimeMasking(time_mask_param=20,iid_masks=True)
)

def waveform_to_specs(signals: torch.Tensor, augment:bool):
    specs = base_mel(signals)
    mean = specs.mean(dim=(-2,-1),keepdim=True)
    std = specs.std(dim=(-2,-1),keepdim=True) + 1e-6
    specs = (specs - mean) / std
    if augment:
        specs = spec_augment(specs)
    return specs

def apply_waveform_mixup(signals: torch.Tensor, targets: torch.Tensor, prob:float = 0.5):
    if torch.rand(1).item() < prob:
        perm = torch.randperm(signals.size(0), device=signals.device)
        lam = torch.empty(signals.size(0), 1, 1, device=signals.device).uniform_(0.3, 0.7)
        signals = lam * signals + (1.0 - lam) * signals[perm]
        targets = torch.maximum(targets, targets[perm])
    return signals, targets


device = "cuda" if torch.cuda.is_available() else "cpu"
model = CNN().to(device)
optimizer = torch.optim.Adam(model.parameters(),lr=0.001)
loss_func = nn.BCEWithLogitsLoss()
epochs = 20
best_val_loss = float('inf')

for i in range(epochs):
    model.train()
    train_loss = 0.0
    train_samples = 0
    train_bar = tqdm(train_dataloader,desc=f"Epoch {i+1}/{epochs}")
    for batch in train_bar:
        signals, targets = batch
        signals, targets = apply_waveform_mixup(signals,targets)
        signals, targets = signals.to(device), targets.to(device)
        specs = waveform_to_specs(signals,True)
        optimizer.zero_grad()
        logits = model(specs)
        loss = loss_func(logits,targets)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()*signals.size(0)
        train_samples +=signals.size(0)
        train_bar.set_postfix(loss=f"{loss.item()}")

    avg_train_loss = train_loss / train_samples

    model.eval()
    val_loss = 0.0
    val_samples = 0
    val_probs_list, val_target_list = [],[]
    val_bar = tqdm(val_dataloader,desc=f"Epoch {i+1}/{epochs}")
    with torch.no_grad():
        for batch in val_bar:
            signals, targets = batch
            signals = waveform_to_specs(signals,False)
            signals, targets = signals.to(device), targets.to(device)
            logits = model(signals)
            loss = loss_func(logits,targets)
            val_loss += loss.item()*signals.size(0)
            val_samples+=signals.size(0)
            val_probs_list.append(torch.sigmoid(logits).cpu().numpy())
            val_target_list.append(targets.cpu().numpy())
            val_bar.set_postfix(loss=f"{loss.item()}")

    avg_val_loss = val_loss/len(val_dataloader)
    val_probs = np.vstack(val_probs_list)
    val_targets = np.vstack(val_target_list)
    val_preds = (val_probs >= 0.5).astype(int)

    val_f1 = f1_score(val_targets, val_preds, average="macro", zero_division=0)
    val_map = average_precision_score(val_targets, val_probs, average="macro")
    print(
        f"Epoch {i + 1}/{epochs} | "
        f"Train Loss: {avg_train_loss:.4f} | "
        f"Val Loss: {avg_val_loss:.4f} | Val Macro F1: {val_f1:.3f} | Val mAP: {val_map:.3f}"
    )
    if avg_val_loss<best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(model.state_dict(),checkpoint_path/"model-2(i).pt")

meta_df = pd.read_csv(ANNOTATIONS_FILE)
id_to_class = meta_df[["classID", "class"]].drop_duplicates().set_index("classID")["class"].to_dict()
class_names = [id_to_class[i] for i in range(NUM_CLASSES)]

model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
model.eval()

test_probs_list, test_targets_list = [], []
with torch.no_grad():
    for signals, targets in tqdm(test_dataloader, desc="Testing on Fold 10"):
        signals = signals.to(device)
        specs = waveform_to_specs(signals, augment=False)
        logits = model(specs)

        test_probs_list.append(torch.sigmoid(logits).cpu().numpy())
        test_targets_list.append(targets.numpy())

test_probs = np.vstack(test_probs_list)
test_targets = np.vstack(test_targets_list)
test_preds = (test_probs >= 0.5).astype(int)

test_f1 = f1_score(test_targets, test_preds, average="macro", zero_division=0)
test_map = average_precision_score(test_targets, test_probs, average="macro")

print(f"\nFold 10 Results -> Macro F1 (@0.5): {test_f1:.3f} | mAP: {test_map:.3f}\n")
print(classification_report(test_targets, test_preds, target_names=class_names, digits=3, zero_division=0))