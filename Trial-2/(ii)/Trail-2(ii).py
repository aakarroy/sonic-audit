import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchaudio
from tqdm.auto import tqdm
from sklearn.metrics import average_precision_score, classification_report, f1_score
from transformers import ASTFeatureExtractor, ASTForAudioClassification

ANNOTATIONS_FILE = r"UrbanSound8K.csv"
AUDIO_DIR = r"urbansound8k"
MODEL_NAME = "MIT/ast-finetuned-audioset-10-10-0.4593"

TARGET_SR = 16000
NUM_SAMPLES = TARGET_SR * 4
NUM_CLASSES = 10

class UrbanSound(Dataset):
    """Same Stage A dataset: returns raw 4s mono waveform (1, 64000) + multi-hot target (10,)."""

    def __init__(self, annotations_file, audio_dir, folds, target_sr=TARGET_SR, num_samples=NUM_SAMPLES):
        df = pd.read_csv(annotations_file)
        self.annotations = df[df["fold"].isin(folds)].reset_index(drop=True)
        self.audio_dir = audio_dir
        self.target_sr = target_sr
        self.num_samples = num_samples
        self._resampler = {}

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        audio_sample_path = self._get_audio_sample_path(idx)
        label = self._get_audio_sample_label(idx)

        target = torch.zeros(NUM_CLASSES, dtype=torch.float32)
        target[label] = 1.0

        signal, sr = torchaudio.load(audio_sample_path)
        signal = self._resample(signal, sr)
        signal = self._mono(signal)
        signal = self._cut(signal)
        signal = self._right_pad(signal)
        return signal, target

    def _get_audio_sample_path(self, idx):
        row = self.annotations.iloc[idx]
        fold = f"fold{row['fold']}"
        return os.path.join(self.audio_dir, fold, str(row["slice_file_name"]))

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

device = "cuda" if torch.cuda.is_available() else "cpu"
use_amp = device == "cuda"

train_dataset = UrbanSound(ANNOTATIONS_FILE, AUDIO_DIR, [1, 2, 3, 4, 5, 6, 7, 8])
val_dataset   = UrbanSound(ANNOTATIONS_FILE, AUDIO_DIR, [9])
test_dataset  = UrbanSound(ANNOTATIONS_FILE, AUDIO_DIR, [10])

BATCH_SIZE = 16
train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
val_dataloader   = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
test_dataloader  = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

feature_extractor = ASTFeatureExtractor.from_pretrained(MODEL_NAME)

model = ASTForAudioClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_CLASSES,
    ignore_mismatched_sizes=True,
).to(device)

spec_augment = nn.Sequential(
    torchaudio.transforms.FrequencyMasking(freq_mask_param=24, iid_masks=True),
    torchaudio.transforms.TimeMasking(time_mask_param=48, iid_masks=True),
).to(device)


def apply_waveform_mixup(signals: torch.Tensor, targets: torch.Tensor, prob: float = 0.5):
    """Blend two waveforms on CPU before AST feature extraction."""
    if torch.rand(1).item() < prob:
        perm = torch.randperm(signals.size(0))
        lam = torch.empty(signals.size(0), 1, 1).uniform_(0.3, 0.7)
        signals = lam * signals + (1.0 - lam) * signals[perm]
        targets = torch.maximum(targets, targets[perm])
    return signals, targets


def waveforms_to_ast_inputs(signals: torch.Tensor, augment: bool = False) -> torch.Tensor:
    """
    Convert raw waveforms (B, 1, 64000) -> AST input_values (B, 1024, 128) on GPU.
    """
    waveforms_np = [w.numpy() for w in signals.squeeze(1)]
    inputs = feature_extractor(
        waveforms_np,
        sampling_rate=TARGET_SR,
        return_tensors="pt",
    )["input_values"].to(device, non_blocking=True)

    if augment:
        inputs = inputs.transpose(1, 2).unsqueeze(1)
        inputs = spec_augment(inputs)
        inputs = inputs.squeeze(1).transpose(1, 2)

    return inputs

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=1e-2)
loss_func = nn.BCEWithLogitsLoss()
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

epochs = 4
best_val_map = -1.0
checkpoint_path = r"Trial-2\(ii)\ast_multilabel.pt"

for epoch in range(epochs):
    model.train()
    train_loss = 0.0
    train_samples = 0
    train_bar = tqdm(train_dataloader, desc=f"Epoch {epoch + 1}/{epochs} [Train]")

    for signals, targets in train_bar:
        signals, targets = apply_waveform_mixup(signals, targets, prob=0.5)
        input_values = waveforms_to_ast_inputs(signals, augment=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad()

        with torch.amp.autocast(device_type=device, enabled=use_amp):
            outputs = model(input_values=input_values)
            loss = loss_func(outputs.logits, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        train_loss += loss.item() * signals.size(0)
        train_samples += signals.size(0)
        train_bar.set_postfix(loss=f"{loss.item():.4f}")

    avg_train_loss = train_loss / train_samples

    model.eval()
    val_loss = 0.0
    val_samples = 0
    val_probs_list, val_targets_list = [], []

    with torch.no_grad():
        for signals, targets in tqdm(val_dataloader, desc=f"Epoch {epoch + 1}/{epochs} [Val]"):
            input_values = waveforms_to_ast_inputs(signals, augment=False)
            targets = targets.to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device, enabled=use_amp):
                outputs = model(input_values=input_values)
                loss = loss_func(outputs.logits, targets)

            val_loss += loss.item() * signals.size(0)
            val_samples += signals.size(0)
            val_probs_list.append(torch.sigmoid(outputs.logits).float().cpu().numpy())
            val_targets_list.append(targets.cpu().numpy())

    avg_val_loss = val_loss / val_samples
    val_probs = np.vstack(val_probs_list)
    val_targets = np.vstack(val_targets_list)
    val_preds = (val_probs >= 0.5).astype(int)

    val_f1 = f1_score(val_targets, val_preds, average="macro", zero_division=0)
    val_map = average_precision_score(val_targets, val_probs, average="macro")

    print(
        f"Epoch {epoch + 1}/{epochs} | "
        f"Train Loss: {avg_train_loss:.4f} | "
        f"Val Loss: {avg_val_loss:.4f} | Val Macro F1: {val_f1:.3f} | Val mAP: {val_map:.3f}"
    )

    if val_map > best_val_map:
        best_val_map = val_map
        torch.save(model.state_dict(), checkpoint_path)
        print(f"  -> Saved best AST model to {checkpoint_path} (val_mAP={best_val_map:.3f})")

meta_df = pd.read_csv(ANNOTATIONS_FILE)
id_to_class = meta_df[["classID", "class"]].drop_duplicates().set_index("classID")["class"].to_dict()
class_names = [id_to_class[i] for i in range(NUM_CLASSES)]

model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
model.eval()

test_probs_list, test_targets_list = [], []
with torch.no_grad():
    for signals, targets in tqdm(test_dataloader, desc="Testing AST on Fold 10"):
        input_values = waveforms_to_ast_inputs(signals, augment=False)
        with torch.amp.autocast(device_type=device, enabled=use_amp):
            outputs = model(input_values=input_values)

        test_probs_list.append(torch.sigmoid(outputs.logits).float().cpu().numpy())
        test_targets_list.append(targets.numpy())

test_probs = np.vstack(test_probs_list)
test_targets = np.vstack(test_targets_list)
test_preds = (test_probs >= 0.5).astype(int)

test_f1 = f1_score(test_targets, test_preds, average="macro", zero_division=0)
test_map = average_precision_score(test_targets, test_probs, average="macro")

print(f"\nAST Fold 10 Results -> Macro F1 (@0.5): {test_f1:.3f} | mAP: {test_map:.3f}\n")
print(classification_report(test_targets, test_preds, target_names=class_names, digits=3, zero_division=0))