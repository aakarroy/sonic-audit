import os
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchaudio
from torchsummary import summary
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, confusion_matrix

ANNOTATIONS_FILE = r"/kaggle/input/datasets/chrisfilo/urbansound8k/UrbanSound8K.csv"
AUDIO_DIR = r"/kaggle/input/datasets/chrisfilo/urbansound8k"
TARGET_SR = 16000
NUM_SAMPLES = TARGET_SR * 4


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
        signal, sr = torchaudio.load(audio_sample_path)

        signal = self._resample(signal, sr)
        signal = self._mono(signal)
        signal = self._cut(signal)
        signal = self._right_pad(signal)
        if self.transformations is not None:
            signal = self.transformations(signal)
        return signal, label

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

            # Classifier head (works for any clip length, outputs raw logits)
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.NN(x)


mel_transform = nn.Sequential(
    torchaudio.transforms.MelSpectrogram(
        sample_rate=TARGET_SR,
        n_fft=2048,
        hop_length=512,
        n_mels=64,
    ),
    torchaudio.transforms.AmplitudeToDB(stype="power", top_db=80.0),
)

train_dataset = UrbanSound(ANNOTATIONS_FILE, AUDIO_DIR, [1, 2, 3, 4, 5, 6, 7, 8], TARGET_SR, NUM_SAMPLES, mel_transform)
val_dataset   = UrbanSound(ANNOTATIONS_FILE, AUDIO_DIR, [9], TARGET_SR, NUM_SAMPLES, mel_transform)
test_dataset  = UrbanSound(ANNOTATIONS_FILE, AUDIO_DIR, [10], TARGET_SR, NUM_SAMPLES, mel_transform)

train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2)
val_dataloader   = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)
test_dataloader  = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2)

# Verify model + one real batch end-to-end
# device = "cuda" if torch.cuda.is_available() else "cpu"
# cnn = CNN(num_classes=10).to(device)
# summary(cnn, (1, 64, 126), device=device)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = CNN().to(device)
optimizer = torch.optim.Adam(model.parameters(),lr=0.001)
loss_func = nn.CrossEntropyLoss()
epochs = 15
best_val_loss = float('inf')

for i in range(epochs):
    model.train()
    train_loss = 0.0
    train_bar = tqdm(train_dataloader,desc=f"Epoch {i+1}/{epochs}")
    for batch in train_bar:
        signals, labels = batch
        signals, labels = signals.to(device), labels.to(device)
        optimizer.zero_grad()
        predictions = model(signals)
        loss = loss_func(predictions,labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
        train_bar.set_postfix(loss=f"{loss.item()}")

    model.eval()
    val_loss = 0.0
    val_bar = tqdm(val_dataloader,desc=f"Epoch {i+1}/{epochs}")
    with torch.no_grad():
        for batch in val_bar:
            signals, labels = batch
            signals, labels = signals.to(device), labels.to(device)
            predictions = model(signals)
            loss = loss_func(predictions,labels)
            val_loss += loss.item()
            val_bar.set_postfix(loss=f"{loss.item()}")

    avg_val_loss = val_loss/len(val_dataloader)
    if avg_val_loss<best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(model.state_dict(),"model-1.pt")

meta_df = pd.read_csv(ANNOTATIONS_FILE)
id_to_class = meta_df[["classID", "class"]].drop_duplicates().set_index("classID")["class"].to_dict()
class_names = [id_to_class[i] for i in range(10)]
model.load_state_dict(torch.load(checkpoint_path,map_location=device,weights_only=True))
model.eval()

all_preds = []
all_labels = []

with torch.no_grad():
    for signals, labels in tqdm(test_dataloader,desc=f"Testing on Fold 10"):
        signals = signals.to(device)
        labels = labels.to(device)
        predictions = model(signals)
        preds = predictions.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

print(classification_report(all_labels,all_preds,target_names=class_names,digits=3))

cm = confusion_matrix(all_labels,all_preds)
fig, ax = plt.subplots(figsize=(10, 8))
disp = ConfusionMatrixDisplay(cm,display_labels=class_names)
disp.plot(ax=ax, cmap="Blues", xticks_rotation=45, values_format="d")
ax.set_title("Baseline 2D CNN — Confusion Matrix (UrbanSound8K Fold 10)")
plt.tight_layout()
plt.savefig("baseline_cnn_confusion_matrix.png", dpi=150)
plt.show()
