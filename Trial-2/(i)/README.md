# Trial 2 (i): Multi-Label 2D CNN with Waveform Mixup and SpecAugment

**Script**: [`Trail-2(i).py`](Trail-2(i).py) | **Checkpoint**: [`model-2(i).pt`](model-2(i).pt) | **Raw Log**: [`results.txt`](results.txt)

## 1. Objective and Intuition

Trial 2 (i) is a **controlled architectural ablation** designed to solve Trial 1's structural and generalization failures without yet changing the model backbone. By keeping the exact same 4-block 2D CNN (`98,682` parameters) from Trial 1, every performance change on Fold 10 is isolated to four targeted changes in problem formulation, normalization, and augmentation:

1. **Multi-Label Sound Event Detection (SED) Formulation (`BCEWithLogitsLoss`)**:
   - Real urban acoustic environments are polyphonic: a `siren` can wail while an `engine_idling` hums and a `dog_bark` occurs simultaneously.
   - Replacing `CrossEntropyLoss` (softmax) with `BCEWithLogitsLoss` (10 independent binary logistic classifiers evaluated via `sigmoid`) removes the mutual-exclusivity constraint. Each class outputs an independent presence probability `p_c in [0, 1]`, directly enabling multi-event timelines during sliding-window inference.
2. **Time-Domain Waveform Mixup with Union Labels**:
   - UrbanSound8K provides only single-label clips. Training a multi-label classifier solely on single-label examples never exposes it to overlapping acoustic sources.
   - With probability `0.5` per training batch, each waveform `x_i` is linearly superposed with a randomly permuted batch waveform `x_j` using `lam ~ Uniform(0.3, 0.7)`:
     `x_mix = lam * x_i + (1 - lam) * x_j`
   - Crucially, mixing occurs in the **raw waveform domain before STFT/Mel conversion** rather than on dB spectrograms. Acoustic pressure waves add linearly in air, so waveform superposition faithfully preserves constructive/destructive interference and realistic energy masking in the resulting Mel spectrogram.
   - Unlike standard image mixup (which interpolates soft labels `lam * y_i + (1 - lam) * y_j`), targets are combined via **element-wise maximum (logical OR)**:
     `y_mix = max(y_i, y_j)`
     Because both sound sources are physically present in the mixture (at 30%-70% amplitude each), both classes should remain `1.0` rather than being down-weighted to fractional targets.
3. **Per-Sample Spectrogram Standardization**:
   - In Trial 1, raw dB Mel spectrograms varied widely in offset depending on microphone gain and recording distance.
   - Normalizing each spectrogram independently over its frequency and time axes (`(S - mean(S)) / (std(S) + 1e-6)`) forces the CNN to rely on relative spectral-temporal shape rather than absolute loudness, improving cross-recording generalization across folds.
4. **SpecAugment (`FrequencyMasking` + `TimeMasking`)**:
   - Applying independent per-sample (`iid_masks=True`) frequency masks (up to `20` of `64` Mel bins) and time masks (up to `20` of `126` frames) during training prevents the CNN from memorizing narrow spurious spectral lines (e.g., recording-specific hum) and forces redundancy across bands and time segments.

## 2. Data Pipeline and Transformations

The fold split remains identical to Trial 1 to ensure a strict apples-to-apples benchmark:

- **Train**: Folds `1-8` | **Validation**: Fold `9` | **Test**: Fold `10` (`837` clips).
- **Audio Framing**: Resampled to `16 kHz`, downmixed to mono, truncated or right-padded to `4.0 s` (`64,000` samples).
- **Targets**: Converted from scalar `classID` to 10-dimensional `float32` multi-hot vectors (`target[label] = 1.0`).

Unlike Trial 1 (which computed Mel spectrograms inside `Dataset.__getitem__`), `UrbanSound` here returns **raw waveforms `(1, 64000)`** so `apply_waveform_mixup` can blend waveforms at batch level before spectrogram extraction:

```text
Raw Waveforms (B, 1, 64000)
  -> [Train only, p=0.5] apply_waveform_mixup(lam ~ U[0.3, 0.7], targets = max(y, y_perm))
  -> base_mel: MelSpectrogram(sr=16000, n_fft=2048, hop_length=512, n_mels=64)
               + AmplitudeToDB(stype="power", top_db=80.0)   -> (B, 1, 64, 126)
  -> Per-sample standardization across (F, T): (x - mean) / (std + 1e-6)
  -> [Train only] SpecAugment: FrequencyMasking(20, iid=True) + TimeMasking(20, iid=True)
  -> 4-Block 2D CNN -> (B, 10) logits -> sigmoid -> probabilities
```

## 3. Model Architecture and Training Setup

- **Backbone**: Identical 4-block `CNN` (`1 -> 16 -> 32 -> 64 -> 128`, `3x3` conv + `BatchNorm2d` + `ReLU` + `MaxPool2d(2)`, `AdaptiveAvgPool2d((1, 1))`, `Linear(128, 10)`, `98,682` trainable parameters).
- **Loss Function**: `nn.BCEWithLogitsLoss()`.
- **Optimizer**: `torch.optim.Adam(lr=0.001)`.
- **Batch Size**: `32` (`num_workers=2`).
- **Epochs**: `20` (extended from 15 because waveform mixup and SpecAugment make the training task harder and delay convergence).
- **Checkpointing**: Saves `model-2(i).pt` on lowest validation loss across Fold 9.
- **Evaluation Metrics**:
  - **Macro F1 (@0.5)**: Class-averaged F1 after thresholding `sigmoid(logits) >= 0.5`.
  - **Macro mAP (Mean Average Precision)**: Threshold-independent ranking metric (`average_precision_score(..., average="macro")`) measuring class separability across all confidence thresholds.

## 4. Results (Held-Out Fold 10)

Evaluated on Fold 10 (`837` clips) with threshold `0.5` for binary decisions and raw `sigmoid` probabilities for mAP:

- **Fold 10 Macro F1 (@0.5)**: `0.756` (up `+0.028` from Trial 1's `0.728`)
- **Fold 10 Macro mAP**: `0.856`

| Class | Precision | Recall | F1-Score | Trial 1 F1 | Delta F1 | Support |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `air_conditioner` | 0.508 | 0.990 | 0.671 | 0.557 | `+0.114` | 100 |
| `car_horn` | 0.875 | 0.848 | 0.862 | 0.896 | `-0.034` | 33 |
| `children_playing` | 0.672 | 0.800 | 0.731 | 0.753 | `-0.022` | 100 |
| `dog_bark` | 0.931 | 0.670 | 0.779 | 0.763 | `+0.016` | 100 |
| `drilling` | 0.593 | 0.830 | 0.692 | 0.689 | `+0.003` | 100 |
| `engine_idling` | 0.950 | 0.409 | 0.571 | 0.357 | `+0.214` | 93 |
| `gun_shot` | 0.842 | 1.000 | 0.914 | 0.938 | `-0.024` | 32 |
| `jackhammer` | 0.787 | 0.771 | 0.779 | 0.775 | `+0.004` | 96 |
| `siren` | 0.772 | 0.735 | 0.753 | 0.747 | `+0.006` | 83 |
| `street_music` | 0.790 | 0.830 | 0.810 | 0.804 | `+0.006` | 100 |
| **Micro Avg** | **0.706** | **0.771** | **0.737** | — | — | **837** |
| **Macro Avg** | **0.772** | **0.788** | **0.756** | **0.728** | **`+0.028`** | **837** |
| **Weighted Avg** | **0.757** | **0.771** | **0.736** | **0.700** | **`+0.036`** | **837** |
| **Samples Avg** | **0.689** | **0.771** | **0.716** | — | — | **837** |

## 5. Analysis and Remaining Bottlenecks

### What Improved
- **Major Gains on Stationary Noise Classes**: The two weakest classes in Trial 1 saw the largest jumps: `engine_idling` improved by `+0.214` F1 (`0.357 -> 0.571`, precision `0.950`) and `air_conditioner` improved by `+0.114` F1 (`0.557 -> 0.671`, recall `0.990`). Per-sample normalization and SpecAugment reduced overfitting to recording-specific background noise, and BCE removed the zero-sum softmax competition between them.
- **High Ranking Quality (`mAP = 0.856`)**: Macro mAP exceeds Macro F1 (`0.756`) by `0.100`, showing the model ranks true positives well above negatives, but fixed thresholding at `0.5` leaves calibration gaps across classes (e.g., `air_conditioner` over-fires with `0.508` precision / `0.990` recall, while `engine_idling` under-fires with `0.950` precision / `0.409` recall).
- **Polyphonic Capability Unlocked**: The model can now emit independent probabilities for concurrent sounds without needing single-class softmax argmax.

### Why a Backbone Upgrade Is Needed
- **Capacity and Receptive Field Ceiling**: Even with mixup, normalization, and SpecAugment, a `98.7K`-parameter CNN trained from scratch on ~7,000 clips lacks the capacity and global context to separate subtle spectral envelopes:
  - `air_conditioner` still triggers excessive false positives (`precision = 0.508`).
  - `engine_idling` misses more than half of Fold 10 samples at threshold `0.5` (`recall = 0.409`).
  - `drilling` precision drops to `0.593` under multi-label scoring.
- **Local Convolutions + Global Average Pooling**: `3x3` kernels operate locally and `AdaptiveAvgPool2d((1, 1))` discards positional frequency information (critical in audio, where a pattern at `150 Hz` means an engine/AC while the same texture at `3 kHz` means drilling/sirens).

**Trial 2 (ii)** keeps this validated multi-label training recipe (BCE + waveform mixup + SpecAugment) and replaces the scratch CNN with a pretrained **Audio Spectrogram Transformer (AST)** that preserves positional time-frequency structure via self-attention and brings AudioSet pretraining.
