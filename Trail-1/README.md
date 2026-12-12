# Trial 1: Baseline Single-Label 2D CNN

**Script**: [`Trail-1.py`](Trail-1.py) | **Checkpoint**: [`model-1.pt`](model-1.pt) | **Raw Log**: [`results.txt`](results.txt)

## 1. Objective and Intuition

Trial 1 establishes a minimal, end-to-end supervised baseline for 10-class urban sound classification on UrbanSound8K.

The core intuition is to convert 1D audio waveforms into 2D time-frequency representations (log-Mel spectrograms) and treat sound recognition as a standard 2D image classification problem:

- **Mel frequency scaling** compresses the linear STFT frequency axis into 64 perceptually spaced bands, allocating higher resolution to lower frequencies where human hearing and most urban mechanical/vocal fundamentals live.
- **Logarithmic power scaling (`AmplitudeToDB`)** compresses wide acoustic dynamic ranges into decibels (`top_db=80.0`), making low-energy harmonic structure visible alongside high-energy transients.
- **2D Convolutional layers** learn local time-frequency motifs (vertical broadband impulses for `gun_shot` or `jackhammer`, horizontal harmonic stacks for `car_horn` or `siren`, textured mid-band patterns for `street_music` or `dog_bark`).
- **Global Average Pooling (`AdaptiveAvgPool2d((1, 1))`)** collapses spatial dimensions to a single 128-D feature vector before linear classification, keeping parameter count low (~98.7K) and decoupling classifier head size from spectrogram duration.

This trial intentionally omits data augmentation, spectrogram normalization, transfer learning, and multi-label loss so it serves as an unconfounded control benchmark to diagnose specific acoustic and architectural failure modes.

## 2. Dataset Split and Preprocessing

UrbanSound8K slices originate from longer Freesound recordings; randomly splitting clips causes severe data leakage because adjacent slices from the same recording would appear in both train and test sets. Trial 1 enforces a strict fold-level partition:

| Split | Folds | Role |
| :--- | :--- | :--- |
| Train | Folds `1-8` | Model optimization |
| Validation | Fold `9` | Best checkpoint selection |
| Test | Fold `10` | Held-out evaluation (`837` clips) |

Every clip loaded by `UrbanSound` goes through deterministic preprocessing:

1. **Resampling**: Converted to `TARGET_SR = 16000` Hz using cached `torchaudio.transforms.Resample` instances.
2. **Mono Downmix**: Multi-channel audio averaged across channels (`dim=0`) to shape `(1, T)`.
3. **Fixed Duration Framing (`4.0 s` / `64,000` samples)**: Clips longer than 4 s are truncated (`signal[:, :64000]`); shorter clips are zero right-padded (`F.pad(signal, (0, missing))`).
4. **Log-Mel Spectrogram**:
   - `MelSpectrogram(sample_rate=16000, n_fft=2048, hop_length=512, n_mels=64)` (128 ms analysis window, 32 ms hop).
   - `AmplitudeToDB(stype="power", top_db=80.0)`.
   - Output tensor per clip: `(1, 64, 126)`.

## 3. Model Architecture

`CNN` is a 4-stage sequential 2D convolutional network (`98,682` trainable parameters):

| Stage | Layers | Output Shape `(C, F, T)` | Parameters |
| :--- | :--- | :--- | ---: |
| Input | Log-Mel Spectrogram | `(1, 64, 126)` | 0 |
| Block 1 | `Conv2d(1->16, k=3, s=1, p=1, bias=False)` -> `BatchNorm2d(16)` -> `ReLU` -> `MaxPool2d(2)` | `(16, 32, 63)` | 176 |
| Block 2 | `Conv2d(16->32, k=3, s=1, p=1, bias=False)` -> `BatchNorm2d(32)` -> `ReLU` -> `MaxPool2d(2)` | `(32, 16, 31)` | 4,672 |
| Block 3 | `Conv2d(32->64, k=3, s=1, p=1, bias=False)` -> `BatchNorm2d(64)` -> `ReLU` -> `MaxPool2d(2)` | `(64, 8, 15)` | 18,560 |
| Block 4 | `Conv2d(64->128, k=3, s=1, p=1, bias=False)` -> `BatchNorm2d(128)` -> `ReLU` -> `MaxPool2d(2)` | `(128, 4, 7)` | 73,984 |
| Head | `AdaptiveAvgPool2d((1, 1))` -> `Flatten` -> `Linear(128, 10)` | `(10,)` | 1,290 |
| **Total** | | | **98,682** |

`bias=False` is used on every convolution because the immediately following `BatchNorm2d` layer cancels additive convolution bias via mean subtraction and supplies its own learnable shift parameter.

## 4. Training Configuration

- **Loss Function**: `nn.CrossEntropyLoss()` (mutually exclusive single-label classification over 10 logits).
- **Optimizer**: `torch.optim.Adam(lr=0.001)`.
- **Batch Size**: `32` (`num_workers=2`, shuffled on train).
- **Epochs**: `15`.
- **Augmentation**: None.
- **Checkpointing**: Saves `model-1.pt` whenever average Fold 9 validation loss reaches a new minimum.

## 5. Results (Held-Out Fold 10)

Evaluated on all `837` unseen clips in Fold 10 via `argmax` prediction:

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `air_conditioner` | 0.458 | 0.710 | 0.557 | 100 |
| `car_horn` | 0.882 | 0.909 | 0.896 | 33 |
| `children_playing` | 0.704 | 0.810 | 0.753 | 100 |
| `dog_bark` | 0.904 | 0.660 | 0.763 | 100 |
| `drilling` | 0.775 | 0.620 | 0.689 | 100 |
| `engine_idling` | 0.639 | 0.247 | 0.357 | 93 |
| `gun_shot` | 0.938 | 0.938 | 0.938 | 32 |
| `jackhammer` | 0.717 | 0.844 | 0.775 | 96 |
| `siren` | 0.643 | 0.892 | 0.747 | 83 |
| `street_music` | 0.881 | 0.740 | 0.804 | 100 |
| **Accuracy** | | | **0.707** | **837** |
| **Macro Avg** | **0.754** | **0.737** | **0.728** | **837** |
| **Weighted Avg** | **0.732** | **0.707** | **0.700** | **837** |

### Confusion Matrix

![Baseline 2D CNN Confusion Matrix on UrbanSound8K Fold 10](download.png)

## 6. Error Analysis and Limitations

The confusion matrix exposes four concrete failure modes of the Trial 1 baseline:

1. **Severe Stationary Broadband Collapse (`engine_idling` -> `air_conditioner`)**:
   - `60` out of `93` `engine_idling` clips (`64.5%`) were misclassified as `air_conditioner`, collapsing `engine_idling` recall to `0.247` (`0.357` F1) and dragging `air_conditioner` precision down to `0.458`.
   - Both classes consist of continuous, low-frequency hum and broadband noise with little temporal envelope variation. Without per-clip normalization, augmentation, or fine-grained low-frequency spectral modeling, the 4-block CNN overfits to recording-specific background spectra in Folds 1-8 and fails to generalize to Fold 10's recording environments.
2. **Construction Tool Ambiguity (`drilling` <-> `jackhammer`)**:
   - `17` `drilling` clips were predicted as `jackhammer` and `14` as `air_conditioner`, while `12` `jackhammer` clips were predicted as `drilling`. Both share repetitive mechanical broadband energy, differing mainly in impulse periodicity and higher-frequency whine.
3. **Foreground/Background Vocal Confusion (`dog_bark` -> `children_playing`)**:
   - `18` of `100` `dog_bark` clips were misclassified as `children_playing` (`0.660` recall). Many outdoor dog bark clips contain ambient street/park voices; single-label cross-entropy forces the model to choose only one class even when background speech is audible.
4. **Structural Mismatch for Continuous Site Auditing**:
   - Softmax probabilities sum to `1.0`, making the model mathematically incapable of reporting simultaneous overlapping sounds (e.g., `engine_idling` + `car_horn` + `siren`) during long-form sliding-window Sound Event Detection.
   - Impulsive, spectrally distinct classes (`gun_shot`: `0.938` F1, `car_horn`: `0.896` F1, `street_music`: `0.804` F1) already perform strongly, proving the spectrogram representation carries signal, but the objective, regularization, and model capacity are bottlenecks.

These exact limitations directly motivate **Trial 2 (i)** (multi-label BCE reformulation, waveform mixup, per-clip standardization, and SpecAugment) and **Trial 2 (ii)** (pretrained Audio Spectrogram Transformer).
