# sonic-audit

Polyphonic urban sound classification and acoustic site noise auditing system trained on UrbanSound8K. The system combines A-weighted digital signal processing (DSP) with a fine-tuned Audio Spectrogram Transformer (AST) to detect overlapping sound events over continuous recordings, export timestamped JSON logs, and render a visual audit dashboard with an annoyance score.

## Sound Classes

All models classify 10 UrbanSound8K sound categories:

| `classID` | Class Label |
| :--- | :--- |
| `0` | `air_conditioner` |
| `1` | `car_horn` |
| `2` | `children_playing` |
| `3` | `dog_bark` |
| `4` | `drilling` |
| `5` | `engine_idling` |
| `6` | `gun_shot` |
| `7` | `jackhammer` |
| `8` | `siren` |
| `9` | `street_music` |

## Experimental Workflow and Architecture Overview

Model development followed a three-stage progression on a strict fold-isolated UrbanSound8K split (**Train**: Folds 1-8, **Validation**: Fold 9, **Test**: Fold 10 / 837 clips) to prevent clip-level leakage across splits.

| Stage | Architecture | Objective | Augmentation | Fold 10 Macro F1 | Fold 10 mAP | Documentation |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **Trial 1** | 4-Block 2D CNN (~98.7K params) | Single-label (`CrossEntropyLoss`) | None | `0.728` (Acc `0.707`) | N/A | [Trail-1/README.md](Trail-1/README.md) |
| **Trial 2 (i)** | 4-Block 2D CNN (~98.7K params) | Multi-label (`BCEWithLogitsLoss`) | Waveform Mixup + SpecAugment + Per-clip Norm | `0.756` (@0.5) | `0.856` | [Trial-2/(i)/README.md](Trial-2/(i)/README.md) |
| **Trial 2 (ii)** | Pretrained AST (`MIT/ast-finetuned-audioset-10-10-0.4593`) | Multi-label (`BCEWithLogitsLoss`) | Waveform Mixup + SpecAugment | `0.907` (@0.5) | `0.968` | [Trial-2/(ii)/README.md](Trial-2/(ii)/README.md) |

- **Trial 1** establishes a from-scratch 2D CNN baseline on log-Mel spectrograms (`64` Mel bands, `16 kHz`, 4 s clips). Softmax enforces single-class mutual exclusivity and the small CNN heavily confuses stationary broadband noise (`engine_idling` vs `air_conditioner`).
- **Trial 2 (i)** keeps the exact same CNN backbone but reformulates the task as multi-label Sound Event Detection (SED) with `BCEWithLogitsLoss`, time-domain waveform mixup (simulating overlapping urban sources), per-sample spectrogram standardization, and SpecAugment.
- **Trial 2 (ii)** replaces the scratch CNN with a pretrained Audio Spectrogram Transformer fine-tuned with `AdamW` and mixed precision (`AMP`), lifting Fold 10 Macro F1 to `0.907` and Macro mAP to `0.968`. This model powers the production inference pipeline.

## End-to-End Audit Pipeline

The inference pipeline in `pipeline/` processes arbitrary-length recordings through four stages:

```text
Audio File (.wav / .mp3)
  |
  +--> [1] Ingestion (pipeline/main.py)
  |        Resample to 16 kHz mono via librosa
  |
  +--> [2] DSP Loudness Profiling (pipeline/dsp.py)
  |        STFT (n_fft=2048, hop=512) -> A-weighting curve -> frame RMS
  |        -> exact 1-second RMS pooling -> A-weighted loudness (dBFS)
  |
  +--> [3] Sliding-Window SED (pipeline/sed_inference.py)
  |        4 s window, 1 s hop (right-padded tail)
  |        -> ASTFeatureExtractor (1024 x 128 filterbank) -> AST + sigmoid
  |        -> overlap-averaged per-second probability timeline
  |        -> 3 s median filter -> hysteresis thresholding (on >= 0.55, off < 0.35)
  |        -> contiguous event extraction -> <stem>_events.json
  |
  +--> [4] Visual Report & Scoring (pipeline/visual_report.py)
           3-panel PNG dashboard -> <stem>_report.png
           - Panel 1: A-weighted relative loudness timeline (dBFS, mean & peak)
           - Panel 2: Color-coded Gantt timeline of detected events + peak confidence
           - Panel 3: Noise fingerprint (% recording active) + 0-100 annoyance score
```

### Annoyance Score Rubric

`compute_fingerprint_and_score` computes a bounded `0-100` composite index from two components:

- **Weighted Event Exposure (`0-70` pts)**: Sums each detected class's active recording share multiplied by an intrusiveness weight (`jackhammer`/`gun_shot`: `1.00`, `drilling`: `0.95`, `siren`: `0.90`, `car_horn`: `0.85`, `dog_bark`: `0.65`, `engine_idling`: `0.55`, `street_music`: `0.45`, `air_conditioner`: `0.40`, `children_playing`: `0.30`), capped at `1.0 * 70`.
- **Loudness Level (`0-30` pts)**: Linearly maps the 90th-percentile 1-second A-weighted loudness from `[-60, -10]` dBFS into `[0, 30]`.
- **Severity Tiers**: `< 25` (`LOW / QUIET`), `25-49.9` (`MODERATE`), `50-74.9` (`HIGH`), `>= 75` (`SEVERE`).

## Repository Structure

```text
.
├── README.md
├── generate_test_audio_files.py        # Builds stitched Fold 10 evaluation audio + ground truth JSONs
├── pipeline/
│   ├── main.py                         # CLI orchestration entry point
│   ├── dsp.py                          # STFT A-weighted 1-second RMS loudness profiling
│   ├── sed_inference.py                # Sliding-window AST inference, smoothing, hysteresis, JSON export
│   └── visual_report.py                # 3-panel matplotlib audit dashboard & annoyance scoring
├── Trail-1/
│   ├── README.md                       # Trial 1 architecture, intuition, and error analysis
│   ├── Trail-1.py                      # Baseline single-label 2D CNN training & evaluation
│   ├── model-1.pt                      # Trained Trial 1 weights
│   ├── results.txt                     # Fold 10 classification report
│   └── download.png                    # Fold 10 confusion matrix
├── Trial-2/
│   ├── (i)/
│   │   ├── README.md                   # Trial 2(i) multi-label CNN documentation & results
│   │   ├── Trail-2(i).py               # Multi-label 2D CNN with mixup & SpecAugment
│   │   ├── model-2(i).pt               # Trained Trial 2(i) weights
│   │   └── results.txt                 # Fold 10 multi-label report
│   └── (ii)/
│       ├── README.md                   # Trial 2(ii) fine-tuned AST documentation & results
│       ├── Trail-2(ii).py              # Fine-tuned AST training & evaluation
│       └── results.txt                 # Fold 10 multi-label AST report
└── test_audio_files/
    ├── fold10_combined_{1..4}.wav      # 4 disjoint 60-clip stitched Fold 10 test recordings
    └── fold10_ground_truth_{1..4}.json # Exact per-clip timestamps and class labels
```

## Usage

### 1. Install Dependencies

Requires Python 3.10+ (CUDA GPU recommended for training and AST inference):

```bash
pip install torch torchaudio transformers librosa soundfile scipy numpy pandas scikit-learn matplotlib tqdm
```

### 2. Train Models (Optional)

Download the UrbanSound8K dataset and update `ANNOTATIONS_FILE` and `AUDIO_DIR` in the respective script:

```bash
# Trial 1: Baseline single-label 2D CNN
python Trail-1/Trail-1.py

# Trial 2 (i): Multi-label 2D CNN + Mixup + SpecAugment
python "Trial-2/(i)/Trail-2(i).py"

# Trial 2 (ii): Fine-tuned AST (produces the checkpoint used by the pipeline)
python "Trial-2/(ii)/Trail-2(ii).py"
```

### 3. Run the Acoustic Audit Pipeline

Provide an input audio file and the fine-tuned AST checkpoint from Trial 2 (ii):

```bash
python pipeline/main.py \
  --audio test_audio_files/fold10_combined_1.wav \
  --model Trial-2/ast_multilabel.pt \
  --out outputs
```

**Arguments**:
- `--audio` (required): Path to input audio file (`.wav`, `.mp3`, etc.).
- `--model` (default: `Trial-2\ast_multilabel.pt`): Path to fine-tuned AST `state_dict` checkpoint.
- `--out` (default: `outputs`): Output directory for artifacts.

**Generated Outputs**:
- `outputs/<audio_stem>_events.json`: List of detected events (`sound`, `start_sec`, `end_sec`, `peak_confidence`).
- `outputs/<audio_stem>_report.png`: 3-panel visual audit dashboard with loudness timeline, event Gantt chart, noise fingerprint, and annoyance score badge.

### 4. Regenerate Synthetic Long-Form Test Audio (Optional)

`generate_test_audio_files.py` partitions held-out Fold 10 clips into 4 disjoint, class-balanced recordings (60 unique clips per file, 20 ms splice fades, peak-normalized) with exact ground-truth timestamp JSONs in `test_audio_files/`:

```bash
python generate_test_audio_files.py
```
