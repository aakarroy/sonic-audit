# Trial 2 (ii): Fine-Tuned Audio Spectrogram Transformer (AST)

**Script**: [`Trail-2(ii).py`](Trail-2(ii).py) | **Raw Log**: [`results.txt`](results.txt)

## 1. Objective and Intuition

Trial 2 (i) validated the multi-label Sound Event Detection (SED) recipe (`BCEWithLogitsLoss` + time-domain waveform mixup + SpecAugment), but revealed the representational ceiling of a `98.7K`-parameter 2D CNN trained from scratch on ~7,000 clips.

Trial 2 (ii) preserves the exact same multi-label formulation and waveform mixup strategy while replacing the scratch CNN with a pretrained **Audio Spectrogram Transformer (`MIT/ast-finetuned-audioset-10-10-0.4593`)**. Three architectural and transfer-learning properties explain why AST resolves Trial 1 and Trial 2 (i)'s bottlenecks:

1. **Large-Scale Acoustic Transfer Learning (AudioSet Pretraining)**:
   - `MIT/ast-finetuned-audioset-10-10-0.4593` is pretrained on **AudioSet** (~2 million 10-second clips spanning 527 environmental, mechanical, musical, and vocal sound classes, achieving `0.4593` mAP on AudioSet).
   - Almost all UrbanSound8K concepts (engines, HVAC/air conditioners, sirens, horns, power tools, barking, gunshots, speech, music) have strong semantic overlap with AudioSet. Fine-tuning adapts rich pre-existing acoustic filters to UrbanSound8K's 10 classes in just `4` epochs without overfitting to Fold 1-8 recording quirks.
2. **Global Time-Frequency Self-Attention**:
   - Unlike 2D CNNs (which build local `3x3` receptive fields incrementally and pool globally at the end), AST splits the spectrogram into overlapping `16x16` patches (`stride=10` in both time and frequency) and applies full multi-head self-attention from Layer 1.
   - This captures long-range harmonic relationships across distant frequency bins (distinguishing `engine_idling` fundamental/overtone comb structure from broadband `air_conditioner` noise) as well as periodic temporal envelopes across the full 4-second clip (`jackhammer` vs `drilling`).
3. **Explicit 2D Positional Embeddings**:
   - Standard 2D CNNs with global average pooling are shift-invariant along the frequency axis, discarding *where* in the spectrum a feature occurred. AST injects learned positional embeddings per spectrogram patch, preserving exact frequency-band identity alongside temporal position.

## 2. Data Pipeline and Feature Extraction

The UrbanSound8K fold split is kept identical across all trials:

- **Train**: Folds `1-8` | **Validation**: Fold `9` | **Test**: Fold `10` (`837` clips).
- **Audio Framing**: Resampled to `16 kHz`, mono downmixed, truncated or zero right-padded to `4.0 s` (`64,000` samples), paired with 10-D `float32` multi-hot targets.

Input processing uses Hugging Face's `ASTFeatureExtractor` matching AudioSet pretraining statistics:

```text
Raw Waveforms (B, 1, 64000) [CPU]
  -> [Train only, p=0.5] apply_waveform_mixup(lam ~ U[0.3, 0.7], targets = max(y, y_perm))
  -> ASTFeatureExtractor (sampling_rate=16000)
     Computes 128-bin Kaldi-style log Mel filterbank, pads/normalizes to (B, 1024, 128) [GPU]
  -> [Train only] GPU SpecAugment:
     transpose(1, 2).unsqueeze(1) -> (B, 1, 128, 1024)
     -> FrequencyMasking(freq_mask_param=24, iid_masks=True)
     -> TimeMasking(time_mask_param=48, iid_masks=True)
     -> squeeze(1).transpose(1, 2) -> (B, 1024, 128)
  -> ASTForAudioClassification (10-class linear head) -> (B, 10) logits -> sigmoid
```

### Augmentation Scaling for AST
- **Waveform Mixup (`prob=0.5`, `lam ~ U[0.3, 0.7]`)**: Identical to Trial 2 (i), executed on CPU prior to `ASTFeatureExtractor` so acoustic mixing occurs linearly in the waveform domain, with union targets `torch.maximum(targets, targets[perm])`.
- **Scaled SpecAugment**: Mask widths are increased from `(20, 20)` in Trial 2 (i) to `freq_mask_param=24` (out of `128` Mel bins) and `time_mask_param=48` (out of `1024` frames) to match AST's higher time-frequency resolution.

## 3. Model Architecture and Fine-Tuning Setup

- **Base Model**: `ASTForAudioClassification.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593", num_labels=10, ignore_mismatched_sizes=True)` (ViT-Base transformer encoder, 12 layers, hidden size 768, 12 attention heads, ~86M parameters; 527-class AudioSet head replaced with a randomly initialized 10-class linear head).
- **Loss Function**: `nn.BCEWithLogitsLoss()`.
- **Optimizer**: `torch.optim.AdamW(lr=3e-5, weight_decay=1e-2)` — low learning rate prevents catastrophic forgetting of AudioSet representations while decoupled weight decay regularizes the fine-tuned weights.
- **Mixed Precision (AMP)**: Forward pass and loss run under `torch.amp.autocast(device_type=device, enabled=use_amp)` with `torch.amp.GradScaler("cuda")` to cut VRAM usage and accelerate transformer fine-tuning.
- **Batch Size**: `16` (`pin_memory=True`, `num_workers=2`).
- **Epochs**: `4`.
- **Model Selection**: Checkpoints `state_dict` whenever Fold 9 **validation Macro mAP** improves (`val_map > best_val_map`), directly aligning model selection with threshold-free multi-label ranking quality rather than raw BCE loss.

## 4. Results (Held-Out Fold 10)

Evaluated on all `837` unseen Fold 10 clips (`sigmoid` threshold `0.5` for F1; continuous probabilities for mAP):

- **Fold 10 Macro F1 (@0.5)**: `0.907` (`+0.151` over Trial 2 (i), `+0.179` over Trial 1)
- **Fold 10 Macro mAP**: `0.968` (`+0.112` over Trial 2 (i))

| Class | Precision | Recall | F1-Score | Trial 1 F1 | Trial 2 (i) F1 | Gain vs 2(i) | Support |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `air_conditioner` | 0.847 | 0.940 | 0.891 | 0.557 | 0.671 | `+0.220` | 100 |
| `car_horn` | 0.886 | 0.939 | 0.912 | 0.896 | 0.862 | `+0.050` | 33 |
| `children_playing` | 0.896 | 0.950 | 0.922 | 0.753 | 0.731 | `+0.191` | 100 |
| `dog_bark` | 0.826 | 0.950 | 0.884 | 0.763 | 0.779 | `+0.105` | 100 |
| `drilling` | 0.955 | 0.840 | 0.894 | 0.689 | 0.692 | `+0.202` | 100 |
| `engine_idling` | 0.951 | 0.839 | 0.891 | 0.357 | 0.571 | `+0.320` | 93 |
| `gun_shot` | 0.941 | 1.000 | 0.970 | 0.938 | 0.914 | `+0.056` | 32 |
| `jackhammer` | 1.000 | 1.000 | 1.000 | 0.775 | 0.779 | `+0.221` | 96 |
| `siren` | 0.863 | 0.759 | 0.808 | 0.747 | 0.753 | `+0.055` | 83 |
| `street_music` | 0.829 | 0.970 | 0.894 | 0.804 | 0.810 | `+0.084` | 100 |
| **Micro Avg** | **0.893** | **0.914** | **0.903** | — | **0.737** | **`+0.166`** | **837** |
| **Macro Avg** | **0.899** | **0.919** | **0.907** | **0.728** | **0.756** | **`+0.151`** | **837** |
| **Weighted Avg** | **0.897** | **0.914** | **0.903** | **0.700** | **0.736** | **`+0.167`** | **837** |
| **Samples Avg** | **0.894** | **0.914** | **0.901** | — | **0.716** | **`+0.185`** | **837** |

## 5. Analysis and Production Integration

### Resolution of Prior Failure Modes
- **Stationary Mechanical Separation**: `engine_idling` jumped `+0.320` F1 over Trial 2 (i) (`0.571 -> 0.891`, recall `0.409 -> 0.839`, precision `0.951`) and `air_conditioner` jumped `+0.220` F1 (`0.671 -> 0.891`, precision `0.508 -> 0.847`). Global attention and AudioSet pretraining cleanly separate low-frequency mechanical hums that collapsed in the CNN.
- **Construction Noise Discrimination**: `jackhammer` reached `1.000` precision and `1.000` recall (`1.000` F1 across all `96` clips), while `drilling` improved `+0.202` F1 to `0.894` (`0.955` precision).
- **Strong Calibration Across Classes**: Macro precision (`0.899`) and macro recall (`0.919`) are closely balanced even at the default `0.5` threshold, with Macro mAP reaching `0.968`.
- **Remaining Hard Class**: `siren` is the lowest-scoring class (`0.808` F1, `0.759` recall, `0.863` precision), largely due to distant or Doppler-shifted sirens in Fold 10 whose probabilities sit just below `0.5`—a behavior further mitigated in continuous audio by the hysteresis thresholding (`high=0.55`, `low=0.35`) in the inference pipeline.

### Role in `sonic-audit` Pipeline
The fine-tuned AST checkpoint produced by this trial is the production model loaded by [`pipeline/sed_inference.py`](../../pipeline/sed_inference.py). During continuous site auditing, long recordings are sliced into 4-second windows with a 1-second hop, scored in batches with mixed-precision AST inference, overlap-averaged into a 1 Hz probability timeline, smoothed with a 3-second median filter, and decoded into discrete sound events via hysteresis thresholding.
