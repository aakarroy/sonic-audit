import json
import os
import librosa
import numpy as np
import pandas as pd
import soundfile as sf

ANNOTATIONS_FILE = r"archive\UrbanSound8K.csv"
AUDIO_DIR = r"archive"
OUTPUT_DIR = "test_audio_files"

TARGET_SR = 16000
NUM_FILES = 4
CLIPS_PER_FILE = 60
GAP_SEC = 0.0       # Set to e.g. 1.0 to add silence between clips
SEED = 42


def split_fold10_balanced_unique(df, num_files, clips_per_file, seed=42):
    """Split Fold 10 into `num_files` disjoint DataFrames of `clips_per_file` unique clips."""
    fold10_df = df[df["fold"] == 10].reset_index(drop=True)
    total_needed = num_files * clips_per_file

    if len(fold10_df) < total_needed:
        raise ValueError(
            f"Requested {total_needed} clips, but Fold 10 only has {len(fold10_df)}."
        )

    rng = np.random.default_rng(seed)
    num_classes = fold10_df["class"].nunique()
    per_class_total = (clips_per_file // num_classes) * num_files  # e.g. 6 * 4 = 24

    buckets = [[] for _ in range(num_files)]
    leftovers = []

    # Deal clips round-robin per class without replacement
    for _, group in fold10_df.groupby("class", sort=True):
        shuffled = group.sample(
            frac=1, random_state=int(rng.integers(0, 1_000_000))
        )
        take = shuffled.iloc[:per_class_total]
        rest = shuffled.iloc[per_class_total:]

        for idx, (_, row) in enumerate(take.iterrows()):
            buckets[idx % num_files].append(row)

        if len(rest) > 0:
            leftovers.append(rest)

    # Top up any short buckets from unused Fold 10 clips (if a class had < per_class_total)
    leftover_df = (
        pd.concat(leftovers, ignore_index=True).sample(frac=1, random_state=seed)
        if leftovers
        else pd.DataFrame(columns=fold10_df.columns)
    )
    ptr = 0

    file_dfs = []
    for bucket in buckets:
        needed = clips_per_file - len(bucket)
        if needed > 0:
            bucket.extend(
                row for _, row in leftover_df.iloc[ptr : ptr + needed].iterrows()
            )
            ptr += needed

        # Shuffle clip playback order inside each file
        bucket_df = (
            pd.DataFrame(bucket)
            .sample(frac=1, random_state=int(rng.integers(0, 1_000_000)))
            .reset_index(drop=True)
        )
        file_dfs.append(bucket_df)

    # Sanity check: zero duplicate clips across all 4 files
    used_files = [name for b_df in file_dfs for name in b_df["slice_file_name"]]
    assert len(used_files) == len(set(used_files)) == total_needed, "Duplicate clips found!"

    return file_dfs


def stitch_and_save(clips_df, audio_dir, out_wav, out_json, target_sr, gap_sec):
    chunks = []
    ground_truth = []
    current_sample = 0
    gap = np.zeros(int(gap_sec * target_sr), dtype=np.float32)

    for i, row in clips_df.iterrows():
        clip_path = os.path.join(audio_dir, "fold10", str(row["slice_file_name"]))
        y, _ = librosa.load(clip_path, sr=target_sr, mono=True)

        # Short 20 ms fade-in/out removes click artifacts at splice points
        fade_len = min(int(0.02 * target_sr), len(y) // 2)
        if fade_len > 0:
            fade = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
            y[:fade_len] *= fade
            y[-fade_len:] *= fade[::-1]

        start_sec = current_sample / target_sr
        end_sec = (current_sample + len(y)) / target_sr

        chunks.append(y)
        ground_truth.append({
            "sound": row["class"],
            "class_id": int(row["classID"]),
            "start_sec": round(start_sec, 3),
            "end_sec": round(end_sec, 3),
            "source_file": str(row["slice_file_name"]),
        })
        current_sample += len(y)

        if len(gap) > 0 and i < len(clips_df) - 1:
            chunks.append(gap)
            current_sample += len(gap)

    combined_audio = np.concatenate(chunks)

    # Prevent hard clipping on 16-bit PCM WAV export
    peak = np.max(np.abs(combined_audio))
    if peak > 0.99:
        combined_audio = combined_audio / peak * 0.95

    sf.write(out_wav, combined_audio, target_sr)
    with open(out_json, "w") as f:
        json.dump(ground_truth, f, indent=2)

    print(
        f"Saved {os.path.basename(out_wav)} "
        f"({len(combined_audio) / target_sr:.1f} sec, {len(ground_truth)} clips) -> "
        f"{os.path.basename(out_json)}"
    )


# Run generation
os.makedirs(OUTPUT_DIR, exist_ok=True)
df = pd.read_csv(ANNOTATIONS_FILE)
file_dfs = split_fold10_balanced_unique(df, NUM_FILES, CLIPS_PER_FILE, seed=SEED)

for part_idx, part_df in enumerate(file_dfs, start=1):
    wav_path = os.path.join(OUTPUT_DIR, f"fold10_combined_{part_idx}.wav")
    gt_path = os.path.join(OUTPUT_DIR, f"fold10_ground_truth_{part_idx}.json")
    stitch_and_save(part_df, AUDIO_DIR, wav_path, gt_path, TARGET_SR, GAP_SEC)