"""Part 1: WEAR smartwatch accelerometer data download, honest downsampling, and windowing.

Uses ONLY the right-wrist 3-axis accelerometer (right_arm_acc_x/y/z at 50 Hz)
from the WEAR dataset (Uni Siegen Ubiquitous Computing) to match a single
realistic smartwatch platform.
"""
from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

# Official Uni Siegen server directory for 50 Hz inertial CSVs
BASE_URL = "https://ubi29.informatik.uni-siegen.de/wear_dataset/raw/inertial/50hz"
ALL_SUBJECTS = list(range(24))  # sbj_0.csv .. sbj_23.csv (24 recordings from 22 unique participants)

# Per Bock et al. (IMWUT 2024, Table 3): sbj_18 and sbj_19 are summer re-recordings
# of training participants sbj_0 and sbj_14 respectively. Excluding them from val/test
# enforces a strictly participant-disjoint split across all 22 unique participants.
REPEATED_SESSIONS: Dict[int, int] = {18: 0, 19: 14}

# Fixed participant-disjoint splits (zero person leakage across train / val / test)
TRAIN_SUBJECTS = list(range(0, 15))   # 15 unique participants (sbj_0 .. sbj_14)
VAL_SUBJECTS = [15, 16, 17]           # 3 unique participants (sbj_15 .. sbj_17)
TEST_SUBJECTS = [20, 21, 22, 23]      # 4 official unseen test participants (sbj_20 .. sbj_23)

# Exact 19 classes in WEAR (0 = null/idle, 1..18 = outdoor workout activities)
CLASS_NAMES: List[str] = [
    "null",
    "jogging",
    "jogging (rotating arms)",
    "jogging (skipping)",
    "jogging (sidesteps)",
    "jogging (butt-kicks)",
    "stretching (triceps)",
    "stretching (lunging)",
    "stretching (shoulders)",
    "stretching (hamstrings)",
    "stretching (lumbar rotation)",
    "push-ups",
    "push-ups (complex)",
    "sit-ups",
    "sit-ups (complex)",
    "burpees",
    "lunges",
    "lunges (complex)",
    "bench-dips",
]
LABEL_TO_ID: Dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}

ORIG_HZ = 50.0
RATES_HZ: Tuple[float, ...] = (50.0, 25.0, 12.5, 6.25)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"


def download_subject_csv(sbj_id: int, data_dir: Path = DATA_DIR) -> Path:
    """Download one subject's 50 Hz CSV if not already saved locally."""
    data_dir.mkdir(parents=True, exist_ok=True)
    dst = data_dir / f"sbj_{sbj_id}.csv"
    if dst.exists() and dst.stat().st_size > 100_000:
        return dst
    url = f"{BASE_URL}/sbj_{sbj_id}.csv"
    print(f"[download] Fetching {url} -> {dst.name} ...", flush=True)
    if shutil.which("curl"):
        subprocess.run(["curl", "-fSL", "--retry", "3", "-o", str(dst), url], check=True)
    else:
        urllib.request.urlretrieve(url, dst)
    return dst


def _fill_nans_1d(arr: np.ndarray) -> np.ndarray:
    """Linearly interpolate any rare sensor NaN gaps in a 1D channel."""
    nans = np.isnan(arr)
    if not np.any(nans):
        return arr
    if np.all(nans):
        return np.zeros_like(arr)
    idx = np.arange(len(arr))
    arr = arr.copy()
    arr[nans] = np.interp(idx[nans], idx[~nans], arr[~nans])
    return arr


def load_subject_right_wrist(sbj_id: int, data_dir: Path = DATA_DIR) -> Tuple[np.ndarray, np.ndarray]:
    """Load (N, 3) float32 right-wrist accelerometer and (N,) int64 labels.

    Caches a tiny .npz per subject (~1 MB vs ~32 MB CSV) for fast future runs.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"sbj_{sbj_id}_rw.npz"
    if cache_path.exists():
        d = np.load(cache_path)
        return d["xyz"].astype(np.float32), d["labels"].astype(np.int64)

    csv_path = download_subject_csv(sbj_id, data_dir)
    xyz_rows: List[Tuple[float, float, float]] = []
    label_rows: List[int] = []

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            def _to_float(val: str) -> float:
                if val is None or val == "" or val.lower() == "nan":
                    return float("nan")
                return float(val)

            xyz_rows.append((
                _to_float(row["right_arm_acc_x"]),
                _to_float(row["right_arm_acc_y"]),
                _to_float(row["right_arm_acc_z"]),
            ))
            lbl = (row["label"] or "null").strip()
            label_rows.append(LABEL_TO_ID.get(lbl, 0))

    xyz = np.asarray(xyz_rows, dtype=np.float32)
    labels = np.asarray(label_rows, dtype=np.int64)
    for ch in range(3):
        xyz[:, ch] = _fill_nans_1d(xyz[:, ch])

    np.savez_compressed(cache_path, xyz=xyz, labels=labels)
    return xyz, labels


def downsample_honest(xyz: np.ndarray, target_hz: float, orig_hz: float = ORIG_HZ) -> np.ndarray:
    """Simulate a lower smartwatch sampling rate using a strictly causal anti-aliasing filter.

    Steps when target_hz < orig_hz:
      1. Apply a strictly causal 4th-order Butterworth IIR low-pass filter (sosfilt with
         steady-state initial condition) at 0.45 * target_hz — uses only past samples,
         matching a real MEMS accelerometer's built-in ODR filter without future lookahead.
      2. Decimate by stride = round(orig_hz / target_hz) (keep every 2nd, 4th, or 8th sample).
      3. Linearly interpolate back onto the 50 Hz index grid so our fixed-length model
         accepts the exact same (3, 100) shape across all sampling rates.
    """
    if target_hz >= orig_hz:
        return xyz.astype(np.float32, copy=True)

    stride = int(round(orig_hz / target_hz))
    n = len(xyz)
    nyq = 0.5 * orig_hz
    cutoff = (0.45 * target_hz) / nyq
    sos = butter(N=4, Wn=cutoff, btype="low", output="sos")
    zi_unit = sosfilt_zi(sos)

    out = np.empty_like(xyz, dtype=np.float32)
    full_idx = np.arange(n, dtype=np.float64)
    sub_idx = np.arange(0, n, stride, dtype=np.float64)

    for ch in range(3):
        sig = xyz[:, ch].astype(np.float64)
        filtered, _ = sosfilt(sos, sig, zi=zi_unit * sig[0])
        decimated = filtered[::stride]
        out[:, ch] = np.interp(full_idx, sub_idx, decimated).astype(np.float32)
    return out


def make_windows(
    xyz: np.ndarray,
    labels: np.ndarray,
    win_sec: float = 2.0,
    step_sec: float = 1.0,
    fs: float = ORIG_HZ,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice a continuous (N, 3) recording into fixed 2-second windows every 1 second.

    Returns:
      X: (num_windows, 3, win_len) float32 — channel-first for PyTorch 1D-CNN
      y: (num_windows,) int64 — majority activity class inside the 2s window
      is_transition: (num_windows,) bool — True if more than one label appears in the 2s window
    """
    win_len = int(round(win_sec * fs))
    step_len = int(round(step_sec * fs))
    n = len(xyz)

    xs: List[np.ndarray] = []
    ys: List[int] = []
    trans: List[bool] = []

    for start in range(0, n - win_len + 1, step_len):
        end = start + win_len
        seg_x = xyz[start:end].T  # (3, win_len)
        seg_y = labels[start:end]
        uniq, counts = np.unique(seg_y, return_counts=True)
        maj = int(uniq[np.argmax(counts)])
        xs.append(seg_x)
        ys.append(maj)
        trans.append(len(uniq) > 1)

    return (
        np.stack(xs, axis=0).astype(np.float32),
        np.asarray(ys, dtype=np.int64),
        np.asarray(trans, dtype=bool),
    )


def compute_train_norm_stats(subject_ids: List[int]) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-channel (x, y, z) mean and std strictly on training subjects."""
    chunks = [load_subject_right_wrist(sid)[0] for sid in subject_ids]
    cat = np.concatenate(chunks, axis=0)
    mean = cat.mean(axis=0).astype(np.float32)  # (3,)
    std = np.maximum(cat.std(axis=0), 1e-6).astype(np.float32)  # (3,)
    return mean, std


def normalize_windows(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Standardize (num_windows, 3, T) windows using training-only mean and std."""
    return (X - mean[None, :, None]) / std[None, :, None]


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect or download WEAR right-wrist data.")
    parser.add_argument(
        "--subjects",
        type=int,
        nargs="+",
        default=[0],
        help="Subject IDs to download/inspect (default: 0; pass 0..23 or --all).",
    )
    parser.add_argument("--all", action="store_true", help="Download and cache all 24 subjects.")
    args = parser.parse_args()

    sids = ALL_SUBJECTS if args.all else args.subjects
    for sid in sids:
        xyz, labels = load_subject_right_wrist(sid)
        X50, y, is_tr = make_windows(xyz, labels)
        xyz6 = downsample_honest(xyz, target_hz=6.25)
        X6, _, _ = make_windows(xyz6, labels)
        diff = float(np.mean(np.abs(X50 - X6)))
        print(
            f"sbj_{sid:02d} | {len(xyz):>6d} samples ({len(xyz)/ORIG_HZ/60:.1f} min) "
            f"| {len(X50):>4d} windows (shape {X50.shape}) "
            f"| transitions: {int(is_tr.sum()):>3d} ({100*is_tr.mean():.1f}%) "
            f"| classes: {len(np.unique(y)):>2d}/19 "
            f"| |50Hz - 6.25Hz| MAE: {diff:.3f} g"
        )


if __name__ == "__main__":
    main()
