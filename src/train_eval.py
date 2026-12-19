"""Part 2B: Train SmartwatchConvLSTM on WEAR right-wrist data and audit 4-rate calibration.

Trains two compact models on strictly participant-disjoint splits across all 22 unique WEAR
participants (15 train: sbj_0..14 / 3 val: sbj_15..17 / 4 unseen test: sbj_20..23; repeated
sessions sbj_18=sbj_0 and sbj_19=sbj_14 excluded per Bock et al., IMWUT 2024, Table 3):
  1. `high_rate_only`: trained strictly on 50 Hz windows (standard baseline).
  2. `multi_rate`:     trained with balanced 25% / 25% / 25% / 25% sampling across
                       (50, 25, 12.5, 6.25 Hz) so no sampling rate dominates training.

Then:
  - Fits per-rate temperature scaling ONLY on validation subjects (zero test leakage).
  - Runs deterministic + MC Dropout (T=10) inference on validation & locked test subjects
    across all 4 sampling rates.
  - Saves metrics to `results/rate_metrics.json` and per-window predictions/uncertainties
    to `results/val_test_cache.npz` for Part 3 (online adaptive sensing policies).
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from data import (
    CLASS_NAMES,
    RATES_HZ,
    TEST_SUBJECTS,
    TRAIN_SUBJECTS,
    VAL_SUBJECTS,
    compute_train_norm_stats,
    downsample_honest,
    load_subject_right_wrist,
    make_windows,
    normalize_windows,
)
from model import SmartwatchConvLSTM, enable_mc_dropout_only

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_split_rate_bank(
    subject_ids: List[int],
    mean: np.ndarray,
    std: np.ndarray,
) -> Dict[str, object]:
    """Precompute normalized 2s windows at all 4 rates for a list of subjects.

    Keeps subject boundaries intact so Part 3 can simulate real continuous workouts
    one subject at a time without crossing subject edges.
    """
    X_by_rate: Dict[float, List[np.ndarray]] = {r: [] for r in RATES_HZ}
    y_all: List[np.ndarray] = []
    tr_all: List[np.ndarray] = []
    sbj_all: List[np.ndarray] = []

    for sid in subject_ids:
        xyz, labels = load_subject_right_wrist(sid)
        _, y_s, tr_s = make_windows(xyz, labels)
        y_all.append(y_s)
        tr_all.append(tr_s)
        sbj_all.append(np.full(len(y_s), sid, dtype=np.int64))
        for r in RATES_HZ:
            xyz_r = downsample_honest(xyz, target_hz=r)
            X_r, _, _ = make_windows(xyz_r, labels)
            X_by_rate[r].append(normalize_windows(X_r, mean, std))

    return {
        "X_by_rate": {r: np.concatenate(X_by_rate[r], axis=0) for r in RATES_HZ},
        "y": np.concatenate(y_all, axis=0),
        "is_transition": np.concatenate(tr_all, axis=0),
        "subject_id": np.concatenate(sbj_all, axis=0),
    }


class MultiRateWindowDataset(Dataset):
    """Serves either 50 Hz-only windows or balanced 25% per rate windows."""

    def __init__(self, bank: Dict[str, object], mode: str = "multi_rate") -> None:
        self.X_by_rate: Dict[float, np.ndarray] = bank["X_by_rate"]  # type: ignore[assignment]
        self.y: np.ndarray = bank["y"]  # type: ignore[assignment]
        self.mode = mode
        self.n = len(self.y)
        self.rates = list(RATES_HZ)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.mode == "high_rate_only":
            rate = 50.0
        else:
            # Uniform 25% per rate across the 4 sampling rates
            rate = self.rates[random.randrange(len(self.rates))]
        x = torch.from_numpy(self.X_by_rate[rate][idx])
        y = torch.tensor(self.y[idx], dtype=torch.long)
        return x, y


def compute_class_weights(y: np.ndarray, num_classes: int = 19) -> torch.Tensor:
    """Inverse-sqrt class weights so frequent 'null' does not drown out workout classes."""
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    w = 1.0 / np.sqrt(counts)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def predict_logits(
    model: nn.Module,
    X: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
    mc_passes: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return deterministic logits (N, C) and optional MC mean probs + mutual info."""
    model.eval()
    n = len(X)
    logits_list = []
    for i in range(0, n, batch_size):
        xb = torch.from_numpy(X[i : i + batch_size]).to(device)
        logits_list.append(model(xb).cpu().numpy())
    det_logits = np.concatenate(logits_list, axis=0)

    if mc_passes <= 1:
        return det_logits, np.zeros(n, dtype=np.float32)

    # MC Dropout passes with BatchNorm locked in eval mode
    enable_mc_dropout_only(model)
    prob_sum = np.zeros((n, det_logits.shape[1]), dtype=np.float64)
    ent_sum = np.zeros(n, dtype=np.float64)
    for _ in range(mc_passes):
        p_chunks = []
        for i in range(0, n, batch_size):
            xb = torch.from_numpy(X[i : i + batch_size]).to(device)
            p_chunks.append(torch.softmax(model(xb), dim=-1).cpu().numpy())
        p = np.concatenate(p_chunks, axis=0).astype(np.float64)
        prob_sum += p
        ent_sum += -np.sum(p * np.log(np.clip(p, 1e-12, 1.0)), axis=-1)
    model.eval()

    mean_p = prob_sum / mc_passes
    total_ent = -np.sum(mean_p * np.log(np.clip(mean_p, 1e-12, 1.0)), axis=-1)
    expected_ent = ent_sum / mc_passes
    mi = np.maximum(0.0, total_ent - expected_ent).astype(np.float32)
    return det_logits, mi


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / max(temperature, 1e-3)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def fit_temperature(val_logits: np.ndarray, val_y: np.ndarray) -> float:
    """Find scalar temperature T > 0 minimizing NLL strictly on validation data."""
    def nll(t: float) -> float:
        p = softmax_np(val_logits, temperature=t)
        return float(-np.mean(np.log(np.clip(p[np.arange(len(val_y)), val_y], 1e-12, 1.0))))

    res = minimize_scalar(nll, bounds=(0.25, 6.0), method="bounded")
    return float(res.x)


def compute_ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error (lower is better)."""
    conf = probs.max(axis=-1)
    pred = probs.argmax(axis=-1)
    acc = (pred == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        mask = (conf > edges[b]) & (conf <= edges[b + 1]) if b > 0 else (conf >= edges[b]) & (conf <= edges[b + 1])
        if np.any(mask):
            ece += (mask.mean()) * abs(acc[mask].mean() - conf[mask].mean())
    return float(ece)


def evaluate_predictions(probs: np.ndarray, y: np.ndarray, mi: np.ndarray) -> Dict[str, float]:
    """Compute Macro-F1, accuracy, ECE, overconfident error rate, and error AUROC."""
    pred = probs.argmax(axis=-1)
    conf = probs.max(axis=-1)
    wrong = (pred != y).astype(np.int64)
    ent = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=-1)
    norm_ent = ent / np.log(probs.shape[1])

    macro_f1 = float(f1_score(y, pred, average="macro", zero_division=0))
    acc = float(np.mean(pred == y))
    ece = compute_ece(probs, y)
    overconf_err = float(np.mean((wrong == 1) & (conf >= 0.80)))
    err_auroc_ent = float(roc_auc_score(wrong, norm_ent)) if 0 < wrong.sum() < len(wrong) else 0.5
    err_auroc_mi = float(roc_auc_score(wrong, mi)) if 0 < wrong.sum() < len(wrong) and mi.max() > 0 else 0.5

    return {
        "macro_f1": round(macro_f1, 4),
        "accuracy": round(acc, 4),
        "ece": round(ece, 4),
        "overconf_err_ge80": round(overconf_err, 4),
        "err_auroc_entropy": round(err_auroc_ent, 4),
        "err_auroc_mi": round(err_auroc_mi, 4),
        "mean_norm_entropy": round(float(norm_ent.mean()), 4),
    }


def train_one_model(
    mode: str,
    train_bank: Dict[str, object],
    val_bank: Dict[str, object],
    device: torch.device,
    epochs: int = 20,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    seed: int = 42,
) -> SmartwatchConvLSTM:
    set_seed(seed)
    ds = MultiRateWindowDataset(train_bank, mode=mode)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    model = SmartwatchConvLSTM(num_classes=len(CLASS_NAMES)).to(device)
    weights = compute_class_weights(train_bank["y"], len(CLASS_NAMES)).to(device)  # type: ignore[arg-type]
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    val_X_by_rate: Dict[float, np.ndarray] = val_bank["X_by_rate"]  # type: ignore[assignment]
    val_y: np.ndarray = val_bank["y"]  # type: ignore[assignment]

    best_score = -1.0
    best_state = None
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(yb)
        scheduler.step()

        # Selection score on validation subjects: 50 Hz for high_rate_only, mean over 4 rates for multi_rate
        eval_rates = [50.0] if mode == "high_rate_only" else list(RATES_HZ)
        f1s = []
        for r in eval_rates:
            logits, _ = predict_logits(model, val_X_by_rate[r], device)
            f1s.append(float(f1_score(val_y, logits.argmax(axis=-1), average="macro", zero_division=0)))
        val_score = float(np.mean(f1s))

        if val_score > best_score:
            best_score = val_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep in (1, 5, 10, 15, epochs):
            print(
                f"[{mode}] ep {ep:02d}/{epochs} | train_loss={total_loss/len(ds):.3f} "
                f"| val_macro_f1={val_score:.4f} (best={best_score:.4f}) | {time.time()-t0:.1f}s"
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    torch.save(best_state, RESULTS_DIR / f"model_{mode}.pt")
    return model


def main() -> None:
    device = get_device()
    print(f"Using device: {device}")
    print(f"Splits: train={len(TRAIN_SUBJECTS)} ({TRAIN_SUBJECTS[0]}..{TRAIN_SUBJECTS[-1]}), "
          f"val={len(VAL_SUBJECTS)} ({VAL_SUBJECTS[0]}..{VAL_SUBJECTS[-1]}), "
          f"test={len(TEST_SUBJECTS)} ({TEST_SUBJECTS[0]}..{TEST_SUBJECTS[-1]})")

    mean, std = compute_train_norm_stats(TRAIN_SUBJECTS)
    print(f"Train-only channel mean={np.round(mean, 3)}, std={np.round(std, 3)}")

    train_bank = build_split_rate_bank(TRAIN_SUBJECTS, mean, std)
    val_bank = build_split_rate_bank(VAL_SUBJECTS, mean, std)
    test_bank = build_split_rate_bank(TEST_SUBJECTS, mean, std)
    print(f"Windows: train={len(train_bank['y'])}, val={len(val_bank['y'])}, test={len(test_bank['y'])}")

    summary: Dict[str, object] = {
        "device": str(device),
        "train_subjects": TRAIN_SUBJECTS,
        "val_subjects": VAL_SUBJECTS,
        "test_subjects": TEST_SUBJECTS,
        "train_windows": int(len(train_bank["y"])),
        "val_windows": int(len(val_bank["y"])),
        "test_windows": int(len(test_bank["y"])),
        "models": {},
    }
    cache_arrays: Dict[str, np.ndarray] = {
        "val_y": val_bank["y"],  # type: ignore[dict-item]
        "val_is_transition": val_bank["is_transition"],  # type: ignore[dict-item]
        "val_subject_id": val_bank["subject_id"],  # type: ignore[dict-item]
        "test_y": test_bank["y"],  # type: ignore[dict-item]
        "test_is_transition": test_bank["is_transition"],  # type: ignore[dict-item]
        "test_subject_id": test_bank["subject_id"],  # type: ignore[dict-item]
    }

    for mode in ("high_rate_only", "multi_rate"):
        print(f"\n========== Training {mode} ==========")
        model = train_one_model(mode, train_bank, val_bank, device, epochs=20)
        model_res: Dict[str, object] = {"temperatures": {}, "val": {}, "test_raw": {}, "test_cal": {}}

        for r in RATES_HZ:
            r_key = str(r)
            val_logits, val_mi = predict_logits(model, val_bank["X_by_rate"][r], device, mc_passes=10)  # type: ignore[index]
            test_logits, test_mi = predict_logits(model, test_bank["X_by_rate"][r], device, mc_passes=10)  # type: ignore[index]

            temp = fit_temperature(val_logits, val_bank["y"])  # type: ignore[arg-type]
            val_probs_cal = softmax_np(val_logits, temperature=temp)
            test_probs_raw = softmax_np(test_logits, temperature=1.0)
            test_probs_cal = softmax_np(test_logits, temperature=temp)

            model_res["temperatures"][r_key] = round(temp, 3)  # type: ignore[index]
            model_res["val"][r_key] = evaluate_predictions(val_probs_cal, val_bank["y"], val_mi)  # type: ignore[index,arg-type]
            model_res["test_raw"][r_key] = evaluate_predictions(test_probs_raw, test_bank["y"], test_mi)  # type: ignore[index,arg-type]
            model_res["test_cal"][r_key] = evaluate_predictions(test_probs_cal, test_bank["y"], test_mi)  # type: ignore[index,arg-type]

            tag = f"{mode}_r{str(r).replace('.', '_')}"
            cache_arrays[f"val_logits_{tag}"] = val_logits.astype(np.float32)
            cache_arrays[f"val_mi_{tag}"] = val_mi.astype(np.float32)
            cache_arrays[f"test_logits_{tag}"] = test_logits.astype(np.float32)
            cache_arrays[f"test_mi_{tag}"] = test_mi.astype(np.float32)

        summary["models"][mode] = model_res  # type: ignore[index]

    with open(RESULTS_DIR / "rate_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    np.savez_compressed(RESULTS_DIR / "val_test_cache.npz", **cache_arrays)

    print("\n================ LOCKED TEST SUMMARY (4 UNSEEN PARTICIPANTS: sbj_20..23) ================")
    for mode in ("high_rate_only", "multi_rate"):
        print(f"\nModel: {mode}")
        print(f"{'Rate':>8} | {'F1':>6} | {'Acc':>6} | {'ECE_raw':>7} | {'ECE_cal':>7} | {'OverConfErr':>11} | {'ErrAUROC':>8} | {'Temp':>5}")
        m = summary["models"][mode]  # type: ignore[index]
        for r in RATES_HZ:
            rk = str(r)
            raw = m["test_raw"][rk]
            cal = m["test_cal"][rk]
            tval = m["temperatures"][rk]
            print(
                f"{r:>6.2f}Hz | {raw['macro_f1']:>6.4f} | {raw['accuracy']:>6.4f} | "
                f"{raw['ece']:>7.4f} | {cal['ece']:>7.4f} | {raw['overconf_err_ge80']:>11.4f} | "
                f"{cal['err_auroc_entropy']:>8.4f} | {tval:>5.2f}"
            )


if __name__ == "__main__":
    main()
