"""Part 3: Offline adaptive-sensing policy simulator on WEAR (zero participant leakage).

Simulates a smartwatch controller operating second-by-second on continuous unseen workout
streams (one participant at a time, never crossing participant boundaries):
  - At second t, the controller observes ONLY the window captured at its active rate r_t.
  - It outputs prediction y_hat_t and chooses next second's rate r_{t+1} (causal control).

All thresholds, temperatures, and high-frequency-sensitive class sets are chosen strictly
on validation participants (sbj_15..17), then frozen and evaluated ONCE on the four official
unseen WEAR test participants (sbj_20..23; repeated sessions sbj_18 and sbj_19 excluded).

Policies compared (for both `high_rate_only` and `multi_rate` models):
  1. Fixed sampling rates (50.0, 25.0, 12.5, 6.25 Hz)
  2. Naive unguarded raw-softmax entropy switching (no calibration, no hysteresis)
  3. Guarded uncertainty-only adaptive policy (val-calibrated entropy + MC-dropout MI
     + transition/class-change escalation + step-down hysteresis)
  4. Guarded rate-aware + uncertainty policy (adds val-learned high-frequency class guard)
  5. Rate-matched random control (20 seeds) at the exact same test Hz budget as each
     adaptive policy, to verify real decision value over chance.

Outputs:
  - `results/policy_metrics.json` (all tables, Pareto curves, per-class H1 audit,
    and saved sbj_19 live timeline for Part 4 plotting).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import f1_score

from data import CLASS_NAMES, RATES_HZ

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

# Ascending order of sampling rates for step-up / step-down logic
RATES_ASC: Tuple[float, ...] = (6.25, 12.5, 25.0, 50.0)

FAST_CLASSES = {
    "jogging",
    "jogging (rotating arms)",
    "jogging (skipping)",
    "jogging (sidesteps)",
    "jogging (butt-kicks)",
    "burpees",
}
STRENGTH_CLASSES = {
    "push-ups",
    "push-ups (complex)",
    "sit-ups",
    "sit-ups (complex)",
    "lunges",
    "lunges (complex)",
    "bench-dips",
}
SLOW_CLASSES = {
    "null",
    "stretching (triceps)",
    "stretching (lunging)",
    "stretching (shoulders)",
    "stretching (hamstrings)",
    "stretching (lumbar rotation)",
}


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / max(temperature, 1e-3)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def norm_entropy(probs: np.ndarray) -> np.ndarray:
    ent = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=-1)
    return ent / np.log(probs.shape[-1])


def load_split_predictions(
    cache: np.lib.npyio.NpzFile,
    rate_metrics: Dict[str, object],
    mode: str,
    split: str,
) -> Dict[str, object]:
    """Load per-rate raw/calibrated probs, predictions, entropies, and MI for a split."""
    temps = rate_metrics["models"][mode]["temperatures"]  # type: ignore[index]
    probs_raw: Dict[float, np.ndarray] = {}
    probs_cal: Dict[float, np.ndarray] = {}
    ent_raw: Dict[float, np.ndarray] = {}
    ent_cal: Dict[float, np.ndarray] = {}
    mi_map: Dict[float, np.ndarray] = {}

    for r in RATES_ASC:
        tag = f"{mode}_r{str(r).replace('.', '_')}"
        logits = cache[f"{split}_logits_{tag}"].astype(np.float64)
        mi = cache[f"{split}_mi_{tag}"].astype(np.float64)
        p_raw = softmax_np(logits, temperature=1.0)
        p_cal = softmax_np(logits, temperature=float(temps[str(r)]))
        probs_raw[r] = p_raw
        probs_cal[r] = p_cal
        ent_raw[r] = norm_entropy(p_raw)
        ent_cal[r] = norm_entropy(p_cal)
        mi_map[r] = mi

    return {
        "y": cache[f"{split}_y"].astype(np.int64),
        "is_transition": cache[f"{split}_is_transition"].astype(bool),
        "subject_id": cache[f"{split}_subject_id"].astype(np.int64),
        "probs_raw": probs_raw,
        "probs_cal": probs_cal,
        "ent_raw": ent_raw,
        "ent_cal": ent_cal,
        "mi": mi_map,
    }


def evaluate_trace(
    preds: np.ndarray,
    confs: np.ndarray,
    rates: np.ndarray,
    y: np.ndarray,
    is_transition: np.ndarray,
    subject_id: np.ndarray,
) -> Dict[str, object]:
    """Compute all accuracy, sensor-budget, stability, and safety metrics from a trace."""
    macro_f1 = float(f1_score(y, preds, average="macro", zero_division=0))
    acc = float(np.mean(preds == y))
    avg_hz = float(np.mean(rates))
    budget_pct = 100.0 * avg_hz / 50.0
    overconf_err = float(np.mean((preds != y) & (confs >= 0.80)))

    # Transition responsiveness: fraction of transition windows observed at >= 25 Hz
    tr_mask = is_transition
    tr_high_pct = float(100.0 * np.mean(rates[tr_mask] >= 25.0)) if np.any(tr_mask) else 0.0
    tr_acc = float(np.mean(preds[tr_mask] == y[tr_mask])) if np.any(tr_mask) else 0.0

    # Rate switching frequency per minute (counted strictly within each subject)
    switches = 0
    total_steps = 0
    for sid in np.unique(subject_id):
        r_s = rates[subject_id == sid]
        if len(r_s) > 1:
            switches += int(np.sum(r_s[1:] != r_s[:-1]))
            total_steps += len(r_s) - 1
    switches_per_min = 60.0 * switches / max(total_steps, 1)

    rate_fracs = {
        str(r): round(float(np.mean(rates == r)), 4)
        for r in RATES_ASC
    }

    # Per-subject Macro-F1 spread for transparent unseen-person variance
    per_sbj_f1 = {}
    for sid in np.unique(subject_id):
        m = subject_id == sid
        per_sbj_f1[f"sbj_{int(sid)}"] = round(
            float(f1_score(y[m], preds[m], average="macro", zero_division=0)), 4
        )

    return {
        "macro_f1": round(macro_f1, 4),
        "accuracy": round(acc, 4),
        "avg_hz": round(avg_hz, 2),
        "sensor_budget_pct": round(budget_pct, 1),
        "overconf_err_ge80": round(overconf_err, 4),
        "transition_high_rate_pct": round(tr_high_pct, 1),
        "transition_acc": round(tr_acc, 4),
        "switches_per_min": round(switches_per_min, 2),
        "rate_distribution": rate_fracs,
        "per_subject_f1": per_sbj_f1,
    }


def block_bootstrap_f1_diff(
    preds_a: np.ndarray,
    preds_b: np.ndarray,
    y: np.ndarray,
    subject_id: np.ndarray,
    block_len: int = 30,
    n_boot: int = 400,
    seed: int = 42,
) -> Dict[str, float]:
    """30-second block bootstrap CI for Macro-F1(A) - Macro-F1(B) preserving temporal autocorrelation."""
    rng = np.random.default_rng(seed)
    blocks: List[np.ndarray] = []
    for sid in np.unique(subject_id):
        idx = np.where(subject_id == sid)[0]
        for start in range(0, len(idx), block_len):
            blocks.append(idx[start : start + block_len])

    n_blocks = len(blocks)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        chosen = rng.integers(0, n_blocks, size=n_blocks)
        sel = np.concatenate([blocks[i] for i in chosen])
        f1_a = f1_score(y[sel], preds_a[sel], average="macro", zero_division=0)
        f1_b = f1_score(y[sel], preds_b[sel], average="macro", zero_division=0)
        diffs[b] = f1_a - f1_b

    return {
        "mean_diff": round(float(diffs.mean()), 4),
        "ci95_low": round(float(np.percentile(diffs, 2.5)), 4),
        "ci95_high": round(float(np.percentile(diffs, 97.5)), 4),
    }


def simulate_fixed(data: Dict[str, object], rate: float, calibrated: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    probs = (data["probs_cal"] if calibrated else data["probs_raw"])[rate]  # type: ignore[index]
    preds = probs.argmax(axis=-1)
    confs = probs.max(axis=-1)
    rates = np.full(len(preds), rate, dtype=np.float64)
    return preds, confs, rates


def simulate_unguarded_entropy(
    data: Dict[str, object],
    tau_up: float,
    tau_down: float,
    allowed_rates: Sequence[float] = (6.25, 12.5, 25.0, 50.0),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Naive baseline: uncalibrated raw softmax entropy, immediate jump up/down, no hysteresis."""
    subject_id: np.ndarray = data["subject_id"]  # type: ignore[assignment]
    probs_raw: Dict[float, np.ndarray] = data["probs_raw"]  # type: ignore[assignment]
    ent_raw: Dict[float, np.ndarray] = data["ent_raw"]  # type: ignore[assignment]

    n = len(subject_id)
    preds = np.empty(n, dtype=np.int64)
    confs = np.empty(n, dtype=np.float64)
    rates = np.empty(n, dtype=np.float64)

    r_list = list(allowed_rates)
    max_idx = len(r_list) - 1

    for sid in np.unique(subject_id):
        indices = np.where(subject_id == sid)[0]
        r_idx = max_idx  # start workout at max allowed rate
        for t in indices:
            r = r_list[r_idx]
            p = probs_raw[r][t]
            h = float(ent_raw[r][t])
            preds[t] = int(p.argmax())
            confs[t] = float(p.max())
            rates[t] = r

            # Causal decision for NEXT second (t + 1)
            if h >= tau_up:
                r_idx = max_idx
            elif h <= tau_down:
                r_idx = 0
            else:
                # Middle zone: step down slowly or hold
                r_idx = max(0, min(max_idx, r_idx))

    return preds, confs, rates


def simulate_guarded_adaptive(
    data: Dict[str, object],
    tau_ent_up: float,
    tau_ent_down: float,
    tau_mi_up: float,
    hold_steps: int = 3,
    allowed_rates: Sequence[float] = (6.25, 12.5, 25.0),
    escalate_on_class_change: bool = True,
    sensitive_classes: Optional[set] = None,
    probe_interval: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal guarded policy with calibration, MI check, change trigger & hysteresis.

    Rules executed at second t (using ONLY observation at active rate r_t) to set r_{t+1}:
      1. Escalate immediately to max allowed rate if ANY guard triggers:
           - calibrated normalized entropy >= tau_ent_up
           - MC-dropout mutual information >= tau_mi_up
           - predicted class changed vs previous second (if enabled)
           - predicted class belongs to validation-identified high-frequency class set (if enabled)
           - periodic low-rate probe timer expired (if probe_interval > 0)
      2. Step down by ONE level only after `hold_steps` consecutive calm seconds
         (entropy <= tau_ent_down AND MI < tau_mi_up AND stable class prediction).
    """
    subject_id: np.ndarray = data["subject_id"]  # type: ignore[assignment]
    probs_cal: Dict[float, np.ndarray] = data["probs_cal"]  # type: ignore[assignment]
    ent_cal: Dict[float, np.ndarray] = data["ent_cal"]  # type: ignore[assignment]
    mi_map: Dict[float, np.ndarray] = data["mi"]  # type: ignore[assignment]

    n = len(subject_id)
    preds = np.empty(n, dtype=np.int64)
    confs = np.empty(n, dtype=np.float64)
    rates = np.empty(n, dtype=np.float64)

    r_list = list(allowed_rates)
    max_idx = len(r_list) - 1
    sens = sensitive_classes or set()

    for sid in np.unique(subject_id):
        indices = np.where(subject_id == sid)[0]
        r_idx = max_idx
        calm_streak = 0
        low_streak = 0
        prev_pred = -1

        for t in indices:
            r = r_list[r_idx]
            p = probs_cal[r][t]
            h = float(ent_cal[r][t])
            mi = float(mi_map[r][t])
            pred = int(p.argmax())

            preds[t] = pred
            confs[t] = float(p.max())
            rates[t] = r

            class_changed = escalate_on_class_change and (prev_pred != -1) and (pred != prev_pred)
            needs_high_freq = pred in sens
            probe_due = (probe_interval > 0) and (r_idx == 0) and (low_streak + 1 >= probe_interval)

            uncertain = (h >= tau_ent_up) or (mi >= tau_mi_up)

            if uncertain or class_changed or needs_high_freq or probe_due:
                r_idx = max_idx
                calm_streak = 0
                low_streak = 0
            elif (h <= tau_ent_down) and (mi < tau_mi_up):
                calm_streak += 1
                if calm_streak >= hold_steps and r_idx > 0:
                    r_idx -= 1
                    calm_streak = 0
                if r_idx == 0:
                    low_streak += 1
                else:
                    low_streak = 0
            else:
                calm_streak = 0
                low_streak = low_streak + 1 if r_idx == 0 else 0

            prev_pred = pred

    return preds, confs, rates


def simulate_random_matched(
    data: Dict[str, object],
    target_rate_dist: Dict[str, float],
    n_seeds: int = 20,
) -> Dict[str, object]:
    """Rate-distribution-matched random control averaged over n_seeds on the same split."""
    y: np.ndarray = data["y"]  # type: ignore[assignment]
    probs_cal: Dict[float, np.ndarray] = data["probs_cal"]  # type: ignore[assignment]
    n = len(y)

    rates_arr = np.array(RATES_ASC, dtype=np.float64)
    probs_vec = np.array([target_rate_dist[str(r)] for r in RATES_ASC], dtype=np.float64)
    probs_vec = probs_vec / probs_vec.sum()

    f1s, accs, hzs = [], [], []
    first_preds = None
    for s in range(n_seeds):
        rng = np.random.default_rng(1000 + s)
        chosen = rng.choice(rates_arr, size=n, p=probs_vec)
        preds = np.empty(n, dtype=np.int64)
        for r in RATES_ASC:
            m = chosen == r
            if np.any(m):
                preds[m] = probs_cal[r][m].argmax(axis=-1)
        if first_preds is None:
            first_preds = preds
        f1s.append(float(f1_score(y, preds, average="macro", zero_division=0)))
        accs.append(float(np.mean(preds == y)))
        hzs.append(float(np.mean(chosen)))

    return {
        "macro_f1_mean": round(float(np.mean(f1s)), 4),
        "macro_f1_std": round(float(np.std(f1s)), 4),
        "accuracy_mean": round(float(np.mean(accs)), 4),
        "avg_hz": round(float(np.mean(hzs)), 2),
        "sensor_budget_pct": round(100.0 * float(np.mean(hzs)) / 50.0, 1),
        "sample_preds": first_preds,
    }


def learn_val_sensitive_classes(val_data: Dict[str, object], ref_rate: float = 25.0, drop_thresh: float = 0.08) -> List[int]:
    """Identify strictly on VAL which classes lose >= drop_thresh F1 at 6.25 Hz vs ref_rate."""
    y: np.ndarray = val_data["y"]  # type: ignore[assignment]
    p_ref = val_data["probs_cal"][ref_rate].argmax(axis=-1)  # type: ignore[index]
    p_low = val_data["probs_cal"][6.25].argmax(axis=-1)  # type: ignore[index]
    f1_ref = f1_score(y, p_ref, average=None, labels=list(range(len(CLASS_NAMES))), zero_division=0)
    f1_low = f1_score(y, p_low, average=None, labels=list(range(len(CLASS_NAMES))), zero_division=0)
    return [i for i in range(len(CLASS_NAMES)) if (f1_ref[i] - f1_low[i]) >= drop_thresh]


def per_class_h1_audit(test_data: Dict[str, object]) -> Dict[str, object]:
    """Verify H1: per-class F1 across rates and fast vs strength vs slow group averages."""
    y: np.ndarray = test_data["y"]  # type: ignore[assignment]
    per_class: Dict[str, Dict[str, float]] = {}
    f1_by_rate: Dict[float, np.ndarray] = {}
    for r in RATES_HZ:
        preds = test_data["probs_cal"][r].argmax(axis=-1)  # type: ignore[index]
        f1_by_rate[r] = f1_score(y, preds, average=None, labels=list(range(len(CLASS_NAMES))), zero_division=0)

    for idx, cname in enumerate(CLASS_NAMES):
        f50 = float(f1_by_rate[50.0][idx])
        f25 = float(f1_by_rate[25.0][idx])
        f12 = float(f1_by_rate[12.5][idx])
        f6 = float(f1_by_rate[6.25][idx])
        per_class[cname] = {
            "50.0": round(f50, 4),
            "25.0": round(f25, 4),
            "12.5": round(f12, 4),
            "6.25": round(f6, 4),
            "drop_50_to_6_25": round(f50 - f6, 4),
        }

    groups = {
        "fast_cardio": FAST_CLASSES,
        "strength_medium": STRENGTH_CLASSES,
        "slow_static": SLOW_CLASSES,
    }
    group_summary = {}
    for gname, gset in groups.items():
        idxs = [i for i, c in enumerate(CLASS_NAMES) if c in gset]
        g50 = float(np.mean(f1_by_rate[50.0][idxs]))
        g25 = float(np.mean(f1_by_rate[25.0][idxs]))
        g12 = float(np.mean(f1_by_rate[12.5][idxs]))
        g6 = float(np.mean(f1_by_rate[6.25][idxs]))
        group_summary[gname] = {
            "50.0": round(g50, 4),
            "25.0": round(g25, 4),
            "12.5": round(g12, 4),
            "6.25": round(g6, 4),
            "drop_50_to_6_25": round(g50 - g6, 4),
        }

    return {"per_class": per_class, "groups": group_summary}


def sweep_and_select_on_val(
    val_data: Dict[str, object],
    test_data: Dict[str, object],
    mode: str,
) -> Dict[str, object]:
    """Tune policy hyperparameters strictly on VAL, freeze, and evaluate ONCE on TEST."""
    val_y: np.ndarray = val_data["y"]  # type: ignore[assignment]
    val_tr: np.ndarray = val_data["is_transition"]  # type: ignore[assignment]
    val_sbj: np.ndarray = val_data["subject_id"]  # type: ignore[assignment]

    test_y: np.ndarray = test_data["y"]  # type: ignore[assignment]
    test_tr: np.ndarray = test_data["is_transition"]  # type: ignore[assignment]
    test_sbj: np.ndarray = test_data["subject_id"]  # type: ignore[assignment]

    # 1. Fixed-rate baselines on test
    fixed_test = {}
    for r in RATES_HZ:
        p, c, rr = simulate_fixed(test_data, r, calibrated=True)
        fixed_test[str(r)] = evaluate_trace(p, c, rr, test_y, test_tr, test_sbj)

    # 2. Validation sweep for unguarded raw entropy (operating over all 4 rates)
    unguarded_grid = []
    for tau_up in (0.25, 0.35, 0.45, 0.55, 0.65, 0.75):
        for tau_down in (0.15, 0.25, 0.35, 0.45, 0.55):
            if tau_down > tau_up:
                continue
            vp, vc, vr = simulate_unguarded_entropy(val_data, tau_up, tau_down, allowed_rates=(6.25, 12.5, 25.0, 50.0))
            vm = evaluate_trace(vp, vc, vr, val_y, val_tr, val_sbj)
            unguarded_grid.append({"tau_up": tau_up, "tau_down": tau_down, "val": vm})

    # Select best unguarded operating points at three validation budget buckets (<=15 Hz, <=22 Hz, <=32 Hz)
    def pick_best(grid: List[Dict[str, object]], max_hz: float, min_hz: float = 0.0) -> Optional[Dict[str, object]]:
        cands = [g for g in grid if min_hz <= g["val"]["avg_hz"] <= max_hz]  # type: ignore[index]
        if not cands:
            return None
        return max(cands, key=lambda g: (g["val"]["macro_f1"], -g["val"]["avg_hz"]))  # type: ignore[index]

    # Evaluate representative unguarded frontier (val-selected per budget bin) on TEST
    unguarded_test_points = []
    seen_cfg = set()
    for lo, hi in ((6.25, 13.0), (13.0, 20.0), (20.0, 30.0), (30.0, 42.0)):
        best = pick_best(unguarded_grid, max_hz=hi, min_hz=lo)
        if best is None:
            continue
        cfg = (best["tau_up"], best["tau_down"])
        if cfg in seen_cfg:
            continue
        seen_cfg.add(cfg)
        tp, tc, tr = simulate_unguarded_entropy(test_data, best["tau_up"], best["tau_down"], allowed_rates=(6.25, 12.5, 25.0, 50.0))  # type: ignore[arg-type]
        tm = evaluate_trace(tp, tc, tr, test_y, test_tr, test_sbj)
        rand_ctrl = simulate_random_matched(test_data, tm["rate_distribution"])  # type: ignore[arg-type]
        ci_vs_rand = block_bootstrap_f1_diff(tp, rand_ctrl["sample_preds"], test_y, test_sbj)
        rand_ctrl_clean = {k: v for k, v in rand_ctrl.items() if k != "sample_preds"}
        unguarded_test_points.append({
            "config": {"tau_up": best["tau_up"], "tau_down": best["tau_down"]},
            "val_avg_hz": best["val"]["avg_hz"],  # type: ignore[index]
            "val_macro_f1": best["val"]["macro_f1"],  # type: ignore[index]
            "test": tm,
            "random_matched": rand_ctrl_clean,
            "bootstrap_vs_random": ci_vs_rand,
        })

    # 3. Validation sweep for Guarded Uncertainty-Only Policy (capped at 25 Hz because VAL shows 25 Hz == 50 Hz)
    #    Use val MI percentiles so threshold adapts honestly to each model's MI scale.
    val_mi_low = val_data["mi"][6.25]  # type: ignore[index]
    mi_quantiles = [float(np.quantile(val_mi_low, q)) for q in (0.75, 0.85, 0.92, 0.99)]

    guarded_uq_grid = []
    for tau_up in (0.30, 0.40, 0.50, 0.60, 0.70):
        for tau_down in (0.20, 0.30, 0.40, 0.50):
            if tau_down > tau_up:
                continue
            for tau_mi in mi_quantiles:
                for hold in (2, 4, 6):
                    vp, vc, vr = simulate_guarded_adaptive(
                        val_data,
                        tau_ent_up=tau_up,
                        tau_ent_down=tau_down,
                        tau_mi_up=tau_mi,
                        hold_steps=hold,
                        allowed_rates=(6.25, 12.5, 25.0),
                        escalate_on_class_change=True,
                        sensitive_classes=None,
                    )
                    vm = evaluate_trace(vp, vc, vr, val_y, val_tr, val_sbj)
                    guarded_uq_grid.append({
                        "tau_ent_up": tau_up,
                        "tau_ent_down": tau_down,
                        "tau_mi_up": round(tau_mi, 4),
                        "hold_steps": hold,
                        "val": vm,
                    })

    guarded_uq_test_points = []
    seen_uq = set()
    for lo, hi in ((6.25, 10.5), (10.5, 14.0), (14.0, 18.0), (18.0, 22.0)):
        best = pick_best(guarded_uq_grid, max_hz=hi, min_hz=lo)
        if best is None:
            continue
        cfg = (best["tau_ent_up"], best["tau_ent_down"], best["tau_mi_up"], best["hold_steps"])
        if cfg in seen_uq:
            continue
        seen_uq.add(cfg)
        tp, tc, tr = simulate_guarded_adaptive(
            test_data,
            tau_ent_up=best["tau_ent_up"],  # type: ignore[arg-type]
            tau_ent_down=best["tau_ent_down"],  # type: ignore[arg-type]
            tau_mi_up=best["tau_mi_up"],  # type: ignore[arg-type]
            hold_steps=best["hold_steps"],  # type: ignore[arg-type]
            allowed_rates=(6.25, 12.5, 25.0),
            escalate_on_class_change=True,
            sensitive_classes=None,
        )
        tm = evaluate_trace(tp, tc, tr, test_y, test_tr, test_sbj)
        rand_ctrl = simulate_random_matched(test_data, tm["rate_distribution"])  # type: ignore[arg-type]
        ci_vs_rand = block_bootstrap_f1_diff(tp, rand_ctrl["sample_preds"], test_y, test_sbj)
        rand_ctrl_clean = {k: v for k, v in rand_ctrl.items() if k != "sample_preds"}
        guarded_uq_test_points.append({
            "config": {
                "tau_ent_up": best["tau_ent_up"],
                "tau_ent_down": best["tau_ent_down"],
                "tau_mi_up": best["tau_mi_up"],
                "hold_steps": best["hold_steps"],
                "allowed_rates": [6.25, 12.5, 25.0],
            },
            "val_avg_hz": best["val"]["avg_hz"],  # type: ignore[index]
            "val_macro_f1": best["val"]["macro_f1"],  # type: ignore[index]
            "test": tm,
            "random_matched": rand_ctrl_clean,
            "bootstrap_vs_random": ci_vs_rand,
        })

    # 4. Guarded Rate-Aware + Uncertainty Policy (high-frequency sensitive classes learned strictly on VAL!)
    sens_classes = learn_val_sensitive_classes(val_data, ref_rate=25.0, drop_thresh=0.06)
    sens_set = set(sens_classes)
    guarded_ra_grid = []
    for tau_up in (0.35, 0.45, 0.55, 0.65):
        for tau_down in (0.25, 0.35, 0.45, 0.55):
            if tau_down > tau_up:
                continue
            for tau_mi in mi_quantiles[1:]:
                for hold in (2, 4, 6):
                    vp, vc, vr = simulate_guarded_adaptive(
                        val_data,
                        tau_ent_up=tau_up,
                        tau_ent_down=tau_down,
                        tau_mi_up=tau_mi,
                        hold_steps=hold,
                        allowed_rates=(6.25, 12.5, 25.0),
                        escalate_on_class_change=True,
                        sensitive_classes=sens_set,
                    )
                    vm = evaluate_trace(vp, vc, vr, val_y, val_tr, val_sbj)
                    guarded_ra_grid.append({
                        "tau_ent_up": tau_up,
                        "tau_ent_down": tau_down,
                        "tau_mi_up": round(tau_mi, 4),
                        "hold_steps": hold,
                        "val": vm,
                    })

    # Pick single headline rate-aware operating point on VAL maximizing F1 under <= 18 Hz (<= 36% sensor budget)
    best_ra = pick_best(guarded_ra_grid, max_hz=18.0, min_hz=6.25) or pick_best(guarded_ra_grid, max_hz=25.0)
    ra_result = None
    ra_trace = None
    if best_ra is not None:
        tp, tc, tr = simulate_guarded_adaptive(
            test_data,
            tau_ent_up=best_ra["tau_ent_up"],  # type: ignore[arg-type]
            tau_ent_down=best_ra["tau_ent_down"],  # type: ignore[arg-type]
            tau_mi_up=best_ra["tau_mi_up"],  # type: ignore[arg-type]
            hold_steps=best_ra["hold_steps"],  # type: ignore[arg-type]
            allowed_rates=(6.25, 12.5, 25.0),
            escalate_on_class_change=True,
            sensitive_classes=sens_set,
        )
        tm = evaluate_trace(tp, tc, tr, test_y, test_tr, test_sbj)
        rand_ctrl = simulate_random_matched(test_data, tm["rate_distribution"])  # type: ignore[arg-type]
        ci_vs_rand = block_bootstrap_f1_diff(tp, rand_ctrl["sample_preds"], test_y, test_sbj)
        p_fixed_12, _, _ = simulate_fixed(test_data, 12.5, calibrated=True)
        ci_vs_12 = block_bootstrap_f1_diff(tp, p_fixed_12, test_y, test_sbj)
        p_fixed_6, _, _ = simulate_fixed(test_data, 6.25, calibrated=True)
        ci_vs_6 = block_bootstrap_f1_diff(tp, p_fixed_6, test_y, test_sbj)
        rand_ctrl_clean = {k: v for k, v in rand_ctrl.items() if k != "sample_preds"}
        ra_result = {
            "val_sensitive_classes": [CLASS_NAMES[i] for i in sens_classes],
            "config": {
                "tau_ent_up": best_ra["tau_ent_up"],
                "tau_ent_down": best_ra["tau_ent_down"],
                "tau_mi_up": best_ra["tau_mi_up"],
                "hold_steps": best_ra["hold_steps"],
                "allowed_rates": [6.25, 12.5, 25.0],
            },
            "val_avg_hz": best_ra["val"]["avg_hz"],  # type: ignore[index]
            "val_macro_f1": best_ra["val"]["macro_f1"],  # type: ignore[index]
            "test": tm,
            "random_matched": rand_ctrl_clean,
            "bootstrap_vs_random": ci_vs_rand,
            "bootstrap_vs_fixed_12_5": ci_vs_12,
            "bootstrap_vs_fixed_6_25": ci_vs_6,
        }
        ra_trace = (tp, tc, tr)

    return {
        "fixed": fixed_test,
        "unguarded_entropy": unguarded_test_points,
        "guarded_uq_only": guarded_uq_test_points,
        "guarded_rate_aware": ra_result,
        "h1_per_class": per_class_h1_audit(test_data),
        "_ra_trace": ra_trace,
    }


def main() -> None:
    with open(RESULTS_DIR / "rate_metrics.json", "r", encoding="utf-8") as f:
        rate_metrics = json.load(f)
    cache = np.load(RESULTS_DIR / "val_test_cache.npz")

    out: Dict[str, object] = {"models": {}}
    saved_timelines: Dict[str, np.ndarray] = {}

    for mode in ("high_rate_only", "multi_rate"):
        val_data = load_split_predictions(cache, rate_metrics, mode, "val")
        test_data = load_split_predictions(cache, rate_metrics, mode, "test")
        res = sweep_and_select_on_val(val_data, test_data, mode)
        ra_trace = res.pop("_ra_trace")

        # Save unseen test subject live traces (sbj_20..23) for Part 4 timeline figure
        if ra_trace is not None:
            tp, tc, tr = ra_trace
            for sid_plot in (20, 21, 22, 23):
                m_s = test_data["subject_id"] == sid_plot  # type: ignore[index]
                if not np.any(m_s):
                    continue
                saved_timelines[f"{mode}_sbj{sid_plot}_y"] = test_data["y"][m_s]  # type: ignore[index]
                saved_timelines[f"{mode}_sbj{sid_plot}_pred"] = tp[m_s]
                saved_timelines[f"{mode}_sbj{sid_plot}_conf"] = tc[m_s]
                saved_timelines[f"{mode}_sbj{sid_plot}_rate"] = tr[m_s]
                saved_timelines[f"{mode}_sbj{sid_plot}_ent_cal_active"] = np.array([
                    test_data["ent_cal"][float(r)][idx]  # type: ignore[index]
                    for idx, r in zip(np.where(m_s)[0], tr[m_s])
                ], dtype=np.float32)

        out["models"][mode] = res  # type: ignore[index]

    with open(RESULTS_DIR / "policy_metrics.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    if saved_timelines:
        np.savez_compressed(RESULTS_DIR / "unseen_timelines.npz", **saved_timelines)

    # Concise terminal summary
    for mode in ("high_rate_only", "multi_rate"):
        m = out["models"][mode]  # type: ignore[index]
        print(f"\n================ {mode.upper()} (LOCKED TEST: 4 UNSEEN PARTICIPANTS sbj_20..23) ================")
        print("H1 Group F1 (50 Hz -> 6.25 Hz):")
        for gname, gvals in m["h1_per_class"]["groups"].items():
            print(f"  {gname:16s}: 50Hz={gvals['50.0']:.4f} | 25Hz={gvals['25.0']:.4f} | 12.5Hz={gvals['12.5']:.4f} | 6.25Hz={gvals['6.25']:.4f} (drop={gvals['drop_50_to_6_25']:+.4f})")

        print("\nFixed Rates:")
        for r in RATES_HZ:
            fx = m["fixed"][str(r)]
            print(f"  Fixed {r:5.2f}Hz ({fx['sensor_budget_pct']:5.1f}%): F1={fx['macro_f1']:.4f} | Acc={fx['accuracy']:.4f} | OverConfErr={fx['overconf_err_ge80']:.4f}")

        print("\nUnguarded Raw Entropy (val-tuned):")
        for pt in m["unguarded_entropy"]:
            t = pt["test"]
            rc = pt["random_matched"]
            ci = pt["bootstrap_vs_random"]
            print(
                f"  Unguarded {t['avg_hz']:5.2f}Hz ({t['sensor_budget_pct']:5.1f}%): F1={t['macro_f1']:.4f} "
                f"| RandMatch={rc['macro_f1_mean']:.4f} (diff={ci['mean_diff']:+.4f} [{ci['ci95_low']:+.4f},{ci['ci95_high']:+.4f}]) "
                f"| TrHigh={t['transition_high_rate_pct']:4.1f}% | Sw/min={t['switches_per_min']:4.1f}"
            )

        print("\nGuarded Uncertainty-Only (val-tuned, <=25Hz):")
        for pt in m["guarded_uq_only"]:
            t = pt["test"]
            rc = pt["random_matched"]
            ci = pt["bootstrap_vs_random"]
            print(
                f"  GuardedUQ {t['avg_hz']:5.2f}Hz ({t['sensor_budget_pct']:5.1f}%): F1={t['macro_f1']:.4f} "
                f"| RandMatch={rc['macro_f1_mean']:.4f} (diff={ci['mean_diff']:+.4f} [{ci['ci95_low']:+.4f},{ci['ci95_high']:+.4f}]) "
                f"| TrHigh={t['transition_high_rate_pct']:4.1f}% | Sw/min={t['switches_per_min']:4.1f}"
            )

        ra = m["guarded_rate_aware"]
        if ra is not None:
            t = ra["test"]
            rc = ra["random_matched"]
            ci_r = ra["bootstrap_vs_random"]
            ci_12 = ra["bootstrap_vs_fixed_12_5"]
            print("\nGuarded Rate-Aware + Uncertainty (val-tuned):")
            print(f"  Val-sensitive classes ({len(ra['val_sensitive_classes'])}): {ra['val_sensitive_classes']}")
            print(
                f"  GuardedRA {t['avg_hz']:5.2f}Hz ({t['sensor_budget_pct']:5.1f}%): F1={t['macro_f1']:.4f} "
                f"| RandMatch={rc['macro_f1_mean']:.4f} (diff={ci_r['mean_diff']:+.4f} [{ci_r['ci95_low']:+.4f},{ci_r['ci95_high']:+.4f}]) "
                f"| vs Fixed12.5={ci_12['mean_diff']:+.4f} [{ci_12['ci95_low']:+.4f},{ci_12['ci95_high']:+.4f}] "
                f"| TrHigh={t['transition_high_rate_pct']:4.1f}% | Sw/min={t['switches_per_min']:4.1f}"
            )


if __name__ == "__main__":
    main()
