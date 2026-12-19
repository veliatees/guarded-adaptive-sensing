"""Exploratory Compute Footprint, Single-Thread CPU Latency, and Component Ablation Study.

Addresses two practical embedded-ML questions on WEAR (4 official unseen participants sbj_20..23):
  1. Compute vs. sensing trade-off:
       - Hardware-independent model footprint (parameters, float32 / theoretical INT8 KB,
         and exact analytical MACs per 2s window for 1-pass vs. 11-pass MC-Dropout).
       - Real end-to-end single-window, single-thread host CPU latency (median & P95 ms),
         stage breakdown (preprocessing, deterministic pass, 10x MC-Dropout, controller logic),
         and relative slowdown factor vs. fixed 25 Hz (explicitly scoped as a host CPU proxy,
         NOT on-watch power profiling).
  2. Exploratory component ablation (clearly labeled exploratory since locked test outputs were
     already inspected in the main experiment):
       - Removes one guard component at a time from the headline low-switch `GuardedUQ` policy
         (no MC-Dropout [1x compute], no temperature calibration, no hysteresis, no class-change
         trigger, entropy-only) plus separate comparison to `GuardedRA`, with per-participant
         Macro-F1 breakdown across sbj_20..23.

Writes:
  - `results/ablation_and_latency.json`
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from data import (
    CLASS_NAMES,
    TRAIN_SUBJECTS,
    compute_train_norm_stats,
    downsample_honest,
    load_subject_right_wrist,
)
from model import SmartwatchConvLSTM, enable_mc_dropout_only
from policies import (
    evaluate_trace,
    learn_val_sensitive_classes,
    load_split_predictions,
    simulate_fixed,
    simulate_guarded_adaptive,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"


def get_host_environment() -> Dict[str, object]:
    cpu_brand = platform.processor() or platform.machine()
    try:
        out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        if out:
            cpu_brand = out
    except Exception:
        pass
    return {
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "cpu": cpu_brand,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "num_cpu_threads": torch.get_num_threads(),
        "scope_note": (
            "Host single-thread CPU proxy benchmark; absolute ms values do not transfer to "
            "microcontroller smartwatches (e.g., Bangle.js Cortex-M4), while parameter footprint, "
            "analytical MACs, and 1-pass vs. 11-pass relative multipliers are hardware-independent."
        ),
    }


def compute_analytical_footprint(model: SmartwatchConvLSTM, mc_passes: int = 10) -> Dict[str, object]:
    """Exact parameter count, weight memory, and per-window MACs for (1, 3, 100)."""
    n_params = sum(p.numel() for p in model.parameters())
    fp32_kb = (n_params * 4) / 1024.0
    int8_theoretical_kb = (n_params * 1) / 1024.0

    # Exact MACs per layer for input (1, 3, 100)
    macs_conv1 = 3 * 32 * 5 * 100       # Conv1d(3->32, k=5, pad=2, L=100)
    macs_conv2 = 32 * 64 * 5 * 50       # Conv1d(32->64, k=5, pad=2, L=50 after MaxPool(2))
    macs_lstm = 25 * 4 * (64 * 64 + 64 * 64)  # LSTM(64->64, 1 layer, L=25 after MaxPool(2))
    macs_head = 64 * 19                 # Linear(64->19)
    macs_1pass = macs_conv1 + macs_conv2 + macs_lstm + macs_head
    macs_11pass = macs_1pass * (1 + mc_passes)

    return {
        "parameters": int(n_params),
        "weights_fp32_kb": round(fp32_kb, 1),
        "weights_int8_theoretical_kb": round(int8_theoretical_kb, 1),
        "macs_1pass": int(macs_1pass),
        "macs_11pass_mc10": int(macs_11pass),
        "macs_breakdown_1pass": {
            "conv1": macs_conv1,
            "conv2": macs_conv2,
            "lstm": macs_lstm,
            "linear_head": macs_head,
        },
    }


def benchmark_single_window_cpu(
    model: SmartwatchConvLSTM,
    raw_windows: List[np.ndarray],
    mean: np.ndarray,
    std: np.ndarray,
    temp_25: float,
    mc_passes: int = 10,
    warmup: int = 40,
    repeats: int = 250,
) -> Dict[str, object]:
    """Measure real single-window, single-thread CPU latency (ms) and peak Python alloc (KB).

    Does NOT read precomputed predictions from disk — executes preprocessing, PyTorch
    inference, uncertainty calculation, and controller logic live on real sbj_22 windows.
    """
    model = model.to("cpu")
    model.eval()
    mean_col = mean[:, None]
    std_col = std[:, None]
    log_c = float(np.log(len(CLASS_NAMES)))

    def preprocess_window(win_xyz: np.ndarray, target_hz: float) -> torch.Tensor:
        # win_xyz: (100, 3) raw 50 Hz -> causal downsample if <50Hz -> normalize -> (1, 3, 100)
        sig = downsample_honest(win_xyz, target_hz=target_hz) if target_hz < 50.0 else win_xyz
        norm = (sig.T - mean_col) / std_col
        return torch.from_numpy(norm[None, :, :].astype(np.float32))

    def softmax_and_entropy(logits_np: np.ndarray, temp: float) -> tuple[int, float]:
        z = logits_np / temp
        z = z - z.max()
        e = np.exp(z)
        p = e / e.sum()
        ent = float(-np.sum(p * np.log(np.clip(p, 1e-12, 1.0))) / log_c)
        return int(p.argmax()), ent

    def run_method(method: str, idx: int) -> Dict[str, float]:
        win = raw_windows[idx % len(raw_windows)]

        t0 = time.perf_counter()
        target_hz = 50.0 if method == "fixed_50hz" else 25.0
        xb = preprocess_window(win, target_hz=target_hz)
        t1 = time.perf_counter()

        with torch.no_grad():
            model.eval()
            logits = model(xb).numpy()[0]
        t2 = time.perf_counter()

        mi_val = 0.0
        if method == "adaptive_mc_on":
            enable_mc_dropout_only(model)
            prob_sum = np.zeros(len(CLASS_NAMES), dtype=np.float64)
            ent_sum = 0.0
            with torch.no_grad():
                for _ in range(mc_passes):
                    p = torch.softmax(model(xb), dim=-1).numpy()[0].astype(np.float64)
                    prob_sum += p
                    ent_sum += float(-np.sum(p * np.log(np.clip(p, 1e-12, 1.0))))
            model.eval()
            mean_p = prob_sum / mc_passes
            tot_ent = float(-np.sum(mean_p * np.log(np.clip(mean_p, 1e-12, 1.0))))
            mi_val = max(0.0, tot_ent - ent_sum / mc_passes)
        t3 = time.perf_counter()

        if method in ("fixed_50hz", "fixed_25hz"):
            _ = int(logits.argmax())
        else:
            pred, norm_ent = softmax_and_entropy(logits, temp_25)
            # Representative causal controller check
            _escalate = (norm_ent >= 0.60) or (method == "adaptive_mc_on" and mi_val >= 0.1252) or (pred != 1)
        t4 = time.perf_counter()

        return {
            "total_ms": (t4 - t0) * 1000.0,
            "preprocess_ms": (t1 - t0) * 1000.0,
            "infer_1pass_ms": (t2 - t1) * 1000.0,
            "mc_dropout_ms": (t3 - t2) * 1000.0,
            "controller_ms": (t4 - t3) * 1000.0,
        }

    methods = ("fixed_50hz", "fixed_25hz", "adaptive_mc_off", "adaptive_mc_on")
    results: Dict[str, object] = {}

    for m in methods:
        for i in range(warmup):
            run_method(m, i)

        tracemalloc.start()
        records = [run_method(m, i) for i in range(repeats)]
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        totals = np.array([r["total_ms"] for r in records])
        pre = np.array([r["preprocess_ms"] for r in records])
        inf1 = np.array([r["infer_1pass_ms"] for r in records])
        mc = np.array([r["mc_dropout_ms"] for r in records])
        ctrl = np.array([r["controller_ms"] for r in records])

        results[m] = {
            "median_ms": round(float(np.median(totals)), 3),
            "p95_ms": round(float(np.percentile(totals, 95)), 3),
            "mean_ms": round(float(np.mean(totals)), 3),
            "stage_median_ms": {
                "preprocess": round(float(np.median(pre)), 3),
                "infer_1pass": round(float(np.median(inf1)), 3),
                "mc_dropout_10x": round(float(np.median(mc)), 3),
                "controller_logic": round(float(np.median(ctrl)), 4),
            },
            "python_peak_alloc_kb": round(peak_bytes / 1024.0, 1),
        }

    # Relative ratios vs Fixed 25 Hz and Fixed 50 Hz (hardware-transferable multipliers!)
    base_25_inf = results["fixed_25hz"]["stage_median_ms"]["infer_1pass"]  # type: ignore[index]
    base_25_tot = results["fixed_25hz"]["median_ms"]  # type: ignore[index]
    for m in methods:
        st = results[m]["stage_median_ms"]  # type: ignore[index]
        compute_ms = st["infer_1pass"] + st["mc_dropout_10x"] + st["controller_logic"]
        results[m]["model_plus_ctrl_median_ms"] = round(compute_ms, 3)  # type: ignore[index]
        results[m]["rel_total_vs_fixed25"] = round(results[m]["median_ms"] / max(base_25_tot, 1e-6), 2)  # type: ignore[index]
        results[m]["rel_compute_vs_fixed25"] = round(compute_ms / max(base_25_inf, 1e-6), 2)  # type: ignore[index]

    return results


def run_exploratory_ablations(
    val_data: Dict[str, object],
    test_data: Dict[str, object],
    policy_metrics: Dict[str, object],
    mode: str,
) -> List[Dict[str, object]]:
    """Run one-component-at-a-time ablations on the frozen headline GuardedUQ config."""
    y: np.ndarray = test_data["y"]  # type: ignore[assignment]
    tr: np.ndarray = test_data["is_transition"]  # type: ignore[assignment]
    sbj: np.ndarray = test_data["subject_id"]  # type: ignore[assignment]

    m = policy_metrics["models"][mode]  # type: ignore[index]
    # Headline low-switch GuardedUQ config (last point on guarded_uq_only frontier)
    uq_cfg = m["guarded_uq_only"][-1]["config"]
    ra_cfg = m["guarded_rate_aware"]["config"]
    sens = set(learn_val_sensitive_classes(val_data, ref_rate=25.0, drop_thresh=0.06))

    rows: List[Dict[str, object]] = []

    def add_row(name: str, group: str, forward_passes: int, preds: np.ndarray, confs: np.ndarray, rates: np.ndarray) -> None:
        ev = evaluate_trace(preds, confs, rates, y, tr, sbj)
        rows.append({
            "name": name,
            "group": group,
            "forward_passes_per_window": forward_passes,
            "macro_f1": ev["macro_f1"],
            "accuracy": ev["accuracy"],
            "avg_hz": ev["avg_hz"],
            "sensor_budget_pct": ev["sensor_budget_pct"],
            "switches_per_min": ev["switches_per_min"],
            "transition_acc": ev["transition_acc"],
            "transition_high_rate_pct": ev["transition_high_rate_pct"],
            "per_subject_f1": ev["per_subject_f1"],
        })

    # Fixed references
    for r in (50.0, 25.0, 12.5):
        p, c, rr = simulate_fixed(test_data, r, calibrated=True)
        add_row(f"Fixed {r:g} Hz", "fixed_reference", 1, p, c, rr)

    # Raw (uncalibrated) copy for no-calibration ablation
    raw_test_view = dict(test_data)
    raw_test_view["probs_cal"] = test_data["probs_raw"]
    raw_test_view["ent_cal"] = test_data["ent_raw"]

    # Main GuardedUQ component ablations (holding all other params equal to frozen val config)
    ablation_specs = [
        ("Full GuardedUQ (baseline)", 11, test_data, uq_cfg["tau_mi_up"], uq_cfg["hold_steps"], True),
        ("No MC-Dropout (1x compute)", 1, test_data, 999.0, uq_cfg["hold_steps"], True),
        ("No temperature calibration", 11, raw_test_view, uq_cfg["tau_mi_up"], uq_cfg["hold_steps"], True),
        ("No hysteresis (hold=1)", 11, test_data, uq_cfg["tau_mi_up"], 1, True),
        ("No class-change trigger", 11, test_data, uq_cfg["tau_mi_up"], uq_cfg["hold_steps"], False),
        ("Entropy-only (no MI/hold/chg)", 1, test_data, 999.0, 1, False),
    ]
    for label, passes, d_in, tau_mi, hold, chg in ablation_specs:
        p, c, rr = simulate_guarded_adaptive(
            d_in,
            tau_ent_up=uq_cfg["tau_ent_up"],
            tau_ent_down=uq_cfg["tau_ent_down"],
            tau_mi_up=tau_mi,
            hold_steps=hold,
            allowed_rates=uq_cfg["allowed_rates"],
            escalate_on_class_change=chg,
            sensitive_classes=None,
        )
        add_row(label, "guarded_uq_ablation", passes, p, c, rr)

    # Separate comparison: Rate-Aware + UQ (on vs off MC-Dropout)
    for label, passes, tau_mi in [
        ("GuardedRA (rate-aware + MC-Dropout)", 11, ra_cfg["tau_mi_up"]),
        ("GuardedRA (rate-aware, no MC-Dropout)", 1, 999.0),
    ]:
        p, c, rr = simulate_guarded_adaptive(
            test_data,
            tau_ent_up=ra_cfg["tau_ent_up"],
            tau_ent_down=ra_cfg["tau_ent_down"],
            tau_mi_up=tau_mi,
            hold_steps=ra_cfg["hold_steps"],
            allowed_rates=ra_cfg["allowed_rates"],
            escalate_on_class_change=True,
            sensitive_classes=sens,
        )
        add_row(label, "guarded_ra_comparison", passes, p, c, rr)

    return rows


def main() -> None:
    torch.set_num_threads(1)
    env = get_host_environment()

    with open(RESULTS_DIR / "rate_metrics.json", "r", encoding="utf-8") as f:
        rm = json.load(f)
    with open(RESULTS_DIR / "policy_metrics.json", "r", encoding="utf-8") as f:
        pm = json.load(f)
    cache = np.load(RESULTS_DIR / "val_test_cache.npz")

    # Load trained multi-rate model for real single-window CPU benchmarking
    model = SmartwatchConvLSTM(num_classes=len(CLASS_NAMES))
    state = torch.load(RESULTS_DIR / "model_multi_rate.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    footprint = compute_analytical_footprint(model, mc_passes=10)

    # Prepare 100 real 2-second windows from unseen test participant sbj_22
    mean, std = compute_train_norm_stats(TRAIN_SUBJECTS)
    xyz_22, _ = load_subject_right_wrist(22)
    raw_windows = [xyz_22[s * 50 : (s + 2) * 50].copy() for s in range(0, min(500, len(xyz_22) // 50 - 2), 5)]
    temp_25 = float(rm["models"]["multi_rate"]["temperatures"]["25.0"])

    latency = benchmark_single_window_cpu(
        model=model,
        raw_windows=raw_windows,
        mean=mean,
        std=std,
        temp_25=temp_25,
        mc_passes=10,
        warmup=40,
        repeats=250,
    )

    ablations = {}
    for mode in ("multi_rate", "high_rate_only"):
        val_d = load_split_predictions(cache, rm, mode, "val")
        test_d = load_split_predictions(cache, rm, mode, "test")
        ablations[mode] = run_exploratory_ablations(val_d, test_d, pm, mode)

    payload = {
        "analysis_type": "exploratory_post_hoc_ablation_and_host_cpu_latency",
        "host_environment": env,
        "hardware_independent_footprint": footprint,
        "single_window_cpu_latency": latency,
        "exploratory_ablations": ablations,
    }

    out_path = RESULTS_DIR / "ablation_and_latency.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # Clean terminal printout
    print("=== HOST ENVIRONMENT & HARDWARE-INDEPENDENT FOOTPRINT ===")
    print(f"CPU: {env['cpu']} ({env['machine']}) | OS: {env['os']} | Python {env['python']} | PyTorch {env['torch']} | threads={env['num_cpu_threads']}")
    print(
        f"Model: {footprint['parameters']:,} params | FP32={footprint['weights_fp32_kb']} KB "
        f"| INT8(theoretical)={footprint['weights_int8_theoretical_kb']} KB "
        f"| 1-pass={footprint['macs_1pass']:,} MACs | 11-pass(MC10)={footprint['macs_11pass_mc10']:,} MACs (11.0x)"
    )

    print("\n=== SINGLE-WINDOW, SINGLE-THREAD HOST CPU LATENCY (N=250 real sbj_22 windows) ===")
    print(f"{'Method':20s} | {'Med(ms)':>7} | {'P95(ms)':>7} | {'Model+Ctrl(ms)':>14} | {'Compute vs 25Hz':>15} | {'PyAlloc(KB)':>11}")
    for m_key in ("fixed_50hz", "fixed_25hz", "adaptive_mc_off", "adaptive_mc_on"):
        r = latency[m_key]
        print(
            f"{m_key:20s} | {r['median_ms']:7.3f} | {r['p95_ms']:7.3f} | "
            f"{r['model_plus_ctrl_median_ms']:14.3f} | {r['rel_compute_vs_fixed25']:14.2f}x | {r['python_peak_alloc_kb']:11.1f}"
        )

    for mode in ("multi_rate", "high_rate_only"):
        print(f"\n=== EXPLORATORY COMPONENT ABLATION ({mode.upper()}, 4 unseen participants sbj_20..23) ===")
        print(f"{'Variant':38s} | {'Pass':>4} | {'F1':>6} | {'Hz':>5} | {'Sw/m':>4} | {'TrAcc':>5} | {'sbj20':>5} {'sbj21':>5} {'sbj22':>5} {'sbj23':>5}")
        for row in ablations[mode]:
            s = row["per_subject_f1"]
            print(
                f"{row['name']:38s} | {row['forward_passes_per_window']:4d} | {row['macro_f1']:6.4f} | "
                f"{row['avg_hz']:5.2f} | {row['switches_per_min']:4.1f} | {row['transition_acc']:5.3f} | "
                f"{s['sbj_20']:5.3f} {s['sbj_21']:5.3f} {s['sbj_22']:5.3f} {s['sbj_23']:5.3f}"
            )

    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
