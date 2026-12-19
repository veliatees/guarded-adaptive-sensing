# Guarded Adaptive Sensing on Smartwatch Accelerometer Data (WEAR)

An empirical study of sampling-rate degradation, low-rate confidence calibration, and offline closed-loop rate switching for wrist-worn human activity recognition on the [WEAR dataset](https://ubi29.informatik.uni-siegen.de/wear_dataset/raw/inertial/50hz/) (Bock et al., IMWUT 2024: 22 unique participants across 24 recordings, 19 outdoor workout classes including `null`, right-wrist 3-axis accelerometer at 50 Hz).

## Motivation & Related Context

Running a smartwatch accelerometer continuously at 50 Hz drains battery during calm periods, while lowering the sampling rate too far degrades fast movements and makes standard neural classifiers overconfident when they fail. Recent multirate HAR work from the University of Siegen (Chandankar et al., iWOAR 2026, *ContinuousConvLSTM*) demonstrated that a single checkpoint can operate across 6–50 Hz and quantified oracle per-activity upper bounds, noting online rate-selection policies and on-device energy evaluation as next steps.

This repository focuses on the closed-loop controller side: **how reliably can a classifier decide its own next sampling rate online without an oracle, especially when confidence becomes miscalibrated at low frequencies?**

Three hypotheses are tested on a strictly participant-disjoint split across all 22 unique WEAR participants ([docs/plan.md](docs/plan.md)):

1. **H1 (Rate Degradation):** Macro-F1 drops from 50 Hz to 6.25 Hz, with fast cardio exercises (jogging variants, burpees) degrading much more sharply than slow/static classes (`null`, stretching).
2. **H2 (Low-Rate Overconfidence):** At 6.25 Hz, raw softmax calibration error increases sharply, breaking naive uncalibrated entropy switching.
3. **H3 (Guarded Adaptive Policy):** Combining validation-only temperature calibration with a guarded hysteresis and escalation rule achieves a better Macro-F1 vs. sensor-budget trade-off on unseen participants than fixed low-rate sensing, naive unguarded entropy switching, and rate-matched random controls.

## Experimental Protocol

- **Strictly Participant-Disjoint Split (22 Unique Participants, Zero Leakage):** Per Bock et al. (IMWUT 2024, Supplementary Table 3), `sbj_18` and `sbj_19` are summer re-recordings of training participants `sbj_0` and `sbj_14`. Both repeated sessions are excluded from validation and test sets:
  - **Train (15 unique participants):** `sbj_0`–`sbj_14` (`45,306` windows)
  - **Validation (3 unique participants):** `sbj_15`–`sbj_17` (`9,201` windows — temperature scaling, threshold tuning, and sensitive-class selection only)
  - **Locked Test (4 unseen participants):** `sbj_20`–`sbj_23` (`9,201` windows — the four official unseen WEAR test participants)
- **Single Smartwatch Input:** Right-wrist 3-axis accelerometer (`right_arm_acc_x/y/z`), 2.0-second windows with 1.0-second step (`(3, 100)` tensors).
- **Causal Anti-Aliased Downsampling (`50, 25, 12.5, 6.25 Hz`):** Strictly causal 4th-order Butterworth IIR low-pass filter (`scipy.signal.sosfilt` at `0.45 * target_hz`, past samples only), integer striding (`1/2/4/8`), and linear interpolation back onto the 100-sample grid.
- **Compact Model:** 1D Conv-LSTM (`SmartwatchConvLSTM`, `45,523` parameters, ~180 KB float32) trained in two variants:
  - `high_rate_only`: standard model trained only on 50 Hz windows.
  - `multi_rate`: single model trained with balanced 25% sampling across all four rates.
- **Offline Closed-Loop Simulation:** Evaluated one unseen participant at a time. At second `t`, the controller observes only the window captured at active rate `r_t`, outputs `y_hat_t`, and chooses `r_{t+1}` for the next second without lookahead.

## Results (Locked Test: 4 Official Unseen Participants `sbj_20`–`sbj_23`, 9,201 Windows)

### 1. Sampling-Rate Degradation & Calibration (H1 & H2)

![Rate degradation and calibration](results/fig1_rate_degradation_and_calibration.png)

| Rate (Budget) | 50 Hz-Only Macro-F1 | 50 Hz-Only ECE (Raw -> Cal) | Multi-Rate Macro-F1 | Multi-Rate ECE (Raw -> Cal) |
| :--- | :---: | :---: | :---: | :---: |
| `50.0 Hz` (100%) | `0.6662` | `0.0448 -> 0.0459` | `0.6561` | `0.0450 -> 0.0441` |
| `25.0 Hz` (50%) | `0.6597` | `0.0460 -> 0.0389` | `0.6543` | `0.0440 -> 0.0436` |
| `12.5 Hz` (25%) | `0.6053` | `0.0552 -> 0.0415` | `0.6438` | `0.0416 -> 0.0412` |
| `6.25 Hz` (12.5%) | `0.4649` | `0.1322 -> 0.0484` | `0.6009` | `0.0446 -> 0.0307` |

Key findings:
- **25 Hz preserves nearly full Macro-F1:** Halving sampling rate keeps Macro-F1 within `0.0065` on `high_rate_only` (`0.6662 -> 0.6597`) and within `0.0018` on `multi_rate` (`0.6561 -> 0.6543`).
- **Fast cardio drives the low-rate collapse (H1):** On `high_rate_only`, fast cardio classes (5 jogging variants + burpees) drop `46.6` Macro-F1 points from `50 Hz` (`0.8071`) to `6.25 Hz` (`0.3414`), while slow/static classes (`null` + stretching) drop `5.4` points (`0.5903 -> 0.5361`). Balanced multi-rate training cuts the fast-cardio drop nearly sevenfold (`0.7793 -> 0.7098`, `-7.0` points) and lifts overall `6.25 Hz` Macro-F1 by `+13.6` points (`0.4649 -> 0.6009`).
- **Low-rate calibration breaks without scaling (H2):** Raw ECE on `high_rate_only` nearly triples at `6.25 Hz` (`0.0448 -> 0.1322`). Validation-only temperature scaling (`T = 1.28`) lowers test ECE `2.7x` to `0.0484`.

### 2. Offline Closed-Loop Adaptive Sensing Policies (H3)

![Pareto budget vs Macro-F1](results/fig2_pareto_budget_vs_f1.png)

| Model | Policy (Val-Tuned) | Avg Rate (Budget) | Locked Test Macro-F1 | Test Accuracy | Rate-Matched Random F1 | 95% Block-Bootstrap Diff vs Random | Switches / min |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `high_rate_only` | Fixed `12.5 Hz` | `12.50 Hz` (25.0%) | `0.6053` | `0.5968` | — | — | `0.0` |
| `high_rate_only` | Unguarded raw entropy | `16.99 Hz` (34.0%) | `0.5211` | `0.5372` | `0.5228` | `+0.0013 [-0.0087, +0.0128]` | `11.3` |
| `high_rate_only` | Guarded UQ-only (`<=25 Hz`) | `18.19 Hz` (36.4%) | `0.6416` | `0.6281` | `0.6063` | **`+0.0338 [+0.0275, +0.0408]`** | `11.1` |
| `high_rate_only` | Guarded rate-aware + UQ | `23.33 Hz` (46.7%) | `0.6602` | `0.6450` | `0.6467` | **`+0.0124 [+0.0090, +0.0153]`** | `0.9` |
| `multi_rate` | Fixed `12.5 Hz` | `12.50 Hz` (25.0%) | `0.6438` | `0.6297` | — | — | `0.0` |
| `multi_rate` | Unguarded raw entropy | `16.73 Hz` (33.5%) | `0.6209` | `0.6085` | `0.6145` | `+0.0029 [-0.0030, +0.0085]` | `9.4` |
| `multi_rate` | Guarded UQ-only (`<=25 Hz`) | `18.39 Hz` (36.8%) | `0.6505` | `0.6404` | `0.6392` | **`+0.0098 [+0.0046, +0.0140]`** | `10.2` |
| `multi_rate` | Guarded UQ-only (low-switch) | `20.47 Hz` (40.9%) | `0.6538` | `0.6438` | `0.6445` | **`+0.0091 [+0.0049, +0.0126]`** | `4.7` |
| `multi_rate` | Guarded rate-aware + UQ | `21.14 Hz` (42.3%) | `0.6535` | `0.6435` | `0.6457` | **`+0.0076 [+0.0040, +0.0111]`** | `3.6` |

Key findings:
- **Naive unguarded entropy fails:** Across both models, uncalibrated raw-entropy switching stays well below fixed sampling rates and fails to outperform rate-matched random controls (scoring `-3.0` Macro-F1 points below random at `38.0 Hz` on `high_rate_only`).
- **Guarded switching beats both unguarded switching and chance:** On `multi_rate`, pure guarded uncertainty switching (`<= 25 Hz`, chosen on validation) achieves **`0.6505` Macro-F1 at `18.4 Hz` (`36.8%` budget)** and **`0.6538` Macro-F1 at `20.5 Hz` (`40.9%` budget, `4.7` switches/min)** — matching fixed `25 Hz` (`0.6543`) and staying within `0.23` points of full `50 Hz` (`0.6561`) while cutting 50 Hz sensor samples by ~59%.
- **Even larger gain on a standard 50 Hz-only model:** At `18.2 Hz` (`36.4%` budget), guarded switching reaches `0.6416` Macro-F1 (`+12.0` points above unguarded entropy at similar budget and `+3.4` points above rate-matched random, 95% CI `[+0.0275, +0.0408]`).

### 3. Live Unseen Participant Trace (`sbj_22`)

![Live trace on unseen participant 22](results/fig3_live_timeline_sbj22.png)

During hamstring stretching (`490s–547s`) and lumbar rotation (`670s–755s`), calibrated entropy remains low and the watch steps down to `6.25 Hz` (`95%` and `98%` accuracy). When explosive burpees start (`560s–647s`), the watch locks onto `25 Hz` for the entire set.

### 4. Interactive 3D Workout Replay & Failure Explorer (`demo/index.html`)

Open [`demo/index.html`](demo/index.html) locally in any browser (single self-contained file, no server needed) to inspect strictly unseen test participants (`sbj_22` and `sbj_20`) with full native 50 Hz raw right-wrist data and causally filtered samples alongside the multi-rate controller. Two side-by-side figures visualize the WEAR majority label (left) and live model prediction (right, green on match and red on mismatch), paired with the exact 2-second input window, calibrated entropy, top-3 probabilities, and clickable mismatch jumping.

## Limitations

- **Offline simulation & sensor budget proxy:** Sampling rate (Hz) is a hardware-agnostic proxy for sensing cost. Real smartwatch energy savings also depend on MCU wakeup cost, inference + MC-Dropout compute overhead, and accelerometer ODR switching latency.
- **Simulated downsampling:** Lower-rate windows are generated offline from 50 Hz recordings via causal Butterworth filtering and integer striding, without native hardware clock jitter or on-device quantization.
- **Single-wrist blind spots & `null` transitions:** Leg-dominant exercises with minimal wrist motion (e.g., `stretching (lunging)`) are often confused with `null`, and heterogeneous `null` breaks keep entropy elevated between sets.
- **Single seed:** Results use right-wrist accelerometer data with a fixed random seed (`42`); multi-seed training variance and wrist-swap generalization remain future work.

## Reproduce

```bash
pip install -r requirements.txt

# 1. Download all WEAR inertial CSVs (right-wrist cache ~35 MB total)
python3 src/data.py --all

# 2. Train both models (50 Hz-only & balanced multi-rate) on the 22-participant split
python3 src/train_eval.py

# 3. Run offline closed-loop adaptive sensing policies, random controls, and block bootstraps
python3 src/policies.py

# 4. Regenerate all three figures in results/
python3 src/plots.py

# 5. Re-embed unseen test participants (sbj_22 & sbj_20) into demo/index.html
PYTHONPATH=src python3 src/export_demo_data.py
```

## Project Structure

```text
guarded-adaptive-sensing/
├── docs/plan.md              # Participant-disjoint 22-subject split & hypotheses
├── demo/
│   └── index.html            # Single-file 3D replay & failure explorer (unseen sbj_22 & sbj_20)
├── src/
│   ├── data.py               # WEAR downloader, causal Butterworth decimation (sosfilt), windowing
│   ├── model.py              # Compact SmartwatchConvLSTM (45.5k params) + MC Dropout helper
│   ├── train_eval.py         # 2-model training, val temperature scaling, test cache export
│   ├── policies.py           # Offline closed-loop simulator, random controls, block bootstrap
│   ├── plots.py              # Publication-ready Matplotlib figures
│   └── export_demo_data.py   # Exports exact 50 Hz & filtered unseen traces into demo/index.html
├── results/
│   ├── rate_metrics.json     # Locked test rate degradation & calibration metrics
│   ├── policy_metrics.json   # Locked test policy Pareto curves & bootstrap CIs
│   └── fig1..fig3_*.png      # Figures embedded above
└── requirements.txt
```
