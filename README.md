# Guarded Adaptive Sensing on Smartwatch Accelerometer Data (WEAR)

An empirical study of sampling-rate degradation, low-rate confidence calibration, and strictly causal online rate switching for wrist-worn human activity recognition on the [WEAR dataset](https://ubi29.informatik.uni-siegen.de/wear_dataset/raw/inertial/50hz/) (24 subjects, 19 outdoor workout classes including `null`, right-wrist 3-axis accelerometer at 50 Hz).

## Motivation

Running a smartwatch accelerometer continuously at 50 Hz drains battery even when the user is resting or doing slow movements. Lowering the sampling rate saves sensor budget, but it also introduces two failure modes: fast movements lose high-frequency signal, and standard neural classifiers often stay overconfident when they fail at low rates.

This repository tests three pre-registered hypotheses ([docs/plan.md](docs/plan.md)) on a fixed subject-disjoint split (`16` train / `3` validation / `5` locked unseen test subjects):

1. **H1 (Rate Degradation):** Macro-F1 drops from 50 Hz to 6.25 Hz, with fast cardio exercises (jogging variants, burpees) degrading much more sharply than slow/static classes (`null`, stretching).
2. **H2 (Low-Rate Overconfidence):** At 6.25 Hz, raw softmax calibration error increases sharply, which breaks naive entropy-only rate switching.
3. **H3 (Guarded Adaptive Policy):** Combining validation-only temperature scaling, MC-Dropout mutual information, class-change escalation, and step-down hysteresis achieves a better accuracy-vs-budget trade-off on unseen subjects than fixed low-rate sensing, naive unguarded entropy switching, and rate-matched random controls.

## Experimental Protocol

- **Single Smartwatch Input:** Right-wrist 3-axis accelerometer (`right_arm_acc_x/y/z`), 2.0-second sliding windows with 1.0-second step (`(3, 100)` tensors).
- **Honest Downsampling (`50, 25, 12.5, 6.25 Hz`):** 4th-order Butterworth anti-aliasing filter at `0.45 * target_hz`, integer decimation (`stride 1/2/4/8`), and linear interpolation back onto the 100-sample input grid.
- **Zero Subject Leakage:** Train `sbj_0`–`sbj_15` (`47,908` windows), Validation `sbj_16`–`sbj_18` (`8,839` windows), Locked Test `sbj_19`–`sbj_23` (`12,555` windows). Channel normalization stats, temperature scalars, policy thresholds, and rate-sensitive class sets are fit strictly on train/validation data.
- **Compact Model:** 1D Conv-LSTM (`SmartwatchConvLSTM`, `45,523` parameters, ~180 KB float32) trained in two variants:
  - `high_rate_only`: standard model trained only on 50 Hz windows.
  - `multi_rate`: single model trained on balanced 25% samples from each of the 4 rates.
- **Strictly Causal Runtime Simulation:** Processed one unseen subject at a time. At second `t`, the controller observes only the window captured at the active rate `r_t`, predicts `y_hat_t`, and decides `r_{t+1}` for the next second without lookahead.

## Results (Locked Test: 5 Unseen Subjects, 12,555 Windows)

### 1. Sampling-Rate Degradation & Calibration (H1 & H2)

![Rate degradation and calibration](results/fig1_rate_degradation_and_calibration.png)

| Rate (Budget) | 50 Hz-Only F1 | 50 Hz-Only ECE (Raw -> Cal) | Multi-Rate F1 | Multi-Rate ECE (Raw -> Cal) |
| :--- | :---: | :---: | :---: | :---: |
| `50.0 Hz` (100%) | `0.6273` | `0.0560 -> 0.0549` | `0.6255` | `0.0490 -> 0.0533` |
| `25.0 Hz` (50%) | `0.6225` | `0.0611 -> 0.0552` | `0.6229` | `0.0477 -> 0.0512` |
| `12.5 Hz` (25%) | `0.5846` | `0.0788 -> 0.0667` | `0.6121` | `0.0576 -> 0.0539` |
| `6.25 Hz` (12.5%) | `0.4520` | `0.1259 -> 0.0491` | `0.5781` | `0.0689 -> 0.0429` |

Key findings:
- **25 Hz is nearly lossless:** Cutting sampling rate in half keeps Macro-F1 within `0.005` on both models (`0.6273 -> 0.6225` and `0.6255 -> 0.6229`).
- **Fast cardio drives the collapse (H1):** On `high_rate_only`, fast cardio classes (5 jogging variants + burpees) drop `40.2` F1 points from `50 Hz` (`0.7639`) to `6.25 Hz` (`0.3624`), while slow/static classes (`null` + stretching) drop only `4.5` points (`0.5516 -> 0.5068`). Balanced multi-rate training cuts the fast-cardio drop nearly sixfold (`0.7408 -> 0.6719`, `-6.9` points) and lifts overall `6.25 Hz` Macro-F1 by `+12.6` points (`0.4520 -> 0.5781`).
- **Low-rate calibration breaks without scaling (H2):** Raw ECE on `high_rate_only` more than doubles at `6.25 Hz` (`0.0560 -> 0.1259`). Validation-only temperature scaling (`T = 1.264`) cuts test ECE by `2.6x` to `0.0491` and lowers overconfident errors (`conf >= 0.80`) from `7.2%` to `1.4%`.

### 2. Online Adaptive Sensing Policies (H3)

![Pareto budget vs F1](results/fig2_pareto_budget_vs_f1.png)

| Model | Policy (Val-Tuned) | Avg Rate (Budget) | Locked Test F1 | Rate-Matched Random F1 | 95% Block-Bootstrap Diff vs Random | Switches / min |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `high_rate_only` | Fixed `12.5 Hz` | `12.50 Hz` (25.0%) | `0.5846` | — | — | `0.0` |
| `high_rate_only` | Unguarded raw entropy | `18.27 Hz` (36.5%) | `0.5201` | `0.5092` | `+0.0084 [-0.0004, +0.0187]` | `12.8` |
| `high_rate_only` | Guarded UQ-only (`<=25 Hz`) | `17.94 Hz` (35.9%) | `0.6073` | `0.5755` | **`+0.0310 [+0.0233, +0.0384]`** | `11.4` |
| `high_rate_only` | Guarded rate-aware + UQ | `22.76 Hz` (45.5%) | `0.6227` | `0.6076` | **`+0.0153 [+0.0121, +0.0188]`** | `2.5` |
| `multi_rate` | Fixed `12.5 Hz` | `12.50 Hz` (25.0%) | `0.6121` | — | — | `0.0` |
| `multi_rate` | Unguarded raw entropy | `16.97 Hz` (33.9%) | `0.5948` | `0.5901` | `+0.0053 [-0.0002, +0.0107]` | `9.8` |
| `multi_rate` | Guarded UQ-only (`<=25 Hz`) | `18.89 Hz` (37.8%) | `0.6207` | `0.6104` | **`+0.0108 [+0.0070, +0.0148]`** | `11.1` |
| `multi_rate` | Guarded rate-aware + UQ | `18.53 Hz` (37.1%) | `0.6209` | `0.6096` | **`+0.0119 [+0.0074, +0.0159]`** | `10.9` |
| `multi_rate` | Guarded UQ-only (low-switch) | `22.33 Hz` (44.7%) | `0.6230` | `0.6179` | **`+0.0054 [+0.0029, +0.0082]`** | `2.5` |

Key findings:
- **Naive unguarded entropy fails:** On both models, raw uncalibrated entropy switching sits well below fixed sampling rates and fails to beat rate-matched random controls reliably (even scoring `-2.2` points below random at `39.4 Hz` on `high_rate_only`).
- **Guarded switching beats both unguarded policies and chance:** Pairing multi-rate training with guarded switching (`<= 25 Hz`, chosen on validation because `25 Hz` already matches `50 Hz`) reaches **`0.6209` Macro-F1 at `18.5 Hz` (`37.1%` of the 50 Hz sensor budget)** — within `0.46` points of full `50 Hz` (`0.6255`), `+0.89` points above fixed `12.5 Hz` (95% CI `[+0.0044, +0.0137]`), and `+1.19` points above its exact rate-matched random control (`[+0.0074, +0.0159]`).
- **Switching rate trade-off:** Lower-budget operating points (`~18.5 Hz`) switch rate around `11 times/min`, while a slightly more conservative threshold (`22.3 Hz`, `44.7%` budget) matches fixed `25 Hz` (`0.6230`) at only `2.5 switches/min`.

### 3. Live Unseen Subject Trace (`sbj_19`)

![Live trace on unseen subject 19](results/fig3_live_timeline_sbj19.png)

During steady lumbar stretching (`680s–707s`), calibrated entropy stays low and the watch steps down to `6.25 Hz` while classifying accurately. During the irregular `null` rest period (`707s–781s`), entropy fluctuates and keeps the watch alert. When burpees start (`781s–827s`), the watch locks onto `25 Hz` for the entire set.

## Limitations

- **Sensor budget proxy:** Average sampling rate (Hz) is used as a hardware-agnostic proxy for sensing cost. Real smartwatch power savings also depend on MCU wakeup overhead, BLE/flash writes, and accelerometer ODR transition latency.
- **Simulated downsampling:** Lower sampling rates are generated offline from the 50 Hz recordings via Butterworth anti-aliasing and striding, without hardware clock jitter or on-device quantization.
- **Noisy `null` intervals:** Because `null` combines walking, resting, and transitions between exercises, calibrated entropy stays elevated during breaks and prevents the controller from staying at `6.25 Hz` throughout all rest periods.
- **Single wrist, single seed:** Results use right-wrist accelerometer data only with a fixed random seed (`42`); multi-seed training variance and wrist-swap generalization remain future work.

## Reproduce

```bash
pip install -r requirements.txt

# 1. Download all 24 WEAR subjects (right-wrist cache ~35 MB total)
python3 src/data.py --all

# 2. Train both models (50 Hz-only & balanced multi-rate) and fit val temperatures
python3 src/train_eval.py

# 3. Run causal adaptive sensing policies, random controls, and block bootstraps
python3 src/policies.py

# 4. Regenerate all three figures in results/
python3 src/plots.py
```

## Project Structure

```text
guarded-adaptive-sensing/
├── docs/plan.md              # Pre-registered splits and hypotheses
├── src/
│   ├── data.py               # WEAR downloader, honest anti-aliased decimation, windowing
│   ├── model.py              # Compact SmartwatchConvLSTM (45.5k params) + MC Dropout helper
│   ├── train_eval.py         # 2-model training, val temperature scaling, test cache export
│   ├── policies.py           # Causal 1s runtime simulator, random controls, block bootstrap
│   └── plots.py              # Publication-ready Matplotlib figures
├── results/
│   ├── rate_metrics.json     # Locked test rate degradation & calibration metrics
│   ├── policy_metrics.json   # Locked test policy Pareto curves & bootstrap CIs
│   └── fig1..fig3_*.png      # Figures embedded above
└── requirements.txt
```
