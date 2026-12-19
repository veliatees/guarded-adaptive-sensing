# Study Plan: Guarded Adaptive Sensing on WEAR

**Dataset:** WEAR (Bock et al., IMWUT 2024; `https://ubi29.informatik.uni-siegen.de/wear_dataset/raw/inertial/50hz/`), right-wrist 3-axis accelerometer (`right_arm_acc_x/y/z`, 50 Hz, 19 classes: 18 outdoor workout exercises + `null`).

## Strictly Participant-Disjoint Split (22 Unique Participants, Zero Leakage)
The WEAR inertial archive contains 24 recordings from 22 unique participants; per Bock et al. (2024, Supplementary Table 3), `sbj_18` and `sbj_19` are summer re-recordings of `sbj_0` and `sbj_14`. Both repeated recordings are excluded from validation and test sets so no participant appears across splits:

- **Train (15 unique participants):** `sbj_0` – `sbj_14`
- **Validation (3 unique participants):** `sbj_15` – `sbj_17` (temperature scaling, policy threshold tuning, and sensitive-class selection ONLY)
- **Test (4 unseen participants):** `sbj_20` – `sbj_23` (the four official unseen WEAR test participants; locked and evaluated once after validation choices are frozen)
- **Excluded repeated sessions:** `sbj_18` (`= sbj_0`) and `sbj_19` (`= sbj_14`)

## Fixed Sampling Rates Simulated
- `50.0 Hz` (stride 1, 100% sensor budget)
- `25.0 Hz` (stride 2, 50% sensor budget)
- `12.5 Hz` (stride 4, 25% sensor budget)
- `6.25 Hz` (stride 8, 12.5% sensor budget)

Decimation uses a strictly causal 4th-order Butterworth IIR low-pass filter (`sosfilt` at `0.45 * target_hz`, past samples only) before integer striding, then linear interpolation back onto the 100-sample (2.0 s) window grid.

## Hypotheses
- **H1 (Rate Degradation):** Macro-F1 drops from `50 Hz` to `6.25 Hz`, with fast high-frequency exercises (jogging variants, burpees) degrading much more sharply than slow/static classes (`null`, stretching).
- **H2 (Low-Rate Overconfidence):** At `6.25 Hz`, raw softmax confidence becomes poorly calibrated (higher ECE and overconfident wrong predictions), breaking naive uncalibrated entropy switching.
- **H3 (Guarded Adaptive Policy):** Combining validation-only temperature calibration with a guarded hysteresis/escalation rule achieves a better Macro-F1 vs. sensor-budget trade-off in an offline closed-loop simulation on unseen participants than fixed low-rate sensing, naive unguarded entropy switching, and rate-matched random controls.
