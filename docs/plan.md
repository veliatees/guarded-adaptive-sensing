# Pre-Registered Study Plan: Guarded Adaptive Sensing on WEAR

**Dataset:** WEAR (`https://ubi29.informatik.uni-siegen.de/wear_dataset/raw/inertial/50hz/`), right-wrist 3-axis accelerometer (`right_arm_acc_x/y/z`, 50 Hz, 19 classes: 18 outdoor workout exercises + `null`).

## Fixed Subject-Disjoint Split (Zero Leakage)
- **Train (16 subjects):** `sbj_0` – `sbj_15`
- **Validation (3 subjects):** `sbj_16` – `sbj_18` (threshold tuning, temperature scaling, policy selection ONLY)
- **Test (5 unseen subjects):** `sbj_19` – `sbj_23` (locked; evaluated once after validation choices are frozen)

## Fixed Sampling Rates Simulated
- `50.0 Hz` (stride 1, 100% sensor budget)
- `25.0 Hz` (stride 2, 50% sensor budget)
- `12.5 Hz` (stride 4, 25% sensor budget)
- `6.25 Hz` (stride 8, 12.5% sensor budget)

Decimation uses an anti-aliasing Butterworth low-pass filter (`0.45 * target_hz`) before striding, then linear interpolation back to the 100-sample (2.0 s) window grid so no high-frequency information is invented.

## Hypotheses (Written Before Training)
- **H1 (Rate Degradation):** Macro-F1 drops significantly from `50 Hz` to `6.25 Hz`, with fast high-frequency exercises (jogging variants, burpees) degrading much more than slow/static classes (`null`, stretching).
- **H2 (Low-Rate Overconfidence):** At `6.25 Hz`, standard softmax confidence becomes poorly calibrated (higher ECE and overconfident wrong predictions), limiting naive entropy-only escalation.
- **H3 (Guarded Adaptive Policy):** Combining temperature calibration with a guarded hysteresis/escalation rule achieves a better Macro-F1 vs. sensor-budget trade-off on unseen test subjects than fixed low-rate sensing and naive unguarded entropy switching.
