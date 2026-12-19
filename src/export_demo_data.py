"""Export exact 50 Hz raw & causally filtered streams for strictly unseen test participants into demo/index.html.

Embeds `window.WEAR_DEMO_DATA` inline between <!-- WEAR_DATA_START --> and <!-- WEAR_DATA_END -->
matching the float32 `acc50_b64` + `filtered_x_b64` schema used by the 3D replay UI.

Uses ONLY strictly unseen WEAR test participants (`sbj_22` and `sbj_20`; repeated recordings
`sbj_18` and `sbj_19` are excluded per Bock et al., IMWUT 2024, Table 3).
"""
from __future__ import annotations

import base64
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

from data import CLASS_NAMES, ORIG_HZ, load_subject_right_wrist, make_windows
from policies import (
    learn_val_sensitive_classes,
    load_split_predictions,
    simulate_guarded_adaptive,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
DEMO_DIR = PROJECT_ROOT / "demo"
DEMO_DIR.mkdir(parents=True, exist_ok=True)

RATE_TO_IDX = {6.25: 0, 12.5: 1, 25.0: 2, 50.0: 3}
EXPORT_SUBJECTS = [22, 20]  # Both strictly unseen official WEAR test participants!


def causal_filtered_decimated_x(x_sig: np.ndarray, target_hz: float, orig_hz: float = ORIG_HZ) -> np.ndarray:
    """Strictly causal 4th-order Butterworth low-pass (sosfilt) + stride decimation on X axis."""
    stride = int(round(orig_hz / target_hz))
    nyq = 0.5 * orig_hz
    sos = butter(N=4, Wn=(0.45 * target_hz) / nyq, btype="low", output="sos")
    zi = sosfilt_zi(sos) * float(x_sig[0])
    filt, _ = sosfilt(sos, x_sig.astype(np.float64), zi=zi)
    return filt[::stride].astype("<f4")


def find_highlights(y: np.ndarray, pred: np.ndarray, rate: np.ndarray) -> List[Dict[str, object]]:
    """Find real interesting moments (calm low-rate save, fast 25 Hz lock, clear mismatches)."""
    highlights: List[Dict[str, object]] = []
    n = len(y)

    best_calm = None
    i = 0
    while i < n:
        j = i + 1
        while j < n and y[j] == y[i]:
            j += 1
        dur = j - i
        cname = CLASS_NAMES[int(y[i])]
        if dur >= 20 and ("stretching" in cname or cname in ("push-ups", "bench-dips")):
            avg_r = float(rate[i:j].mean())
            acc = float((pred[i:j] == y[i:j]).mean())
            if avg_r <= 12.5 and acc >= 0.80:
                cand = (avg_r, -acc, i + 4, cname, dur)
                if best_calm is None or cand < best_calm:
                    best_calm = cand
        i = j
    if best_calm is not None:
        highlights.append({
            "label": f"Low-Rate Save ({best_calm[3]}, {best_calm[0]:.1f} Hz)",
            "t": int(best_calm[2]),
            "kind": "save",
        })

    best_fast = None
    i = 0
    while i < n:
        j = i + 1
        while j < n and y[j] == y[i]:
            j += 1
        dur = j - i
        cname = CLASS_NAMES[int(y[i])]
        if dur >= 25 and ("burpees" in cname or "jogging" in cname):
            avg_r = float(rate[i:j].mean())
            acc = float((pred[i:j] == y[i:j]).mean())
            if avg_r >= 22.0 and acc >= 0.65:
                start_t = i + 4
                while start_t < j - 5 and pred[start_t] != y[start_t]:
                    start_t += 1
                cand = (-acc, -avg_r, start_t, cname, dur)
                if best_fast is None or cand < best_fast:
                    best_fast = cand
        i = j
    if best_fast is not None:
        highlights.append({
            "label": f"High-Rate Lock ({best_fast[3]}, {-best_fast[1]:.1f} Hz)",
            "t": int(best_fast[2]),
            "kind": "fast",
        })

    fail_runs = []
    i = 0
    while i < n:
        if y[i] != 0 and pred[i] != y[i]:
            j = i + 1
            while j < n and y[j] == y[i] and pred[j] != y[j]:
                j += 1
            if j - i >= 12:
                dom_pred = int(Counter(pred[i:j].tolist()).most_common(1)[0][0])
                fail_runs.append((j - i, i + 2, CLASS_NAMES[int(y[i])], CLASS_NAMES[dom_pred]))
            i = j
        else:
            i += 1
    fail_runs.sort(reverse=True)
    used_true = set()
    for dur, start_t, t_name, p_name in fail_runs:
        if t_name in used_true:
            continue
        used_true.add(t_name)
        highlights.append({
            "label": f"Mismatch: {t_name} -> {p_name}",
            "t": int(start_t),
            "kind": "mismatch",
        })
        if len(used_true) >= 2:
            break

    return highlights


def main() -> None:
    with open(RESULTS_DIR / "rate_metrics.json", "r", encoding="utf-8") as f:
        rm = json.load(f)
    with open(RESULTS_DIR / "policy_metrics.json", "r", encoding="utf-8") as f:
        pm = json.load(f)
    cache = np.load(RESULTS_DIR / "val_test_cache.npz")

    val_data = load_split_predictions(cache, rm, "multi_rate", "val")
    test_data = load_split_predictions(cache, rm, "multi_rate", "test")

    cfg = pm["models"]["multi_rate"]["guarded_rate_aware"]["config"]
    sens = set(learn_val_sensitive_classes(val_data, ref_rate=25.0, drop_thresh=0.06))

    tp, tc, tr = simulate_guarded_adaptive(
        test_data,
        tau_ent_up=cfg["tau_ent_up"],
        tau_ent_down=cfg["tau_ent_down"],
        tau_mi_up=cfg["tau_mi_up"],
        hold_steps=cfg["hold_steps"],
        allowed_rates=cfg["allowed_rates"],
        escalate_on_class_change=True,
        sensitive_classes=sens,
    )

    subjects_payload: Dict[str, object] = {}
    for sid in EXPORT_SUBJECTS:
        mask = test_data["subject_id"] == sid  # type: ignore[index]
        idxs = np.where(mask)[0]
        y_s = test_data["y"][mask]  # type: ignore[index]
        p_s = tp[mask]
        r_s = tr[mask]
        tr_s = test_data["is_transition"][mask]  # type: ignore[index]
        n = len(y_s)

        xyz_raw, raw_lbl = load_subject_right_wrist(sid)
        _, y_check, tr_check = make_windows(xyz_raw, raw_lbl)
        assert np.array_equal(y_check, y_s), f"sbj_{sid}: cache y != raw make_windows y"
        assert np.array_equal(tr_check, tr_s), f"sbj_{sid}: cache transition != raw make_windows"

        ent_s = []
        top3_s = []
        for global_i, rate_val in zip(idxs, r_s):
            rv = float(rate_val)
            h = float(test_data["ent_cal"][rv][global_i])  # type: ignore[index]
            probs = test_data["probs_cal"][rv][global_i]  # type: ignore[index]
            order = np.argsort(probs)[::-1][:3]
            assert int(order[0]) == int(tp[global_i]), "top-1 prob mismatch with causal pred"
            ent_s.append(int(round(h * 100)))
            top3_s.append([[int(c), int(round(float(probs[c]) * 100))] for c in order])

        needed_samples = (n + 1) * int(ORIG_HZ)
        xyz_exact = xyz_raw[:needed_samples]
        if len(xyz_exact) < needed_samples:
            pad = np.repeat(xyz_exact[-1:], needed_samples - len(xyz_exact), axis=0)
            xyz_exact = np.vstack([xyz_exact, pad])
        f32 = xyz_exact.astype("<f4")
        acc50_b64 = base64.b64encode(f32.tobytes()).decode("ascii")

        # Causal Butterworth filtered X streams for rate indices 0 (6.25), 1 (12.5), 2 (25.0)
        filtered_x_b64 = {
            str(idx): base64.b64encode(causal_filtered_decimated_x(f32[:, 0], hz).tobytes()).decode("ascii")
            for idx, hz in ((0, 6.25), (1, 12.5), (2, 25.0))
        }

        pair_counts = Counter()
        for yt, pt in zip(y_s.tolist(), p_s.tolist()):
            if yt != pt:
                pair_counts[(yt, pt)] += 1
        top_confusions = [
            {
                "true_id": int(a),
                "pred_id": int(b),
                "true_name": CLASS_NAMES[a],
                "pred_name": CLASS_NAMES[b],
                "count": int(cnt),
            }
            for (a, b), cnt in pair_counts.most_common(6)
        ]

        avg_hz = float(r_s.mean())
        subjects_payload[f"sbj_{sid}"] = {
            "id": f"sbj_{sid}",
            "title": f"Subject {sid} ({'Cleanest Unseen' if sid == 22 else 'Hardest Unseen'})",
            "n_sec": int(n),
            "n_raw_samples": int(needed_samples),
            "accuracy_pct": round(100.0 * float((p_s == y_s).mean()), 1),
            "avg_hz": round(avg_hz, 2),
            "savings_pct": round(100.0 * (1.0 - avg_hz / 50.0), 1),
            "mismatches": int((p_s != y_s).sum()),
            "y": [int(v) for v in y_s.tolist()],
            "p": [int(v) for v in p_s.tolist()],
            "r": [RATE_TO_IDX[float(v)] for v in r_s.tolist()],
            "tr": [1 if bool(v) else 0 for v in tr_s.tolist()],
            "e": ent_s,
            "top3": top3_s,
            "acc50_b64": acc50_b64,
            "filtered_x_b64": filtered_x_b64,
            "highlights": find_highlights(y_s, p_s, r_s),
            "top_confusions": top_confusions,
        }

    payload = {
        "class_names": CLASS_NAMES,
        "rates_hz": [6.25, 12.5, 25.0, 50.0],
        "orig_hz": int(ORIG_HZ),
        "tau_ent_up": int(round(cfg["tau_ent_up"] * 100)),
        "tau_ent_down": int(round(cfg["tau_ent_down"] * 100)),
        "sensitive_class_ids": sorted(int(c) for c in sens),
        "default_subject": "sbj_22",
        "subjects": subjects_payload,
    }

    html_path = DEMO_DIR / "index.html"
    html = html_path.read_text(encoding="utf-8")
    start_marker = "<!-- WEAR_DATA_START -->"
    end_marker = "<!-- WEAR_DATA_END -->"
    if start_marker not in html or end_marker not in html:
        raise RuntimeError(f"Missing data markers in {html_path}")

    json_str = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    embedded = f"{start_marker}\n  <script>window.WEAR_DEMO_DATA = {json_str};</script>\n  {end_marker}"
    s_idx = html.index(start_marker)
    e_idx = html.index(end_marker) + len(end_marker)
    html_new = html[:s_idx] + embedded + html[e_idx:]
    html_path.write_text(html_new, encoding="utf-8")

    print(f"Verified & embedded unseen sbj_22 & sbj_20 (50 Hz + causal filtered X) into {html_path} ({html_path.stat().st_size / 1024:.1f} KB)")
    for k, v in subjects_payload.items():
        print(f"  {k}: {v['n_sec']}s | acc={v['accuracy_pct']}% | avg={v['avg_hz']}Hz | highlights={len(v['highlights'])}")


if __name__ == "__main__":
    main()
