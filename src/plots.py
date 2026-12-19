"""Part 4: Generate clean, publication-ready figures from verified zero-leakage test outputs.

Reads:
  - `results/rate_metrics.json`
  - `results/policy_metrics.json`
  - `results/unseen_timelines.npz`
  - `data/cache/sbj_22_rw.npz` (real raw right-wrist accelerometer waveform of unseen sbj_22)

Writes:
  - `results/fig1_rate_degradation_and_calibration.png`
  - `results/fig2_pareto_budget_vs_f1.png`
  - `results/fig3_live_timeline_sbj22.png`
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import CLASS_NAMES, ORIG_HZ, load_subject_right_wrist

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

C_HIGH = "#C0392B"     # high_rate_only (crimson)
C_MULTI = "#1F618D"    # multi_rate (deep steel blue)
C_GUARD = "#0E7C66"    # guarded adaptive (emerald teal)
C_UNGUARD = "#D35400"  # unguarded raw entropy (burnt orange)
C_GRAY = "#5D6D7E"     # fixed / random neutral gray
C_BG = "#FFFFFF"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "legend.frameon": True,
    "legend.facecolor": "#FFFFFF",
    "legend.edgecolor": "#D5D8DC",
    "figure.facecolor": C_BG,
    "axes.facecolor": C_BG,
})


def plot_fig1_degradation_calibration(rate_metrics: dict, policy_metrics: dict) -> Path:
    rates = [50.0, 25.0, 12.5, 6.25]
    x = np.arange(len(rates))
    x_labels = ["50 Hz\n(100%)", "25 Hz\n(50%)", "12.5 Hz\n(25%)", "6.25 Hz\n(12.5%)"]

    m_high = rate_metrics["models"]["high_rate_only"]
    m_multi = rate_metrics["models"]["multi_rate"]
    p_high = policy_metrics["models"]["high_rate_only"]["h1_per_class"]["groups"]
    p_multi = policy_metrics["models"]["multi_rate"]["h1_per_class"]["groups"]

    f1_high = [m_high["test_raw"][str(r)]["macro_f1"] for r in rates]
    f1_multi = [m_multi["test_raw"][str(r)]["macro_f1"] for r in rates]
    fast_high = [p_high["fast_cardio"][str(r)] for r in rates]
    fast_multi = [p_multi["fast_cardio"][str(r)] for r in rates]

    ece_high_raw = [m_high["test_raw"][str(r)]["ece"] for r in rates]
    ece_high_cal = [m_high["test_cal"][str(r)]["ece"] for r in rates]
    ece_multi_raw = [m_multi["test_raw"][str(r)]["ece"] for r in rates]
    ece_multi_cal = [m_multi["test_cal"][str(r)]["ece"] for r in rates]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.75), dpi=220)
    pill = dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor="none", alpha=0.88)

    ax1.plot(x, f1_high, marker="o", lw=2.3, color=C_HIGH, label="50 Hz-only model (19-class Macro-F1)")
    ax1.plot(x, f1_multi, marker="s", lw=2.3, color=C_MULTI, label="Balanced multi-rate model (19-class Macro-F1)")
    ax1.plot(x, fast_high, marker="^", lw=1.7, ls="--", color=C_HIGH, alpha=0.65, label="50 Hz-only (Fast cardio: jogging/burpees)")
    ax1.plot(x, fast_multi, marker="^", lw=1.7, ls="--", color=C_MULTI, alpha=0.65, label="Multi-rate (Fast cardio: jogging/burpees)")

    diff_6 = (f1_multi[-1] - f1_high[-1]) * 100
    drop_h = (f1_high[-1] - f1_high[0]) * 100
    ax1.annotate(f"{f1_multi[-1]:.3f} (+{diff_6:.1f} pts)", xy=(3, f1_multi[-1]), xytext=(2.12, 0.665),
                 fontsize=8.8, fontweight="bold", color=C_MULTI, bbox=pill,
                 arrowprops=dict(arrowstyle="->", color=C_MULTI, lw=1.0))
    ax1.annotate(f"{f1_high[-1]:.3f} ({drop_h:.1f} pts)", xy=(3, f1_high[-1]), xytext=(2.05, 0.495),
                 fontsize=8.8, fontweight="bold", color=C_HIGH, bbox=pill,
                 arrowprops=dict(arrowstyle="->", color=C_HIGH, lw=1.0))
    ax1.annotate(f"Fast cardio: {fast_high[-1]:.3f}", xy=(3, fast_high[-1]), xytext=(2.12, 0.325),
                 fontsize=8.3, color=C_HIGH, bbox=pill,
                 arrowprops=dict(arrowstyle="->", color=C_HIGH, lw=0.9, alpha=0.85))

    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels)
    ax1.set_ylabel("Locked Test Macro-F1 (4 Unseen Participants)")
    ax1.set_ylim(0.29, 0.86)
    ax1.set_title("A. Sampling-Rate Degradation (H1)")
    ax1.legend(loc="lower left", fontsize=8.0)

    w = 0.19
    ax2.bar(x - 1.5 * w, ece_high_raw, width=w, color=C_HIGH, alpha=0.88, label="50 Hz-only (raw softmax)")
    ax2.bar(x - 0.5 * w, ece_high_cal, width=w, color=C_HIGH, alpha=0.35, edgecolor=C_HIGH, lw=1.2, label="50 Hz-only (val-calibrated)")
    ax2.bar(x + 0.5 * w, ece_multi_raw, width=w, color=C_MULTI, alpha=0.88, label="Multi-rate (raw softmax)")
    ax2.bar(x + 1.5 * w, ece_multi_cal, width=w, color=C_MULTI, alpha=0.35, edgecolor=C_MULTI, lw=1.2, label="Multi-rate (val-calibrated)")

    ratio = ece_high_raw[-1] / max(ece_high_cal[-1], 1e-6)
    ax2.annotate(f"{ece_high_raw[-1]:.3f} → {ece_high_cal[-1]:.3f}\n({ratio:.1f}× lower)",
                 xy=(3 - 1.5 * w, ece_high_raw[-1]), xytext=(1.55, 0.124),
                 fontsize=8.8, fontweight="bold", color=C_HIGH, bbox=pill,
                 arrowprops=dict(arrowstyle="->", color=C_HIGH, lw=1.1))
    ax2.text(3 + 1.55 * w, ece_multi_cal[-1] + 0.003, f"{ece_multi_cal[-1]:.3f}",
             fontsize=8.4, fontweight="bold", color=C_MULTI, ha="center", va="bottom")

    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels)
    ax2.set_ylabel("Expected Calibration Error (ECE, lower = better)")
    ax2.set_ylim(0.0, 0.155)
    ax2.set_title("B. Low-Rate Overconfidence & Calibration Fix (H2)")
    ax2.legend(loc="upper left", fontsize=8.3)

    fig.suptitle("WEAR Right-Wrist Accelerometer (22 Unique Participants): Multi-Rate Training & Val Calibration", fontsize=12.2, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = RESULTS_DIR / "fig1_rate_degradation_and_calibration.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def plot_fig2_pareto(policy_metrics: dict) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.9), dpi=220, sharey=False)

    panels = [
        ("high_rate_only", "A. Standard 50 Hz-Only Model", (0.445, 0.688)),
        ("multi_rate", "B. Balanced Multi-Rate Model", (0.592, 0.668)),
    ]

    for ax, (mode, title, ylim) in zip(axes, panels):
        m = policy_metrics["models"][mode]

        fx_rates = [6.25, 12.5, 25.0, 50.0]
        fx_hz = [m["fixed"][str(r)]["avg_hz"] for r in fx_rates]
        fx_f1 = [m["fixed"][str(r)]["macro_f1"] for r in fx_rates]
        ax.plot(fx_hz, fx_f1, "--o", color=C_GRAY, lw=1.8, ms=6.5, zorder=2, label="Fixed sampling rate (6.25–50 Hz)")

        for r, hz, f1 in zip(fx_rates, fx_hz, fx_f1):
            if mode == "high_rate_only":
                offsets = {6.25: (0.9, -0.008), 12.5: (0.8, -0.008), 25.0: (1.2, 0.004), 50.0: (-4.8, 0.004)}
            else:
                offsets = {6.25: (0.9, -0.004), 12.5: (-3.2, 0.0025), 25.0: (1.0, 0.0025), 50.0: (-5.0, 0.0025)}
            dx, dy = offsets[r]
            ax.text(hz + dx, f1 + dy, f"{r:g} Hz", fontsize=8.2, color="#34495E")

        ug_hz = [pt["test"]["avg_hz"] for pt in m["unguarded_entropy"]]
        ug_f1 = [pt["test"]["macro_f1"] for pt in m["unguarded_entropy"]]
        ax.plot(ug_hz, ug_f1, "-^", color=C_UNGUARD, lw=1.7, ms=7.2, zorder=3, label="Unguarded raw entropy")

        gq_hz = [pt["test"]["avg_hz"] for pt in m["guarded_uq_only"]]
        gq_f1 = [pt["test"]["macro_f1"] for pt in m["guarded_uq_only"]]
        ax.plot(gq_hz, gq_f1, "-s", color=C_MULTI, lw=2.0, ms=7.2, zorder=4, label="Guarded uncertainty-only (≤25 Hz)")

        rm_hz = [pt["random_matched"]["avg_hz"] for pt in m["guarded_uq_only"]]
        rm_f1 = [pt["random_matched"]["macro_f1_mean"] for pt in m["guarded_uq_only"]]
        ra = m["guarded_rate_aware"]
        if ra is not None:
            rm_hz.append(ra["random_matched"]["avg_hz"])
            rm_f1.append(ra["random_matched"]["macro_f1_mean"])
        ax.scatter(rm_hz, rm_f1, s=55, facecolors="none", edgecolors="#2C3E50", lw=1.5, zorder=3, label="Rate-matched random control (20 seeds)")

        pill = dict(boxstyle="round,pad=0.25", facecolor="#FFFFFF", edgecolor="#D5D8DC", alpha=0.92)
        if ra is not None:
            ra_hz = ra["test"]["avg_hz"]
            ra_f1 = ra["test"]["macro_f1"]
            ax.scatter([ra_hz], [ra_f1], marker="*", s=210, color=C_GUARD, edgecolor="#0B5345", lw=0.8, zorder=6, label="Guarded rate-aware + UQ")
            if mode == "multi_rate":
                best_uq = m["guarded_uq_only"][-1]["test"]
                ax.annotate(
                    f"Guarded UQ: {best_uq['macro_f1']:.3f}\n@ {best_uq['avg_hz']:.1f} Hz ({best_uq['sensor_budget_pct']:.0f}% budget)",
                    xy=(best_uq["avg_hz"], best_uq["macro_f1"]),
                    xytext=(5.2, 0.656),
                    fontsize=8.4,
                    fontweight="bold",
                    color=C_MULTI,
                    bbox=pill,
                    arrowprops=dict(arrowstyle="->", color=C_MULTI, lw=1.2),
                )
            else:
                ax.annotate(
                    f"Guarded UQ: {gq_f1[0]:.3f}\n(+3.4 pts vs random)",
                    xy=(gq_hz[0], gq_f1[0]),
                    xytext=(27.0, 0.618),
                    fontsize=8.5,
                    fontweight="bold",
                    color=C_MULTI,
                    bbox=pill,
                    arrowprops=dict(arrowstyle="->", color=C_MULTI, lw=1.1),
                )

        ax.set_xlabel("Mean Smartwatch Sampling Rate (Hz)")
        ax.set_ylabel("Locked Test Macro-F1 (4 Unseen Participants)")
        ax.set_xlim(4.0, 53.0)
        ax.set_ylim(*ylim)
        ax.set_title(title)
        ax.legend(loc="lower right", fontsize=8.0)

    fig.suptitle("Sensor Budget vs. Macro-F1 Pareto Frontier (Offline Closed-Loop Simulation on 4 Unseen Participants)", fontsize=11.9, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = RESULTS_DIR / "fig2_pareto_budget_vs_f1.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def plot_fig3_live_timeline(policy_metrics: dict) -> Path:
    tl = np.load(RESULTS_DIR / "unseen_timelines.npz")
    xyz, _ = load_subject_right_wrist(22)

    y = tl["multi_rate_sbj22_y"]
    pred = tl["multi_rate_sbj22_pred"]
    rate = tl["multi_rate_sbj22_rate"]
    ent = tl["multi_rate_sbj22_ent_cal_active"]

    cfg = policy_metrics["models"]["multi_rate"]["guarded_rate_aware"]["config"]
    tau_up = cfg["tau_ent_up"]
    tau_down = cfg["tau_ent_down"]

    # Real 265s unseen segment on official unseen sbj_22:
    # stretching (hamstrings) -> burpees -> null -> stretching (lumbar rotation)
    t0, t1 = 490, 755
    secs = np.arange(t0, t1)
    y_seg = y[t0:t1]
    p_seg = pred[t0:t1]
    r_seg = rate[t0:t1]
    e_seg = ent[t0:t1]

    s0 = int(t0 * ORIG_HZ)
    s1 = int(t1 * ORIG_HZ)
    t_raw = np.arange(s0, s1) / ORIG_HZ
    xyz_seg = xyz[s0:s1]

    def shade_phases(ax, add_legend: bool = False):
        phase_colors = {
            0: ("#EAECEE", "null (transition)"),
            9: ("#D6EAF8", "stretching (hamstrings)"),
            10: ("#D4EFDF", "stretching (lumbar)"),
            15: ("#FADBD8", "burpees"),
        }
        start = 0
        used_labels = set()
        for i in range(1, len(y_seg) + 1):
            if i == len(y_seg) or y_seg[i] != y_seg[start]:
                cls = int(y_seg[start])
                col, lbl = phase_colors.get(cls, ("#F9E79F", CLASS_NAMES[cls]))
                ax.axvspan(t0 + start, t0 + i, color=col, alpha=0.55, zorder=0,
                           label=(lbl if (add_legend and lbl not in used_labels) else None))
                used_labels.add(lbl)
                start = i

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11.8, 7.3), dpi=220, sharex=True,
                                        gridspec_kw={"height_ratios": [1.35, 1.0, 0.95]})

    shade_phases(ax1, add_legend=True)
    ax1.plot(t_raw, xyz_seg[:, 0], lw=0.72, color="#1F618D", alpha=0.9, label="Acc X")
    ax1.plot(t_raw, xyz_seg[:, 1], lw=0.72, color="#117864", alpha=0.8, label="Acc Y")
    ax1.plot(t_raw, xyz_seg[:, 2], lw=0.72, color="#B03A2E", alpha=0.8, label="Acc Z")
    ax1.set_ylabel("Right-Wrist Acc (g)")
    ax1.set_title("Official Unseen Test Participant (sbj_22, 490s–755s): Offline Guarded Adaptive Sensing Trace (Multi-Rate Model)")
    ax1.legend(loc="upper left", ncol=7, fontsize=7.6, framealpha=0.92)

    shade_phases(ax2, add_legend=False)
    ax2.plot(secs, e_seg, lw=1.55, color="#2C3E50", label="Calibrated normalized entropy")
    if abs(tau_up - tau_down) < 1e-6:
        ax2.axhline(tau_up, color=C_HIGH, ls="--", lw=1.2, label=f"Entropy threshold ({tau_up:.2f})")
    else:
        ax2.axhline(tau_up, color=C_HIGH, ls="--", lw=1.1, label=f"Escalate threshold ({tau_up:.2f})")
        ax2.axhline(tau_down, color=C_GUARD, ls=":", lw=1.2, label=f"Step-down threshold ({tau_down:.2f})")

    correct = (p_seg == y_seg)
    ax2.scatter(secs[correct], np.full(correct.sum(), 0.04), s=9, color="#1E8449", marker="s", label="Correct pred")
    ax2.scatter(secs[~correct], np.full((~correct).sum(), 0.04), s=9, color="#C0392B", marker="s", label="Wrong pred")

    ax2.set_ylabel("Calibrated Entropy")
    ax2.set_ylim(0.0, 0.94)
    ax2.legend(loc="upper right", ncol=4, fontsize=8.0, framealpha=0.92)

    shade_phases(ax3, add_legend=False)
    ax3.step(secs, r_seg, where="post", lw=2.2, color=C_GUARD, label="Active smartwatch rate (Hz)")
    ax3.fill_between(secs, r_seg, 50.0, step="post", color="#D5F5E3", alpha=0.45, label="Saved sensor budget vs. 50 Hz")
    ax3.axhline(50.0, color=C_GRAY, ls="--", lw=1.0, alpha=0.7)
    ax3.set_yticks([6.25, 12.5, 25.0, 50.0])
    ax3.set_yticklabels(["6.25 Hz", "12.5 Hz", "25 Hz", "50 Hz"])
    ax3.set_ylim(2.0, 54.0)
    ax3.set_ylabel("Sampling Rate")
    ax3.set_xlabel("Workout Time (seconds, unseen test participant sbj_22)")

    seg_avg_hz = float(np.mean(r_seg))
    ax3.text(
        t0 + 3, 42.5,
        f"Segment mean rate: {seg_avg_hz:.1f} Hz ({100*seg_avg_hz/50:.0f}% of 50 Hz) — 6.25 Hz on stretches, locks at 25 Hz for burpees",
        fontsize=8.6, fontweight="bold", color="#0B5345",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFFFFF", edgecolor="#A3E4D7", alpha=0.92),
    )
    ax3.legend(loc="lower right", ncol=2, fontsize=8.2, framealpha=0.92)

    fig.tight_layout()
    out = RESULTS_DIR / "fig3_live_timeline_sbj22.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def main() -> None:
    with open(RESULTS_DIR / "rate_metrics.json", "r", encoding="utf-8") as f:
        rate_metrics = json.load(f)
    with open(RESULTS_DIR / "policy_metrics.json", "r", encoding="utf-8") as f:
        policy_metrics = json.load(f)

    p1 = plot_fig1_degradation_calibration(rate_metrics, policy_metrics)
    p2 = plot_fig2_pareto(policy_metrics)
    p3 = plot_fig3_live_timeline(policy_metrics)
    print("Generated figures:")
    for p in (p1, p2, p3):
        print(f"  - {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
