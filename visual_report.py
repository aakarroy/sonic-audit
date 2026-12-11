import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch

# Fixed color palette across all panels so each UrbanSound8K class stays visually consistent
CLASS_COLORS = {
    "air_conditioner":  "#4C78A8",
    "car_horn":         "#E45756",
    "children_playing": "#72B7B2",
    "dog_bark":         "#F58518",
    "drilling":         "#B279A2",
    "engine_idling":    "#9D755D",
    "gun_shot":         "#D62728",
    "jackhammer":       "#8C564B",
    "siren":            "#EECA3B",
    "street_music":     "#54A24B",
}

# Illustrative annoyance weights (higher = more intrusive for residential sites)
ANNOYANCE_WEIGHTS = {
    "jackhammer":       1.00,
    "drilling":         0.95,
    "gun_shot":         1.00,
    "siren":            0.90,
    "car_horn":         0.85,
    "dog_bark":         0.65,
    "engine_idling":    0.55,
    "air_conditioner":  0.40,
    "street_music":     0.45,
    "children_playing": 0.30,
}


def compute_fingerprint_and_score(
    events: list[dict],
    a_dbfs: np.ndarray,
    total_seconds: int,
) -> tuple[dict[str, float], float, str, str]:
    """
    Compute:
      - fingerprint: {sound_class: percent_of_recording_active}
      - annoyance_score: 0-100 composite score (illustrative rubric)
      - tier_label & badge_color for the dashboard badge
    """
    durations = {}
    for ev in events:
        sound = ev["sound"]
        dur = max(0.0, float(ev["end_sec"]) - float(ev["start_sec"]))
        durations[sound] = durations.get(sound, 0.0) + dur

    safe_total = max(float(total_seconds), 1.0)
    fingerprint = {
        sound: min(100.0, (dur / safe_total) * 100.0)
        for sound, dur in durations.items()
    }

    # 1. Event-based annoyance component (0..70 pts): weighted presence + peak confidence
    weighted_exposure = 0.0
    for sound, pct in fingerprint.items():
        weight = ANNOYANCE_WEIGHTS.get(sound, 0.5)
        weighted_exposure += (pct / 100.0) * weight
    event_component = min(1.0, weighted_exposure) * 70.0

    # 2. Loudness component (0..30 pts): maps 90th-percentile A-weighted dBFS [-60, -10] -> [0, 30]
    p90_db = float(np.percentile(a_dbfs, 90)) if len(a_dbfs) > 0 else -60.0
    loudness_norm = np.clip((p90_db - (-60.0)) / 50.0, 0.0, 1.0)
    loudness_component = float(loudness_norm) * 30.0

    score = round(float(np.clip(event_component + loudness_component, 0.0, 100.0)), 1)

    if score < 25:
        tier, color = "LOW / QUIET", "#2E7D32"
    elif score < 50:
        tier, color = "MODERATE", "#F9A825"
    elif score < 75:
        tier, color = "HIGH", "#EF6C00"
    else:
        tier, color = "SEVERE", "#C62828"

    return fingerprint, score, tier, color


def generate_visual_report(
    seconds: np.ndarray,
    a_dbfs: np.ndarray,
    events: list[dict],
    total_seconds: int,
    output_path: str = "noise_audit_report.png",
    title: str = "Site Acoustic Noise Audit Report",
    show: bool = True,
):
    fingerprint, score, tier, badge_color = compute_fingerprint_and_score(
        events, a_dbfs, total_seconds
    )

    fig = plt.figure(figsize=(14, 10.5), facecolor="white")
    outer_gs = gridspec.GridSpec(
        3, 1,
        height_ratios=[1.0, 1.35, 1.15],
        hspace=0.38,
        figure=fig,
    )

    # =========================================================================
    # PANEL 1 (TOP): A-Weighted Relative Loudness Timeline (dBFS)
    # =========================================================================
    ax_loud = fig.add_subplot(outer_gs[0])
    ax_loud.plot(seconds, a_dbfs, color="#1F4E79", linewidth=2.0, label="A-Weighted RMS (dBFS)")

    floor_db = min(float(np.min(a_dbfs)) - 5.0, -70.0)
    ax_loud.fill_between(seconds, a_dbfs, floor_db, color="#4C78A8", alpha=0.18)

    mean_db = float(np.mean(a_dbfs))
    peak_db = float(np.max(a_dbfs))
    ax_loud.axhline(mean_db, color="#555555", linestyle="--", linewidth=1.1, label=f"Mean: {mean_db:.1f} dBFS")
    ax_loud.axhline(peak_db, color="#C62828", linestyle=":", linewidth=1.1, label=f"Peak: {peak_db:.1f} dBFS")

    ax_loud.set_title("1. A-Weighted Relative Loudness Timeline", loc="left", fontsize=12, fontweight="bold")
    ax_loud.set_ylabel("Loudness (dBFS)")
    ax_loud.set_xlim(0, total_seconds)
    ax_loud.set_ylim(floor_db, max(0.0, peak_db + 4.0))
    ax_loud.grid(True, linestyle="--", alpha=0.35)
    ax_loud.legend(loc="upper right", frameon=True, fontsize=9)
    ax_loud.spines["top"].set_visible(False)
    ax_loud.spines["right"].set_visible(False)

    # =========================================================================
    # PANEL 2 (MIDDLE): Color-Coded Sound Event Timeline (Gantt / Piano-Roll)
    # =========================================================================
    ax_gantt = fig.add_subplot(outer_gs[1], sharex=ax_loud)
    ax_gantt.set_title("2. Detected Sound Events Timeline (What Happened When)", loc="left", fontsize=12, fontweight="bold")

    # Order classes on the y-axis by total duration (most active at top)
    detected_classes = sorted(fingerprint.keys(), key=lambda c: fingerprint[c], reverse=True)

    if detected_classes:
        y_positions = {cls: idx for idx, cls in enumerate(detected_classes)}
        bar_height = 0.62

        for ev in events:
            cls = ev["sound"]
            y = y_positions[cls]
            start = float(ev["start_sec"])
            width = max(float(ev["end_sec"]) - start, 0.5)
            conf = float(ev.get("peak_confidence", 0.8))
            color = CLASS_COLORS.get(cls, "#607D8B")

            # Scale alpha lightly by confidence so stronger detections pop visually
            alpha = float(np.clip(0.45 + 0.55 * conf, 0.5, 0.98))
            ax_gantt.broken_barh(
                [(start, width)],
                (y - bar_height / 2, bar_height),
                facecolors=color,
                edgecolors="white",
                linewidth=0.8,
                alpha=alpha,
            )

            # Label wider bars with peak confidence
            if width >= max(total_seconds * 0.05, 3.0):
                ax_gantt.text(
                    start + width / 2,
                    y,
                    f"{conf:.2f}",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=8,
                    fontweight="bold",
                )

        ax_gantt.set_yticks(range(len(detected_classes)))
        ax_gantt.set_yticklabels([c.replace("_", " ").title() for c in detected_classes], fontsize=9.5)
        ax_gantt.invert_yaxis()  # Most active class on top
        ax_gantt.set_ylim(len(detected_classes) - 0.4, -0.6)
    else:
        ax_gantt.text(
            0.5, 0.5,
            "No sound events crossed detection thresholds",
            transform=ax_gantt.transAxes,
            ha="center", va="center", fontsize=11, color="#666666",
        )
        ax_gantt.set_yticks([])

    ax_gantt.set_xlabel("Time (seconds)")
    ax_gantt.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax_gantt.spines["top"].set_visible(False)
    ax_gantt.spines["right"].set_visible(False)

    # =========================================================================
    # PANEL 3 (BOTTOM): Noise Fingerprint Horizontal Bars + Annoyance Badge
    # =========================================================================
    bottom_gs = gridspec.GridSpecFromSubplotSpec(
        1, 2,
        subplot_spec=outer_gs[2],
        width_ratios=[3.1, 1.0],
        wspace=0.14,
    )
    ax_fp = fig.add_subplot(bottom_gs[0])
    ax_badge = fig.add_subplot(bottom_gs[1])

    ax_fp.set_title("3. Noise Fingerprint (% of Recording Active)", loc="left", fontsize=12, fontweight="bold")

    if detected_classes:
        labels = [c.replace("_", " ").title() for c in detected_classes]
        pcts = [fingerprint[c] for c in detected_classes]
        colors = [CLASS_COLORS.get(c, "#607D8B") for c in detected_classes]

        bars = ax_fp.barh(labels, pcts, color=colors, edgecolor="white", height=0.62)
        ax_fp.invert_yaxis()
        ax_fp.set_xlim(0, min(115.0, max(pcts) * 1.25 + 8.0))
        ax_fp.set_xlabel("Active Share of Recording (%)")
        ax_fp.grid(True, axis="x", linestyle="--", alpha=0.35)

        for bar, pct in zip(bars, pcts):
            active_sec = (pct / 100.0) * total_seconds
            ax_fp.text(
                bar.get_width() + 1.0,
                bar.get_y() + bar.get_height() / 2,
                f"{pct:.1f}% ({active_sec:.0f}s)",
                va="center", ha="left", fontsize=9, color="#222222",
            )
    else:
        ax_fp.text(
            0.5, 0.5,
            "No dominant noise sources detected",
            transform=ax_fp.transAxes,
            ha="center", va="center", fontsize=10.5, color="#666666",
        )
        ax_fp.set_yticks([])

    ax_fp.spines["top"].set_visible(False)
    ax_fp.spines["right"].set_visible(False)

    # --- Annoyance Score Badge Card ---
    ax_badge.set_xlim(0, 1)
    ax_badge.set_ylim(0, 1)
    ax_badge.axis("off")

    card = FancyBboxPatch(
        (0.05, 0.08), 0.90, 0.84,
        boxstyle="round,pad=0.03,rounding_size=0.06",
        facecolor="#F8F9FA",
        edgecolor=badge_color,
        linewidth=2.8,
    )
    ax_badge.add_patch(card)

    ax_badge.text(0.5, 0.78, "ANNOYANCE SCORE", ha="center", va="center", fontsize=10, fontweight="bold", color="#444444")
    ax_badge.text(0.5, 0.52, f"{score:.0f}", ha="center", va="center", fontsize=36, fontweight="bold", color=badge_color)
    ax_badge.text(0.5, 0.34, "out of 100", ha="center", va="center", fontsize=9, color="#666666")
    ax_badge.text(
        0.5, 0.19,
        tier,
        ha="center", va="center",
        fontsize=9.5, fontweight="bold", color="white",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=badge_color, edgecolor="none"),
    )

    fig.suptitle(title, fontsize=15, fontweight="bold", y=0.97)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved dashboard to {output_path} | Annoyance Score: {score}/100 ({tier})")

    if show:
        plt.show()
    else:
        plt.close(fig)


