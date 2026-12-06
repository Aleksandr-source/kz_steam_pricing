"""Export experiment artifacts: CSV tables, JSON metrics, and Figure 1 PNG."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

# Keep matplotlib cache writable inside workspace tmp if ~/.config is read-only.
os.environ.setdefault("MPLCONFIGDIR", "tmp/.mplconfig")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


MODEL_COMPARISON_COLUMNS = (
    "model",
    "model_family",
    "accuracy",
    "f1_score",
    "roc_auc",
    "pr_auc",
    "brier_score",
    "brier_skill_score",
    "log_loss",
    "decision_threshold",
    "base_rate",
)


def _infer_model_family(model_name: str) -> str:
    lower = model_name.lower()
    if "mlp" in lower or "neural" in lower:
        return "Neural Network (MLP)"
    if "lightgbm" in lower or "lgbm" in lower:
        return "Gradient Boosting (LightGBM)"
    if "logreg" in lower or "logistic" in lower:
        return "Linear (LogReg)"
    return "Other"


def build_model_comparison_frame(contour1_rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Build a tidy model comparison DataFrame for CSV export and UI display."""
    records: list[dict[str, Any]] = []
    for row in contour1_rows:
        rec = {
            "model": row.get("model", ""),
            "model_family": row.get("model_family") or _infer_model_family(str(row.get("model", ""))),
            "accuracy": row.get("accuracy"),
            "f1_score": row.get("f1_score"),
            "roc_auc": row.get("roc_auc"),
            "pr_auc": row.get("pr_auc"),
            "brier_score": row.get("brier_score"),
            "brier_skill_score": row.get("brier_skill_score"),
            "log_loss": row.get("log_loss"),
            "decision_threshold": row.get("decision_threshold"),
            "base_rate": row.get("base_rate"),
        }
        records.append(rec)
    return pd.DataFrame(records, columns=list(MODEL_COMPARISON_COLUMNS))


def generate_figure_1(summary: dict[str, Any], out_path: str | Path) -> Path:
    """Create 2-panel analytical figure (160x72 mm) at 300 DPI."""
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "Liberation Serif", "DejaVu Serif"]
    plt.rcParams["font.size"] = 9

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(160 / 25.4, 72 / 25.4), dpi=300)

    # Panel (a): Segment alpha slopes (from Cluster x Alpha LogReg) and weights.
    slopes = summary["logreg_lrt"]["cluster_alpha_slopes"]
    weights = summary["segmentation"]["cluster_weights"]
    labels = [f"Кластер {i}\n(w={w:.2f})" for i, w in enumerate(weights)]
    vals = [slopes[f"cluster_{i}"] for i in range(len(weights))]
    bars = ax1.bar(range(len(vals)), vals, color="#2B5B84", width=0.55)
    ax1.axhline(0.0, color="#444444", linewidth=0.8)
    ax1.set_xticks(range(len(vals)))
    ax1.set_xticklabels(labels, fontsize=8)
    ax1.set_ylabel("Наклон логита по alpha")
    ax1.set_title("(а) Ценовая чувствительность сегментов", fontsize=9.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    min_v = min(min(vals), 0.0)
    max_v = max(max(vals), 0.0)
    span = max(max_v - min_v, 0.5)
    ax1.set_ylim(min_v - 0.18 * span, max_v + 0.12 * span)
    for bar, v in zip(bars, vals):
        offset = 0.04 * span
        y_pos = v - offset if v < 0 else v + offset
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            y_pos,
            f"{v:.2f}",
            ha="center",
            va="top" if v < 0 else "bottom",
            fontsize=7.5,
        )

    # Panel (b): Sample target_test game p_bar(alpha) and proxy revenue R(alpha).
    curve = summary["sample_curves"][0]
    alphas = curve["alpha_grid"]
    p_bar = curve["p_bar"]
    rev = curve["proxy_revenue"]

    l1 = ax2.plot(alphas, p_bar, color="#1F77B4", linewidth=1.8, label="Вероятность p̄(α)")
    ax2.set_xlabel("Коэффициент адаптации α")
    ax2.set_ylabel("p̄(g, α)", color="#1F77B4")
    ax2.tick_params(axis="y", labelcolor="#1F77B4")
    ax2.set_ylim(min(p_bar) * 0.85, max(p_bar) * 1.18)

    ax2_r = ax2.twinx()
    l2 = ax2_r.plot(alphas, rev, color="#D95F02", linewidth=1.8, linestyle="--", label="Прокси-выручка R(α)")
    ax2_r.set_ylabel("Индекс R(g, α)", color="#D95F02")
    ax2_r.tick_params(axis="y", labelcolor="#D95F02")
    ax2_r.set_ylim(min(rev) * 0.85, max(rev) * 1.22)

    a_reach = curve["alpha_reach"]
    a_rev = curve["alpha_rev"]
    zone = ax2.axvspan(a_reach, a_rev, color="#E6AB02", alpha=0.22, label="Зона компромисса")
    sw_line = ax2.axvline(curve["alpha_steamworks"], color="#2CA02C", linestyle=":", linewidth=1.4, label="Steamworks")
    ax2.set_title(f"(б) Кривые спроса и R(α) (USD {curve['price_usd']:.2f})", fontsize=9.5)

    handles = list(l1) + list(l2) + [zone, sw_line]
    lbls = [h.get_label() for h in handles]
    ax2.legend(handles, lbls, loc="upper center", ncol=2, fontsize=6.5, frameon=True, framealpha=0.9)

    fig.tight_layout(pad=1.0)
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=300)
    plt.close(fig)
    return dest


def export_tables_and_metrics(
    summary: dict[str, Any],
    out_dir: str | Path,
    write_summary_json: bool = False,
) -> dict[str, Path]:
    """Export CSV comparison/contour tables and optionally JSON metrics summary."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    contour1_rows = list(summary.get("contour_1", []))
    contour1_path = out / "contour1_table.csv"
    pd.DataFrame(contour1_rows).to_csv(contour1_path, index=False)

    model_comp_path = out / "model_comparison.csv"
    build_model_comparison_frame(contour1_rows).to_csv(model_comp_path, index=False)

    summary_path = out / "experiment_summary.json"
    if write_summary_json:
        with summary_path.open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, ensure_ascii=False)

    return {
        "contour1": contour1_path,
        "model_comparison": model_comp_path,
        "summary": summary_path,
    }


def export_all_from_summary(summary_json: str | Path, out_dir: str | Path) -> dict[str, Path]:
    """Load experiment_summary.json and export CSV tables, JSON metrics, and Figure 1 PNG."""
    src_path = Path(summary_json).resolve()
    with src_path.open("r", encoding="utf-8") as fh:
        summary = json.load(fh)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    target_summary = (out / "experiment_summary.json").resolve()
    paths = export_tables_and_metrics(
        summary,
        out,
        write_summary_json=(src_path != target_summary),
    )
    paths["figure"] = generate_figure_1(summary, out / "figure1_kz_pricing.png")
    return paths
