"""KZ Steam Pricing AI — автономный графический интерфейс на Streamlit."""

from __future__ import annotations

import html
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Ensure src/ is importable even in portable USB setups without editable install.
SRC_DIR = Path("src")
if SRC_DIR.exists() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

os.environ.setdefault("MPLCONFIGDIR", str(Path("tmp") / ".mplconfig"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from kz_steam_pricing.pricing.inference import (
    load_mlp_bundle,
    predict_game_pricing_with_mlp,
)
from kz_steam_pricing.publish.export_artifacts import build_model_comparison_frame

# Exclusively relative paths via pathlib.Path
CONFIG_PATH = Path("config/experiment.yaml")
EXPERIMENT_DIR = Path("results/experiment")
SYNTHETIC_DIR = Path("results/synthetic_demo")
STEAMWORKS_TIERS_PATH = Path("data/reference/steamworks_kzt_tiers.csv")
SQLITE_DB_PATH = Path("data/raw/steam_cache.sqlite")

# Steam logo SVG rendered selectively in emerald green (#009E49)
STEAM_ICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256" width="32" height="32" '
    'style="vertical-align: middle; flex-shrink: 0;">'
    '<circle cx="128" cy="128" r="122" fill="#009E49"/>'
    '<path fill="#FFFFFF" d="M128 24c-54.8 0-99.7 42.3-103.7 96.1l55.8 23.1c4.7-3.2 10.4-5.1 16.5-5.1 0.6 0 1.1 0 1.7 0.1l24.8-36v-0.5c0-21.5 17.5-39 39-39s39 17.5 39 39-17.5 39-39 39h-0.9l-35.4 25.3c0 0.5 0.1 1 0.1 1.5 0 16.2-13.1 29.3-29.3 29.3-14.2 0-26-10.1-28.7-23.5l-40-16.5C38.6 202.9 79.4 232 128 232c57.4 0 104-46.6 104-104S185.4 24 128 24zm-36.7 156.9l-12.7-5.3c2.3 4.7 6.2 8.7 11.4 10.8 11.2 4.6 24-0.7 28.6-11.8 2.2-5.4 2.2-11.4 0-16.8s-6.5-9.6-11.9-11.9c-5.4-2.2-11.2-2.1-16.2-0.1l13.1 5.4c8.3 3.4 12.2 12.9 8.8 21.1-3.4 8.2-12.9 12.1-21.1 8.6zm96.7-79.2c0-14.3-11.6-26-26-26s-26 11.6-26 26 11.6 26 26 26 26-11.6 26-26zm-45.4 0c0-10.7 8.7-19.5 19.5-19.5s19.5 8.7 19.5 19.5-8.7 19.5-19.5 19.5-19.5-8.8-19.5-19.5z"/>'
    "</svg>"
)


def _clean_html(snippet: str) -> str:
    """Strip leading whitespace per line so Markdown never treats indented HTML as code blocks."""
    return "\n".join(line.lstrip() for line in snippet.strip().splitlines() if line.strip())

GENRE_PRESETS: dict[str, dict[str, Any]] = {
    "Action / RPG (AA / AAA)": {
        "is_indie": False,
        "reviews_total": 12000,
        "positive_ratio": 0.86,
        "game_age_years": 1.0,
        "in_bundles": False,
    },
    "Indie / Платформер / Рогалик": {
        "is_indie": True,
        "reviews_total": 3500,
        "positive_ratio": 0.90,
        "game_age_years": 1.5,
        "in_bundles": True,
    },
    "Стратегия / Симулятор": {
        "is_indie": False,
        "reviews_total": 6500,
        "positive_ratio": 0.84,
        "game_age_years": 2.0,
        "in_bundles": False,
    },
    "Кооператив / Выживание": {
        "is_indie": True,
        "reviews_total": 8000,
        "positive_ratio": 0.87,
        "game_age_years": 1.0,
        "in_bundles": False,
    },
    "Казуальная / Инди-хит": {
        "is_indie": True,
        "reviews_total": 1800,
        "positive_ratio": 0.92,
        "game_age_years": 1.0,
        "in_bundles": True,
    },
}

# Multi-color palette for benchmark bars to clearly distinguish algorithms.
BAR_PALETTE = [
    "#3B82F6",  # Blue
    "#60A5FA",  # Sky Blue
    "#06B6D4",  # Cyan
    "#14B8A6",  # Teal
    "#8B5CF6",  # Violet
    "#F59E0B",  # Amber
    "#F97316",  # Orange
    "#EC4899",  # Pink
    "#A855F7",  # Purple
    "#EF4444",  # Coral Red
    "#10B981",  # Bright Emerald (MLP)
    "#22C55E",  # Vivid Green (MLP+Activity)
]


def inject_custom_css() -> None:
    """Apply strict dark theme (#0D0F0E bg, #161918 cards, crisp #FFFFFF text, selective #009E49)."""
    st.markdown(
        _clean_html(
            """
<style>
/* Root & page background */
html, body, [data-testid="stAppViewContainer"], .stApp {
    background-color: #0D0F0E !important;
    color: #FFFFFF !important;
    text-shadow: none !important;
}
[data-testid="stHeader"] {
    background-color: #0D0F0E !important;
    border-bottom: 1px solid #1C201E;
}
[data-testid="stSidebar"] {
    background-color: #111413 !important;
    border-right: 1px solid #212624 !important;
}
[data-testid="stSidebar"] * {
    text-shadow: none !important;
}
.block-container {
    padding-top: 3.5rem !important;
    padding-bottom: 2rem !important;
    max-width: 1380px !important;
}

/* Header title */
.app-header {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    width: 100%;
    margin-bottom: 1.1rem;
}
.app-title {
    font-size: 2rem;
    font-weight: 700;
    line-height: 1.2;
    color: #FFFFFF;
    letter-spacing: -0.02em;
    margin: 0 !important;
    padding: 0 !important;
    white-space: nowrap;
    flex: 0 0 auto;
    min-width: max-content;
    text-shadow: none !important;
}
.app-subtitle-pill {
    font-size: 0.78rem;
    line-height: 1.3;
    color: #A4ADA9;
    background: #161918;
    border: 1px solid #262C29;
    border-radius: 999px;
    padding: 4px 12px;
    margin-left: 2px;
    white-space: nowrap;
    flex: 0 0 auto;
}

/* Metric cards */
.metric-card {
    background-color: #161918;
    border: 1px solid #242927;
    border-radius: 12px;
    padding: 16px 18px;
    min-height: 108px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}
.metric-card-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
}
.metric-label {
    color: #959E9B;
    font-size: 0.86rem;
    font-weight: 500;
}
.metric-pill {
    background-color: #202523;
    border: 1px solid #2F3633;
    color: #DCE3E0;
    font-size: 0.75rem;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 6px;
    white-space: nowrap;
}
.metric-value {
    color: #FFFFFF !important;
    font-size: 1.85rem;
    font-weight: 700;
    line-height: 1.15;
    margin-top: 6px;
    text-shadow: none !important;
}
.metric-value-compact {
    font-size: 1.35rem;
    white-space: nowrap;
}
.metric-sub {
    color: #7F8985;
    font-size: 0.78rem;
    margin-top: 4px;
}

/* Dark panel cards */
.dark-card {
    background-color: #161918;
    border: 1px solid #252B28;
    border-radius: 12px;
    padding: 20px 22px;
}
.card-heading {
    color: #FFFFFF;
    font-size: 1.18rem;
    font-weight: 600;
    margin: 0 0 14px 0;
}
.sim-label {
    color: #959E9B;
    font-size: 0.88rem;
    margin-bottom: 2px;
}
.sim-val-lg {
    color: #FFFFFF !important;
    font-size: 1.48rem;
    font-weight: 700;
    margin-bottom: 14px;
    text-shadow: none !important;
}
.sim-price-box {
    background-color: #0D0F0E;
    border: 1px solid #282E2B;
    border-radius: 10px;
    padding: 18px 16px;
    text-align: center;
    margin-top: 10px;
    margin-bottom: 14px;
}
.sim-price-title {
    color: #9CA5A1;
    font-size: 0.9rem;
    margin-bottom: 6px;
}
.sim-price-value {
    color: #FFFFFF !important;
    font-size: 2.35rem;
    font-weight: 700;
    letter-spacing: -0.01em;
    line-height: 1.15;
    text-shadow: none !important;
}
.sim-price-compare {
    background-color: #1A1E1C;
    border-top: 1px solid #262C29;
    margin: 14px -16px -18px -16px;
    padding: 11px 14px;
    border-bottom-left-radius: 9px;
    border-bottom-right-radius: 9px;
    color: #C7D0CC;
    font-size: 0.88rem;
    line-height: 1.45;
}

/* Streamlit native bordered containers styled as #161918 cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #161918 !important;
    border: 1px solid #252B28 !important;
    border-radius: 12px !important;
    padding: 16px 18px !important;
}

/* Tabs: clean white active underline, no glow, no green/red */
.stTabs [data-baseweb="tab-list"] {
    gap: 24px;
    border-bottom: 1px solid #232826;
    background-color: transparent;
    padding-bottom: 0px;
}
.stTabs [data-baseweb="tab"] {
    background-color: transparent !important;
    color: #8A938F !important;
    font-weight: 500;
    font-size: 0.96rem;
    padding: 10px 2px 12px 2px !important;
    border: none !important;
    text-shadow: none !important;
}
.stTabs [data-baseweb="tab"]:hover {
    color: #FFFFFF !important;
}
.stTabs [aria-selected="true"] {
    color: #FFFFFF !important;
    font-weight: 600 !important;
    border-bottom: 2px solid #FFFFFF !important;
    text-shadow: none !important;
}
.stTabs [data-baseweb="tab-highlight"] {
    background-color: #FFFFFF !important;
    height: 2px !important;
}

/* Secondary buttons (sidebar & utility): dark matte */
.stButton > button[kind="secondary"],
.stDownloadButton > button {
    background-color: #161918 !important;
    color: #EAEFED !important;
    border: 1px solid #2D3431 !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
    transition: background-color 0.15s ease, border-color 0.15s ease;
    box-shadow: none !important;
    text-shadow: none !important;
}
.stButton > button[kind="secondary"]:hover,
.stDownloadButton > button:hover {
    background-color: #1E2321 !important;
    border-color: #46504C !important;
    color: #FFFFFF !important;
}

/* Primary CTA button ONLY: emerald green #009E49 with crisp white text */
.stButton > button[kind="primary"] {
    background-color: #009E49 !important;
    color: #FFFFFF !important;
    border: 1px solid #009E49 !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    padding: 0.6rem 1.2rem !important;
    box-shadow: none !important;
    text-shadow: none !important;
}
.stButton > button[kind="primary"]:hover {
    background-color: #00B353 !important;
    border-color: #00B353 !important;
    color: #FFFFFF !important;
}

/* Sliders: clean pure white track & thumb, zero neon glow */
div[data-baseweb="slider"] div[role="slider"] {
    background-color: #FFFFFF !important;
    border: 2px solid #FFFFFF !important;
    box-shadow: none !important;
}
div[data-baseweb="slider"] div[data-testid="stSliderThumbValue"] {
    color: #FFFFFF !important;
    background: transparent !important;
    font-weight: 600 !important;
    text-shadow: none !important;
}
div[data-baseweb="slider"] > div > div > div > div {
    background-color: #FFFFFF !important;
}
div[data-testid="stSliderTickBarMin"],
div[data-testid="stSliderTickBarMax"] {
    color: #8A938F !important;
}

/* Selectboxes & text inputs */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div,
.stTextInput input,
.stNumberInput input {
    background-color: #111413 !important;
    border-color: #2A302D !important;
    color: #FFFFFF !important;
}

/* Terminal log box inside expander */
.log-terminal {
    background-color: #0A0C0B;
    border: 1px solid #222825;
    border-radius: 8px;
    padding: 10px 12px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.76rem;
    line-height: 1.45;
    color: #C7D1CD;
    max-height: 290px;
    overflow-y: auto;
    white-space: pre-wrap;
    word-break: break-word;
}

/* Expander styling */
details[data-testid="stExpander"] {
    background-color: #141816 !important;
    border: 1px solid #242A27 !important;
    border-radius: 10px !important;
}
details[data-testid="stExpander"] summary {
    color: #EAEFED !important;
}
</style>
"""
        ),
        unsafe_allow_html=True,
    )


def format_kzt(value: float | int) -> str:
    """Format tenge amount with thin/regular thousands spacing, e.g. '8 900 ₸'."""
    return f"{int(round(value)):,}".replace(",", " ") + " ₸"


def read_sqlite_stats(db_path: Path) -> dict[str, Any]:
    """Read local SQLite cache statistics without creating an empty DB file."""
    if not db_path.exists():
        return {"exists": False}
    try:
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        queries = {
            "player_summaries_total": "SELECT COUNT(*) FROM player_summaries",
            "kz_public_profiles": "SELECT COUNT(*) FROM player_summaries WHERE loccountrycode='KZ' AND communityvisibilitystate=3",
            "owned_games_checked": "SELECT COUNT(*) FROM owned_games_status",
            "owned_games_accessible": "SELECT COUNT(*) FROM owned_games_status WHERE is_accessible=1",
            "unique_appids_owned": "SELECT COUNT(DISTINCT appid) FROM owned_games",
            "store_apps_kz_ok": "SELECT COUNT(*) FROM store_apps WHERE cc='kz' AND success=1",
            "store_apps_us_ok": "SELECT COUNT(*) FROM store_apps WHERE cc='us' AND success=1",
            "store_reviews": "SELECT COUNT(*) FROM store_reviews",
            "itad_audited": "SELECT COUNT(*) FROM itad_steam_history",
        }
        stats: dict[str, Any] = {"exists": True}
        for key, sql in queries.items():
            try:
                stats[key] = int(conn.execute(sql).fetchone()[0])
            except sqlite3.Error:
                stats[key] = 0
        conn.close()
        return stats
    except sqlite3.Error as exc:
        return {"exists": True, "error": str(exc)}


def load_app_names_from_sqlite(db_path: Path) -> dict[int, str]:
    """Optionally read appid -> game name mapping from SQLite cache for older CSV enrichment."""
    if not db_path.exists():
        return {}
    names: dict[int, str] = {}
    try:
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        rows = conn.execute("SELECT appid, raw_json FROM store_apps WHERE cc='kz' AND success=1").fetchall()
        conn.close()
        for appid, raw_json in rows:
            try:
                payload = json.loads(raw_json)
                title = payload.get("name")
                if title:
                    names[int(appid)] = str(title)
            except Exception:
                continue
    except sqlite3.Error:
        pass
    return names


def load_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def load_csv_safe(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def resolve_default_results_dir() -> Path:
    """Pick results/experiment if it has the trained MLP bundle, else synthetic_demo if available."""
    if (EXPERIMENT_DIR / "mlp_model_bundle.joblib").exists():
        return EXPERIMENT_DIR
    if (SYNTHETIC_DIR / "mlp_model_bundle.joblib").exists():
        return SYNTHETIC_DIR
    if (EXPERIMENT_DIR / "experiment_summary.json").exists():
        return EXPERIMENT_DIR
    return SYNTHETIC_DIR


def render_log_terminal(log_placeholder: Any, lines: list[str]) -> None:
    content = "\n".join(lines[-250:]) if lines else "Готово к запуску команд пайплайна..."
    log_placeholder.markdown(
        f'<div class="log-terminal">{html.escape(content)}</div>',
        unsafe_allow_html=True,
    )


def run_cli_streaming(
    cli_args: list[str],
    log_placeholder: Any,
    timeout_sec: int = 300,
    is_network_task: bool = False,
) -> tuple[int, list[str], str | None]:
    """Execute kz_steam_pricing.cli via subprocess with live stdout/stderr streaming and timeout handling."""
    cmd = [sys.executable, "-u", "-m", "kz_steam_pricing.cli", "--config", str(CONFIG_PATH), *cli_args]
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    src_str = str(SRC_DIR)
    env["PYTHONPATH"] = f"{src_str}{os.pathsep}{existing_pp}" if existing_pp else src_str
    env["PYTHONUNBUFFERED"] = "1"

    lines: list[str] = [f"$ {' '.join(cli_args)}", ""]
    render_log_terminal(log_placeholder, lines)

    start_ts = time.monotonic()
    error_hint: str | None = None

    env["LOKY_MAX_CPU_COUNT"] = "1"
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )

    except OSError as exc:
        lines.append(f"[ERROR] Не удалось запустить процесс: {exc}")
        render_log_terminal(log_placeholder, lines)
        return 1, lines, f"Ошибка запуска процесса: {exc}"

    assert proc.stdout is not None
    try:
        for raw_line in proc.stdout:
            elapsed = time.monotonic() - start_ts
            clean_line = raw_line.rstrip("\r\n")
            lines.append(clean_line)
            render_log_terminal(log_placeholder, lines)
            if elapsed > timeout_sec:
                proc.kill()
                lines.append(f"\n[TIMEOUT] Превышен лимит ожидания ({timeout_sec} сек). Процесс остановлен.")
                render_log_terminal(log_placeholder, lines)
                if is_network_task:
                    error_hint = (
                        f"Сетевой таймаут при сборе данных из Steam API ({timeout_sec} сек). "
                        "Уже загруженные данные сохранены в SQLite — можно безопасно повторить запуск для докачки."
                    )
                else:
                    error_hint = f"Превышено время выполнения команды ({timeout_sec} сек)."
                return 124, lines, error_hint

        ret_code = proc.wait(timeout=max(1, int(timeout_sec - (time.monotonic() - start_ts))))
    except subprocess.TimeoutExpired:
        proc.kill()
        lines.append(f"\n[TIMEOUT] Превышен лимит ожидания ({timeout_sec} сек).")
        render_log_terminal(log_placeholder, lines)
        error_hint = (
            f"Сетевой таймаут Steam API ({timeout_sec} сек). Прогресс кэширован в SQLite."
            if is_network_task
            else f"Команда превысила таймаут ({timeout_sec} сек)."
        )
        return 124, lines, error_hint

    joined_lower = "\n".join(lines).lower()
    if ret_code != 0:
        if is_network_task and any(
            token in joined_lower
            for token in ("timeout", "timed out", "connectionerror", "max retries", "429", "http error")
        ):
            error_hint = (
                "Обнаружен сетевой таймаут или ограничение частоты запросов Steam API (rate limit / 429). "
                "Прогресс сохранен в локальной базе SQLite — повторите сбор позже."
            )
        elif "steam_api_key is required" in joined_lower:
            error_hint = (
                "Не задан ключ STEAM_API_KEY в файле .env. Создайте .env из .env.example и укажите ключ Steam Web API."
            )
        else:
            error_hint = f"Команда завершилась с кодом {ret_code}. Подробности смотрите в логах выполнения."

    lines.append(f"\n[EXIT] Код возврата: {ret_code} ({time.monotonic() - start_ts:.1f} сек)")
    render_log_terminal(log_placeholder, lines)
    return ret_code, lines, error_hint


def build_benchmark_chart(comp_df: pd.DataFrame, metric_col: str, metric_label: str) -> plt.Figure:
    """Create multi-color dark-theme bar chart comparing classical ML models vs MLPClassifier."""
    plot_df = comp_df.dropna(subset=[metric_col]).copy()
    plot_df = plot_df.sort_values(metric_col, ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(9.5, max(4.2, 0.44 * len(plot_df))), dpi=150)
    fig.patch.set_facecolor("#161918")
    ax.set_facecolor("#161918")

    colors = []
    edge_colors = []
    linewidths = []
    labels = []

    for idx, row in plot_df.iterrows():
        m_name = str(row["model"])
        is_mlp = "mlp" in m_name.lower() or "neural" in str(row.get("model_family", "")).lower()
        base_color = BAR_PALETTE[idx % len(BAR_PALETTE)]
        if is_mlp:
            colors.append("#00C261" if "activity" not in m_name.lower() else "#10B981")
            edge_colors.append("#FFFFFF")
            linewidths.append(1.8)
            labels.append(f"★ {m_name}")
        else:
            colors.append(base_color)
            edge_colors.append("#0D0F0E")
            linewidths.append(0.6)
            labels.append(m_name)

    vals = plot_df[metric_col].to_numpy(dtype=float)
    y_pos = np.arange(len(plot_df))
    bars = ax.barh(y_pos, vals, color=colors, edgecolor=edge_colors, linewidth=linewidths, height=0.68)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, color="#FFFFFF", fontsize=9)
    for tick_lbl, m_name in zip(ax.get_yticklabels(), plot_df["model"]):
        if "mlp" in str(m_name).lower():
            tick_lbl.set_fontweight("bold")

    ax.set_xlabel(metric_label, color="#DCE3E0", fontsize=9.5, labelpad=8)
    ax.set_title(
        f"Сравнение алгоритмов по метрике {metric_label} (★ — нейросеть MLPClassifier)",
        color="#FFFFFF",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )

    ax.tick_params(axis="x", colors="#A4ADA9", labelsize=8.5)
    ax.grid(axis="x", linestyle="--", alpha=0.2, color="#6B7571")
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#2C3330")

    max_v = float(np.max(vals)) if len(vals) > 0 else 1.0
    min_v = min(0.0, float(np.min(vals))) if len(vals) > 0 else 0.0
    span = max(max_v - min_v, 0.05)
    ax.set_xlim(min_v, max_v + 0.16 * span)

    for bar, v in zip(bars, vals):
        ax.text(
            v + 0.015 * span,
            bar.get_y() + bar.get_height() / 2.0,
            f"{v:.4f}",
            va="center",
            ha="left",
            color="#FFFFFF",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.tight_layout()
    return fig


def build_simulator_curve_chart(pred: dict[str, Any]) -> plt.Figure:
    """Render dark-theme demand probability p_bar(alpha) and proxy revenue R(alpha) curve."""
    alphas = np.asarray(pred["alpha_grid"], dtype=float)
    p_bar = np.asarray(pred["p_bar"], dtype=float)
    rev = np.asarray(pred["proxy_revenue"], dtype=float)

    fig, ax1 = plt.subplots(figsize=(6.2, 2.8), dpi=140)
    fig.patch.set_facecolor("#161918")
    ax1.set_facecolor("#161918")

    l1 = ax1.plot(alphas, p_bar, color="#38BDF8", linewidth=2.0, label="Спрос p̄(α)")
    ax1.set_xlabel("Коэффициент региональной адаптации α", color="#B8C2BE", fontsize=8.5)
    ax1.set_ylabel("Вероятность p̄(α)", color="#38BDF8", fontsize=8.5)
    ax1.tick_params(axis="y", colors="#38BDF8", labelsize=8)
    ax1.tick_params(axis="x", colors="#A4ADA9", labelsize=8)
    ax1.grid(axis="both", linestyle="--", alpha=0.18, color="#6B7571")

    ax2 = ax1.twinx()
    l2 = ax2.plot(alphas, rev, color="#F59E0B", linewidth=2.0, linestyle="--", label="Прокси-выручка R(α)")
    ax2.set_ylabel("Индекс R(α)", color="#F59E0B", fontsize=8.5)
    ax2.tick_params(axis="y", colors="#F59E0B", labelsize=8)

    zone = ax1.axvspan(
        pred["alpha_reach"],
        pred["alpha_rev"],
        color="#FFFFFF",
        alpha=0.10,
        label=f"Коридор [{pred['alpha_reach']:.2f}, {pred['alpha_rev']:.2f}]",
    )
    opt_ln = ax1.axvline(pred["alpha_optimal"], color="#FFFFFF", linewidth=1.4, linestyle="-", label=f"Оптимум α={pred['alpha_optimal']:.2f}")
    sw_ln = ax1.axvline(pred["steamworks_alpha"], color="#A855F7", linewidth=1.3, linestyle=":", label=f"Steamworks α={pred['steamworks_alpha']:.2f}")

    for spine in ("top",):
        ax1.spines[spine].set_visible(False)
        ax2.spines[spine].set_visible(False)
    for spine in ("left", "bottom", "right"):
        ax1.spines[spine].set_color("#2B312E")
        ax2.spines[spine].set_color("#2B312E")

    handles = list(l1) + list(l2) + [zone, opt_ln, sw_ln]
    lbls = [h.get_label() for h in handles]
    leg = ax1.legend(
        handles,
        lbls,
        loc="upper right",
        fontsize=7.2,
        frameon=True,
        facecolor="#0D0F0E",
        edgecolor="#2A302D",
    )
    for text in leg.get_texts():
        text.set_color("#E4EBE8")

    fig.tight_layout()
    return fig


def main() -> None:
    st.set_page_config(
        page_title="KZ Steam Pricing AI",
        page_icon="🎮",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    if "results_dir_key" not in st.session_state:
        st.session_state["results_dir_key"] = (
            "experiment" if resolve_default_results_dir() == EXPERIMENT_DIR else "synthetic"
        )
    if "pipeline_logs" not in st.session_state:
        st.session_state["pipeline_logs"] = []
    if "pipeline_alert" not in st.session_state:
        st.session_state["pipeline_alert"] = None

    # ───────────────────────── SIDEBAR ─────────────────────────
    with st.sidebar:
        st.markdown(
            '<div style="font-size:1.12rem;font-weight:700;color:#FFFFFF;margin-bottom:10px;">'
            "Управление пайплайном</div>",
            unsafe_allow_html=True,
        )

        source_choice = st.radio(
            "Активный набор артефактов",
            options=["experiment", "synthetic"],
            format_func=lambda k: "Реальная БД (results/experiment)" if k == "experiment" else "Тестовый прогон (results/synthetic_demo)",
            key="results_dir_key",
        )
        active_dir = EXPERIMENT_DIR if source_choice == "experiment" else SYNTHETIC_DIR

        st.markdown('<div style="height:4px;"></div>', unsafe_allow_html=True)

        btn_check = st.button("Проверить конфигурацию", width="stretch")
        btn_init_db = st.button("Инициализировать БД", width="stretch")
        btn_collect = st.button("Собрать данные из Steam", width="stretch")
        # btn_sync_names = st.button("Обновить названия игр из Steam", width="stretch")
        btn_run_sqlite = st.button("Обучить ИИ на реальной БД", width="stretch")
        btn_run_synth = st.button("Тестовый прогон (Synthetic)", width="stretch")
        btn_export = st.button("Обновить графики и таблицы", width="stretch")

        with st.expander("Параметры сбора Steam", expanded=False):
            group_slugs_raw = st.text_input(
                "Группы Steam (через запятую)",
                value="kazakhstan",
                help="Публичные slug-имена групп Steam для поиска KZ-профилей.",
            )
            col_stage = st.selectbox(
                "Этап сбора (--stage)",
                options=["all", "profiles", "owned", "store", "itad"],
                index=0,
            )
            max_pages = st.number_input("Макс. страниц группы", min_value=1, max_value=50, value=2, step=1)
            collect_timeout = st.number_input("Таймаут (сек)", min_value=30, max_value=3600, value=300, step=30)

        any_action = any(
            [btn_check, btn_init_db, btn_collect, btn_run_sqlite, btn_run_synth, btn_export]
        )
        with st.expander("Логи выполнения", expanded=any_action or bool(st.session_state["pipeline_logs"])):
            log_placeholder = st.empty()
            render_log_terminal(log_placeholder, st.session_state["pipeline_logs"])

        if any_action:
            cmd_args: list[str] = []
            timeout_s = 300
            is_net = False
            switch_target: str | None = None
            rerun_after = False

            if btn_check:
                cmd_args = ["check-config"]
                timeout_s = 60
            elif btn_init_db:
                cmd_args = ["init-db"]
                timeout_s = 60
            elif btn_collect:
                slugs = [s.strip() for s in group_slugs_raw.split(",") if s.strip()] or ["kazakhstan"]
                cmd_args = ["collect-groups", "--max-pages", str(int(max_pages)), "--stage", col_stage]
                for slug in slugs:
                    cmd_args.extend(["--group", slug])
                timeout_s = int(collect_timeout)
                is_net = True
            #elif btn_sync_names:
            #    cmd_args = [
            #        "sync-real-dataset",
            #        "--names-only",
            #        "--recs-csv",
            #        str(EXPERIMENT_DIR / "alpha_recommendations.csv"),
            #        "--out-dir",
            #        str(EXPERIMENT_DIR),
            #    ]
            #    timeout_s = int(collect_timeout)
            #    is_net = True
            #    rerun_after = True
            elif btn_run_sqlite:
                cmd_args = ["run-sqlite", "--out-dir", str(EXPERIMENT_DIR)]
                timeout_s = 600
                switch_target = "experiment"
            elif btn_run_synth:
                cmd_args = ["run-synthetic", "--out-dir", str(SYNTHETIC_DIR)]
                timeout_s = 300
                switch_target = "synthetic"
            elif btn_export:
                summary_candidate = active_dir / "experiment_summary.json"
                if not summary_candidate.exists():
                    fallback = EXPERIMENT_DIR / "experiment_summary.json"
                    summary_candidate = fallback if fallback.exists() else (SYNTHETIC_DIR / "experiment_summary.json")
                cmd_args = [
                    "export-artifacts",
                    "--summary",
                    str(summary_candidate),
                    "--out-dir",
                    str(summary_candidate.parent),
                ]
                timeout_s = 120

            rc, out_lines, err_hint = run_cli_streaming(
                cmd_args,
                log_placeholder=log_placeholder,
                timeout_sec=timeout_s,
                is_network_task=is_net,
            )
            st.session_state["pipeline_logs"] = out_lines
            if rc == 0:
                st.session_state["pipeline_alert"] = ("success", f"Команда `{' '.join(cmd_args[:2])}` выполнена успешно.")
                if switch_target:
                    st.session_state["results_dir_key"] = switch_target
                    st.rerun()
                elif rerun_after:
                    st.rerun()
            else:
                st.session_state["pipeline_alert"] = ("error", err_hint or f"Ошибка выполнения (код {rc}).")

        if st.session_state.get("pipeline_alert"):
            kind, msg = st.session_state["pipeline_alert"]
            if kind == "success":
                st.success(msg)
            else:
                st.error(msg)

    # ───────────────────────── LOAD ARTIFACTS ─────────────────────────
    summary_path = active_dir / "experiment_summary.json"
    comp_path = active_dir / "model_comparison.csv"
    contour1_path = active_dir / "contour1_table.csv"
    clusters_path = active_dir / "cluster_profiles.csv"
    recs_path = active_dir / "alpha_recommendations.csv"
    fig_path = active_dir / "figure1_kz_pricing.png"
    bundle_path = active_dir / "mlp_model_bundle.joblib"

    summary = load_json_safe(summary_path)
    comp_df = load_csv_safe(comp_path)
    if comp_df is None and summary and summary.get("contour_1"):
        comp_df = build_model_comparison_frame(summary["contour_1"])

    contour1_df = load_csv_safe(contour1_path)
    clusters_df = load_csv_safe(clusters_path)
    recs_df = load_csv_safe(recs_path)
    db_stats = read_sqlite_stats(SQLITE_DB_PATH)

    # If active dir lacks MLP bundle (e.g., pre-MLP experiment dir), note it and optionally locate fallback bundle.
    active_bundle: dict[str, Any] | None = None
    bundle_origin_label = "Реальная БД" if active_dir == EXPERIMENT_DIR else "Synthetic"
    if bundle_path.exists():
        try:
            active_bundle = load_mlp_bundle(bundle_path)
        except Exception:
            active_bundle = None
    else:
        alt_dir = SYNTHETIC_DIR if active_dir == EXPERIMENT_DIR else EXPERIMENT_DIR
        alt_bundle_path = alt_dir / "mlp_model_bundle.joblib"
        if alt_bundle_path.exists():
            try:
                active_bundle = load_mlp_bundle(alt_bundle_path)
                bundle_origin_label = "Synthetic (резерв)" if alt_dir == SYNTHETIC_DIR else "Реальная БД (резерв)"
            except Exception:
                active_bundle = None

    # ───────────────────────── HEADER ─────────────────────────
    mode_tag = "Синтетический прогон" if (summary and summary.get("is_synthetic_demo")) else "Эмпирический набор КЗ"
    st.markdown(
        _clean_html(
            f"""
<div class="app-header">
<h1 class="app-title">KZ Steam Pricing AI</h1>
{STEAM_ICON_SVG}
<span class="app-subtitle-pill">{html.escape(mode_tag)} · {html.escape(str(active_dir))}</span>
</div>
"""
        ),
        unsafe_allow_html=True,
    )

    # ───────────────────────── TOP METRIC CARDS ─────────────────────────
    if db_stats.get("exists") and not db_stats.get("error"):
        db_games_val = f"{db_stats.get('store_apps_kz_ok', 0):,}".replace(",", " ")
        db_pill = f"KZ: {db_stats.get('kz_public_profiles', 0):,}".replace(",", " ")
        db_sub = f"Уникальных AppID: {db_stats.get('unique_appids_owned', 0):,}".replace(",", " ")
    else:
        if summary and summary.get("counts"):
            c = summary["counts"]
            total_games = (
                int(c.get("calibration_paid_games", 0))
                + int(c.get("target_train_games", 0))
                + int(c.get("target_test_games", 0))
            )
            db_games_val = f"{total_games:,}".replace(",", " ")
            db_pill = "SQLite нет"
            db_sub = f"Игроков в выборке: {c.get('eligible_players', 0):,}".replace(",", " ")
        else:
            db_games_val = "0"
            db_pill = "Не создана"
            db_sub = "Нажмите «Инициализировать БД»"

    mlp_row: dict[str, Any] | None = None
    best_classic_acc: float | None = None
    best_classic_f1: float | None = None
    if comp_df is not None and not comp_df.empty:
        mlp_mask = comp_df["model"].astype(str).str.contains("MLP", case=False, na=False)
        mlp_rows = comp_df[mlp_mask]
        classic_rows = comp_df[~mlp_mask]
        if not mlp_rows.empty:
            best_mlp_idx = mlp_rows["roc_auc"].astype(float).idxmax()
            mlp_row = mlp_rows.loc[best_mlp_idx].to_dict()
        if not classic_rows.empty:
            if "accuracy" in classic_rows.columns and classic_rows["accuracy"].notna().any():
                best_classic_acc = float(classic_rows["accuracy"].dropna().max())
            if "f1_score" in classic_rows.columns and classic_rows["f1_score"].notna().any():
                best_classic_f1 = float(classic_rows["f1_score"].dropna().max())

    if mlp_row is None and active_bundle and active_bundle.get("metrics"):
        mlp_row = active_bundle["metrics"]

    if active_bundle is not None:
        arch = active_bundle.get("architecture", {})
        layers_str = "×".join(str(x) for x in arch.get("hidden_layer_sizes", [64, 32]))
        nn_status_pill = "Обучена"
        nn_sub = f"Слои ({layers_str}), {arch.get('activation', 'relu').upper()} · {bundle_origin_label}"
    else:
        nn_status_pill = "Не обучена"
        nn_sub = "Запустите обучение в боковой панели"

    if mlp_row and pd.notna(mlp_row.get("accuracy")):
        acc_val = float(mlp_row["accuracy"])
        acc_str = f"{acc_val * 100:.1f}%"
        if best_classic_acc is not None:
            delta_acc = (acc_val - best_classic_acc) * 100.0
            acc_pill = f"{delta_acc:+.2f}% vs ML"
        else:
            acc_pill = "MLP"
        acc_sub = f"ROC-AUC: {float(mlp_row.get('roc_auc', 0.0)):.4f}"
    else:
        acc_str = "—"
        acc_pill = "Нет данных"
        acc_sub = "Обучите модель для расчёта"

    if mlp_row and pd.notna(mlp_row.get("f1_score")):
        f1_val = float(mlp_row["f1_score"])
        f1_str = f"{f1_val:.3f}"
        if best_classic_f1 is not None:
            delta_f1 = f1_val - best_classic_f1
            f1_pill = f"{delta_f1:+.3f} vs ML"
        else:
            f1_pill = "MLP"
        f1_sub = f"PR-AUC: {float(mlp_row.get('pr_auc', 0.0)):.4f}"
    else:
        f1_str = "—"
        f1_pill = "Нет данных"
        f1_sub = "Обучите модель для расчёта"

    mc1, mc2, mc3, mc4 = st.columns(4)
    cards = [
        (mc1, "Игр в БД SQLite", db_games_val, db_pill, db_sub, False),
        (mc2, "Нейросеть", "MLPClassifier", nn_status_pill, nn_sub, True),
        (mc3, "Accuracy", acc_str, acc_pill, acc_sub, False),
        (mc4, "F1-Score", f1_str, f1_pill, f1_sub, False),
    ]
    for col, label, val, pill, sub, is_compact in cards:
        val_cls = "metric-value metric-value-compact" if is_compact else "metric-value"
        col.markdown(
            _clean_html(
                f"""
<div class="metric-card">
<div class="metric-card-top">
<span class="metric-label">{html.escape(label)}</span>
<span class="metric-pill">{html.escape(pill)}</span>
</div>
<div class="{val_cls}">{html.escape(val)}</div>
<div class="metric-sub">{html.escape(sub)}</div>
</div>
"""
            ),
            unsafe_allow_html=True,
        )

    st.markdown('<div style="height:14px;"></div>', unsafe_allow_html=True)

    # ───────────────────────── FOUR MAIN TABS ─────────────────────────
    tab_bench, tab_sim, tab_recs, tab_viz = st.tabs(
        [
            "Бенчмарк ИИ: Классический ML vs Нейросеть",
            "Живой ИИ-симулятор цены (Inference)",
            "Ценовые рекомендации (Alpha)",
            "Визуализация",
        ]
    )

    # ─────────── TAB 1: BENCHMARK ───────────
    with tab_bench:
        st.markdown('<div style="height:8px;"></div>', unsafe_allow_html=True)
        if comp_df is None or comp_df.empty:
            st.info(
                "Таблица `model_comparison.csv` не найдена в выбранной папке. "
                "Нажмите «Тестовый прогон (Synthetic)» или «Обучить ИИ на реальной БД» в боковой панели."
            )
        else:
            col_chart, col_arch = st.columns([1.65, 1.0], gap="large")

            with col_chart:
                with st.container(border=True):
                    st.markdown('<div class="card-heading">Сравнение качества моделей</div>', unsafe_allow_html=True)
                    metric_options = {
                        "ROC-AUC": "roc_auc",
                        "PR-AUC": "pr_auc",
                        "Accuracy": "accuracy",
                        "F1-Score": "f1_score",
                        "Brier Skill Score (BSS)": "brier_skill_score",
                    }
                    available_opts = {
                        k: v for k, v in metric_options.items() if v in comp_df.columns and comp_df[v].notna().any()
                    }
                    selected_label = st.selectbox(
                        "Метрика для диаграммы",
                        options=list(available_opts.keys()),
                        index=0,
                        key="bench_metric_select",
                    )
                    fig_bench = build_benchmark_chart(comp_df, available_opts[selected_label], selected_label)
                    st.pyplot(fig_bench, width="stretch")
                    plt.close(fig_bench)

            with col_arch:
                with st.container(border=True):
                    st.markdown('<div class="card-heading">Архитектура нейросети</div>', unsafe_allow_html=True)
                    arch_info = (active_bundle or {}).get("architecture") or (summary or {}).get("mlp_summary", {}).get("architecture", {})
                    hl = arch_info.get("hidden_layer_sizes", [64, 32])
                    act_fn = arch_info.get("activation", "relu")
                    max_it = arch_info.get("max_iter", 500)
                    n_it = arch_info.get("n_iter_", "—")
                    n_feats = len(active_bundle["feature_names"]) if active_bundle else "—"

                    st.markdown(
                        _clean_html(
                            f"""
<div style="color:#C8D1CE;font-size:0.9rem;line-height:1.6;">
<p style="margin-bottom:10px;">
Многослойный перцептрон <code>MLPClassifier</code> интегрирован в
<code>sklearn.pipeline.Pipeline</code> со стандартизацией признаков
<code>StandardScaler()</code> для корректного масштабирования ценовых и числовых фич.
</p>
<ul style="padding-left:18px;margin-bottom:12px;">
<li><b>Скрытые слои:</b> <code>{tuple(hl)}</code></li>
<li><b>Активация:</b> <code>{html.escape(str(act_fn))}</code></li>
<li><b>Early Stopping:</b> <code>True</code> (max_iter={max_it})</li>
<li><b>Воспроизводимость:</b> <code>random_state=42</code></li>
<li><b>Входных признаков:</b> <code>{n_feats}</code></li>
<li><b>Эпох обучения:</b> <code>{n_it}</code></li>
</ul>
</div>
"""
                        ),
                        unsafe_allow_html=True,
                    )
                    if summary and summary.get("logreg_lrt"):
                        lrt = summary["logreg_lrt"]
                        st.markdown(
                            _clean_html(
                                f"""
<div style="background:#0D0F0E;border:1px solid #252B28;border-radius:8px;padding:12px 14px;font-size:0.84rem;color:#B8C2BE;">
<div style="color:#FFFFFF;font-weight:600;margin-bottom:4px;">Проверка гетерогенности сегментов (LRT)</div>
Статистика: <b style="color:#FFFFFF;">{float(lrt.get('lrt_stat', 0.0)):.2f}</b>
(df={int(lrt.get('df', 0))}, p={float(lrt.get('p_value', 1.0)):.2e})
</div>
"""
                            ),
                            unsafe_allow_html=True,
                        )

            st.markdown('<div style="height:12px;"></div>', unsafe_allow_html=True)
            with st.container(border=True):
                st.markdown('<div class="card-heading">Сводная таблица метрик (model_comparison.csv)</div>', unsafe_allow_html=True)
                display_comp = comp_df.copy()
                rename_map = {
                    "model": "Модель",
                    "model_family": "Семейство",
                    "accuracy": "Accuracy",
                    "f1_score": "F1-Score",
                    "roc_auc": "ROC-AUC",
                    "pr_auc": "PR-AUC",
                    "brier_score": "Brier Score",
                    "brier_skill_score": "BSS",
                    "log_loss": "Log-Loss",
                    "decision_threshold": "Порог F1",
                }
                keep_cols = [c for c in rename_map if c in display_comp.columns]
                display_comp = display_comp[keep_cols].rename(columns=rename_map)

                def _highlight_mlp(row: pd.Series) -> list[str]:
                    is_mlp = "mlp" in str(row.get("Модель", "")).lower()
                    bg = "background-color: #1C2822; font-weight: 600;" if is_mlp else ""
                    return [bg] * len(row)

                fmt_dict = {
                    col: "{:.4f}"
                    for col in ("Accuracy", "F1-Score", "ROC-AUC", "PR-AUC", "Brier Score", "BSS", "Log-Loss", "Порог F1")
                    if col in display_comp.columns
                }
                st.dataframe(
                    display_comp.style.apply(_highlight_mlp, axis=1).format(fmt_dict, na_rep="—"),
                    width="stretch",
                    hide_index=True,
                )

            st.markdown('<div style="height:12px;"></div>', unsafe_allow_html=True)
            c_seg, c_c1 = st.columns(2, gap="large")
            with c_seg:
                with st.container(border=True):
                    st.markdown('<div class="card-heading">Профили поведенческих сегментов (cluster_profiles.csv)</div>', unsafe_allow_html=True)
                    if clusters_df is not None and not clusters_df.empty:
                        st.dataframe(clusters_df, width="stretch", hide_index=True)
                    else:
                        st.caption("Файл `cluster_profiles.csv` отсутствует.")

            with c_c1:
                with st.container(border=True):
                    st.markdown('<div class="card-heading">Детальная таблица Контура 1 (contour1_table.csv)</div>', unsafe_allow_html=True)
                    if contour1_df is not None and not contour1_df.empty:
                        st.dataframe(contour1_df, width="stretch", hide_index=True)
                    else:
                        st.caption("Файл `contour1_table.csv` отсутствует.")

    # ─────────── TAB 2: LIVE AI PRICE SIMULATOR ───────────
    with tab_sim:
        st.markdown('<div style="height:8px;"></div>', unsafe_allow_html=True)
        if active_bundle is None:
            st.warning(
                "Файл обученной нейросети `mlp_model_bundle.joblib` не найден. "
                "Запустите «Тестовый прогон (Synthetic)» или «Обучить ИИ на реальной БД» в боковой панели."
            )
        else:
            defaults = active_bundle.get("defaults", {})
            col_form, col_out = st.columns([1.0, 1.05], gap="large")

            with col_form:
                with st.container(border=True):
                    st.markdown('<div class="card-heading">Параметры игры</div>', unsafe_allow_html=True)

                    price_usd = st.slider(
                        "Базовая цена (USD)",
                        min_value=1.99,
                        max_value=69.99,
                        value=29.99,
                        step=1.0,
                        format="$%.2f",
                    )

                    genre_name = st.selectbox(
                        "Жанр / Категория",
                        options=list(GENRE_PRESETS.keys()),
                        index=0,
                    )
                    preset = GENRE_PRESETS[genre_name]

                    discount_pct = st.slider(
                        "Средняя глубина скидки",
                        min_value=0,
                        max_value=90,
                        value=30,
                        step=5,
                        format="%d%%",
                    )

                    with st.expander("Дополнительные признаки модели", expanded=False):
                        is_indie = st.checkbox(
                            "Инди-проект (is_indie)",
                            value=bool(preset["is_indie"]),
                        )
                        reviews_total = st.number_input(
                            "Количество отзывов в Steam",
                            min_value=50,
                            max_value=500000,
                            value=int(preset["reviews_total"]),
                            step=250,
                        )
                        positive_ratio = st.slider(
                            "Доля положительных отзывов",
                            min_value=0.40,
                            max_value=0.99,
                            value=float(preset["positive_ratio"]),
                            step=0.01,
                            format="%.2f",
                        )
                        game_age_years = st.slider(
                            "Возраст релиза (лет)",
                            min_value=0.0,
                            max_value=10.0,
                            value=float(preset["game_age_years"]),
                            step=0.5,
                        )
                        in_bundles = st.checkbox(
                            "Участвовала в бандлах (in_bundles)",
                            value=bool(preset["in_bundles"]),
                        )

                    st.markdown('<div style="height:6px;"></div>', unsafe_allow_html=True)
                    calc_clicked = st.button(
                        "Рассчитать цену с помощью нейросети",
                        type="primary",
                        width="stretch",
                    )

            # Always compute current prediction on button click or initial load so the right panel is live and ready.
            if calc_clicked or "sim_prediction" not in st.session_state:
                st.session_state["sim_prediction"] = predict_game_pricing_with_mlp(
                    bundle=active_bundle,
                    price_usd=float(price_usd),
                    is_indie=bool(is_indie),
                    hist_max_discount_pct=float(discount_pct) / 100.0,
                    reviews_total=int(reviews_total),
                    positive_ratio=float(positive_ratio),
                    game_age_years=float(game_age_years),
                    in_bundles=bool(in_bundles),
                    steamworks_tiers_csv=STEAMWORKS_TIERS_PATH,
                )

            pred = st.session_state["sim_prediction"]
            diff_pct = float(pred["diff_vs_steamworks_pct"])
            if diff_pct < -0.5:
                diff_phrase = f"({diff_pct:.1f}% выгоднее для рынка КЗ)"
            elif diff_pct > 0.5:
                diff_phrase = f"({diff_pct:+.1f}% выше стандарта Steamworks)"
            else:
                diff_phrase = "(соответствует стандарту Steamworks)"

            with col_out:
                with st.container(border=True):
                    st.markdown(
                        '<div class="card-heading">Прогноз нейросети MLPClassifier</div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        _clean_html(
                            f"""
<div class="sim-label">Предсказанный сегмент</div>
<div class="sim-val-lg">{html.escape(pred['predicted_segment'])}</div>
<div class="sim-label">Оптимальный коэффициент Alpha</div>
<div class="sim-val-lg">
{pred['alpha_optimal']:.2f}
<span style="font-size:0.88rem;font-weight:400;color:#8E9794;margin-left:8px;">
коридор [{pred['alpha_reach']:.2f} – {pred['alpha_rev']:.2f}]
</span>
</div>
<div class="sim-price-box">
<div class="sim-price-title">Рекомендованная цена (KZT)</div>
<div class="sim-price-value">{format_kzt(pred['recommended_kzt'])}</div>
<div style="font-size:0.8rem;color:#8A938F;margin-top:4px;">
Диапазон компромисса: {format_kzt(pred['kzt_reach'])} – {format_kzt(pred['kzt_rev'])}
· Прямая конвертация USD: {format_kzt(pred['direct_usd_kzt'])}
</div>
<div class="sim-price-compare">
Стандарт Steamworks: <b style="color:#FFFFFF;">{format_kzt(pred['steamworks_kzt'])}</b><br/>
{html.escape(diff_phrase)}
</div>
</div>
"""
                        ),
                        unsafe_allow_html=True,
                    )

                    fig_sim = build_simulator_curve_chart(pred)
                    st.pyplot(fig_sim, width="stretch")
                    plt.close(fig_sim)

                    seg_df = pd.DataFrame(pred["segment_breakdown"])
                    if not seg_df.empty:
                        seg_view = seg_df[["label", "weight", "engagement_prob"]].rename(
                            columns={
                                "label": "Сегмент аудитории КЗ",
                                "weight": "Доля сегмента",
                                "engagement_prob": "Вероятность вовлечения",
                            }
                        )
                        st.dataframe(
                            seg_view.style.format(
                                {"Доля сегмента": "{:.1%}", "Вероятность вовлечения": "{:.2%}"}
                            ),
                            width="stretch",
                            hide_index=True,
                        )

    # ─────────── TAB 3: ALPHA RECOMMENDATIONS ───────────
    with tab_recs:
        st.markdown('<div style="height:8px;"></div>', unsafe_allow_html=True)
        if recs_df is None or recs_df.empty:
            st.info(
                "Файл `alpha_recommendations.csv` не найден. Запустите обучение или синтетический прогон в боковой панели."
            )
        else:
            work_recs = recs_df.copy()
            if "name" not in work_recs.columns:
                sql_names = load_app_names_from_sqlite(SQLITE_DB_PATH)
                work_recs.insert(
                    1,
                    "name",
                    work_recs["appid"].map(lambda a: sql_names.get(int(a), f"App {int(a)}")),
                )

            fx_rate = float((active_bundle or {}).get("fx_kzt_per_usd", 458.13))
            if "price_kzt_rec" not in work_recs.columns and {"alpha_mid", "price_usd"}.issubset(work_recs.columns):
                work_recs["price_kzt_rec"] = (
                    (work_recs["alpha_mid"] * work_recs["price_usd"] * fx_rate / 100.0).round() * 100
                ).astype(int)

            def _status(row: pd.Series) -> str:
                if row["alpha_obs"] > row["alpha_rev"]:
                    return "Завышена"
                if row["alpha_obs"] < row["alpha_reach"]:
                    return "Занижена"
                return "В коридоре"

            if {"alpha_obs", "alpha_reach", "alpha_rev"}.issubset(work_recs.columns):
                work_recs["status"] = work_recs.apply(_status, axis=1)

            with st.container(border=True):
                st.markdown('<div class="card-heading">Ценовые рекомендации по играм (alpha_recommendations.csv)</div>', unsafe_allow_html=True)
                f1, f2, f3 = st.columns([2.2, 1.1, 1.0])
                with f1:
                    search_query = st.text_input(
                        "Поиск по названию игры или AppID",
                        value="",
                        placeholder="Например: 220, Half-Life или Indie Release...",
                    )
                with f2:
                    status_filter = st.selectbox(
                        "Статус текущей цены KZT",
                        options=["Все", "В коридоре", "Завышена", "Занижена"],
                        index=0,
                    )

                filtered = work_recs
                if search_query.strip():
                    q = search_query.strip().lower()
                    mask_name = filtered["name"].astype(str).str.lower().str.contains(q, na=False)
                    mask_id = filtered["appid"].astype(str).str.contains(q, na=False)
                    filtered = filtered[mask_name | mask_id]

                if status_filter != "Все" and "status" in filtered.columns:
                    filtered = filtered[filtered["status"] == status_filter]

                with f3:
                    st.markdown('<div style="height:26px;"></div>', unsafe_allow_html=True)
                    csv_bytes = filtered.to_csv(index=False).encode("utf-8-sig")
                    st.download_button(
                        label="Скачать CSV",
                        data=csv_bytes,
                        file_name="alpha_recommendations_filtered.csv",
                        mime="text/csv",
                        width="stretch",
                    )

                st.caption(f"Показано записей: {len(filtered)} из {len(work_recs)}")
                display_cols = [
                    c
                    for c in (
                        "appid",
                        "name",
                        "price_usd",
                        "price_kzt_rec",
                        "alpha_obs",
                        "alpha_steamworks",
                        "alpha_reach",
                        "alpha_mid",
                        "alpha_rev",
                        "status",
                    )
                    if c in filtered.columns
                ]
                col_labels = {
                    "appid": "AppID",
                    "name": "Название игры",
                    "price_usd": "Цена USD",
                    "price_kzt_rec": "Реком. KZT",
                    "alpha_obs": "α факт",
                    "alpha_steamworks": "α Steamworks",
                    "alpha_reach": "α reach",
                    "alpha_mid": "α оптим.",
                    "alpha_rev": "α rev",
                    "status": "Диагноз цены",
                }
                show_df = filtered[display_cols].rename(columns=col_labels)
                st.dataframe(show_df, width="stretch", hide_index=True, height=460)

    # ─────────── TAB 4: VISUALIZATION ───────────
    with tab_viz:
        st.markdown('<div style="height:8px;"></div>', unsafe_allow_html=True)
        chosen_fig = fig_path
        if not chosen_fig.exists() and (EXPERIMENT_DIR / "figure1_kz_pricing.png").exists():
            chosen_fig = EXPERIMENT_DIR / "figure1_kz_pricing.png"

        with st.container(border=True):
            st.markdown(
                '<div class="card-heading">Итоговая визуализация ценовой чувствительности и кривых спроса</div>',
                unsafe_allow_html=True,
            )
            if chosen_fig.exists():
                st.image(
                    str(chosen_fig),
                    caption=f"График: {chosen_fig.as_posix()} — (а) наклон логита по α для поведенческих сегментов; (б) кривые спроса p̄(α) и прокси-выручки R(α).",
                    width="stretch",
                )
                st.download_button(
                    label="Скачать график (PNG)",
                    data=chosen_fig.read_bytes(),
                    file_name=chosen_fig.name,
                    mime="image/png",
                )
            else:
                st.info(
                    "График `figure1_kz_pricing.png` ещё не сгенерирован. "
                    "Нажмите «Обновить графики и таблицы» или запустите прогон пайплайна."
                )


if __name__ == "__main__":
    main()
