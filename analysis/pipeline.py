from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


class DataPipelineError(Exception):
    """Raised when dataset loading, validation, or analysis fails."""


REQUIRED_COLUMNS = [
    "Solar_Power_kW",
    "Solar_Irradiance_Wm2",
    "Battery_SOC_%",
    "Num_EVs_Charging",
    "Charging_Power_kW",
    "Charging_Duration_Min",
    "Charging_Mode",
    "Grid_Energy_Supply_kW",
    "Demand_Response",
    "Total_Demand_kW",
    "Available_Energy_kW",
]


def load_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Stage 1: Load CSV dataset and verify required columns exist."""
    path = Path(csv_path)
    if not path.exists() or not path.is_file():
        raise DataPipelineError(f"Dataset file not found at: {path}")

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise DataPipelineError(f"Failed to read CSV file: {exc}") from exc

    if df.empty:
        raise DataPipelineError("Dataset is empty (0 rows).")

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise DataPipelineError(f"Missing required columns: {', '.join(missing_cols)}")

    return df


def standardize_and_filter(
    df: pd.DataFrame,
    demand_response_flag: int = 1,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Stage 2 & 3: Standardize numeric/categorical fields and apply unique filter."""
    work = df.copy()
    initial_rows = len(work)

    numeric_cols = [c for c in REQUIRED_COLUMNS if c != "Charging_Mode"]
    conversion_failures = 0

    for col in numeric_cols:
        before_na = work[col].isna().sum()
        work[col] = pd.to_numeric(work[col], errors="coerce")
        after_na = work[col].isna().sum()
        conversion_failures += int(max(0, after_na - before_na))

    work["Charging_Mode"] = work["Charging_Mode"].astype(str).str.strip().str.lower()

    # Unique filter: Active Demand Response events (Demand_Response == 1)
    filter_description = f"Demand_Response == {demand_response_flag}"
    filtered = work[work["Demand_Response"] == demand_response_flag].copy()

    if filtered.empty:
        raise DataPipelineError(
            f"Unique filter '{filter_description}' produced 0 rows."
        )

    meta = {
        "initial_rows": int(initial_rows),
        "conversion_failures": conversion_failures,
        "filter_description": filter_description,
        "rows_after_filter": int(len(filtered)),
    }
    return filtered, meta


def clean_subset(filtered_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Stage 4: Drop genuine duplicates, handle missing/invalid values, flag outliers."""
    before_clean = len(filtered_df)
    dup_count = int(filtered_df.duplicated().sum())
    df_dedup = filtered_df.drop_duplicates().copy()

    key_metrics = ["Solar_Power_kW", "Charging_Power_kW", "Solar_Irradiance_Wm2"]
    missing_before = int(df_dedup[key_metrics].isna().sum().sum())

    # Flag physically non-negative / domain validity before dropping missing values
    invalid_mask = (
        (df_dedup["Solar_Power_kW"] < 0)
        | (df_dedup["Charging_Power_kW"] < 0)
        | (df_dedup["Solar_Irradiance_Wm2"] < 0)
        | (~df_dedup["Charging_Mode"].isin(["fast", "slow"]))
    )
    flagged_invalid = int(invalid_mask.sum())
    df_valid = df_dedup[~invalid_mask].dropna(subset=key_metrics).copy()

    if len(df_valid) < 5:
        raise DataPipelineError("Insufficient valid observations after cleaning (< 5 rows).")

    # Flag outliers via 1.5 * IQR without silently deleting valid sample rows
    outlier_flags = pd.Series(False, index=df_valid.index)
    for col in ["Solar_Power_kW", "Charging_Power_kW"]:
        q25, q75 = np.percentile(df_valid[col].to_numpy(dtype=float), [25, 75])
        iqr = q75 - q25
        low = q25 - 1.5 * iqr
        high = q75 + 1.5 * iqr
        outlier_flags = outlier_flags | (df_valid[col] < low) | (df_valid[col] > high)

    df_valid["IQR_Outlier_Flag"] = outlier_flags
    df_valid["Observation_Index"] = np.arange(1, len(df_valid) + 1)

    cleaning_summary = {
        "rows_entering_cleaning": int(before_clean),
        "duplicates_removed": dup_count,
        "missing_values_found": missing_before,
        "invalid_rows_excluded": flagged_invalid,
        "final_rows": int(len(df_valid)),
        "iqr_flagged_rows": int(outlier_flags.sum()),
        "ddof_used": 1,
        "variance_basis": "Sample variance (N - 1)",
    }
    return df_valid, cleaning_summary


def _compute_variable_stats(series: pd.Series, ddof: int = 1) -> dict[str, float | int]:
    arr = series.to_numpy(dtype=float)
    n = arr.size
    if n < 2:
        raise DataPipelineError("At least 2 observations are required for sample statistics.")

    mean_val = float(np.mean(arr))
    median_val = float(np.median(arr))
    std_val = float(np.std(arr, ddof=ddof))
    var_val = float(np.var(arr, ddof=ddof))
    q25, q75 = np.percentile(arr, [25, 75])
    iqr_val = float(q75 - q25)
    val_range = float(np.max(arr) - np.min(arr))

    # Adjusted Fisher-Pearson sample skewness
    centered = arr - mean_val
    m2 = float(np.mean(centered ** 2))
    m3 = float(np.mean(centered ** 3))
    if n > 2 and m2 > 0:
        skew_val = float((np.sqrt(n * (n - 1)) / (n - 2)) * (m3 / (m2 ** 1.5)))
    else:
        skew_val = 0.0

    low_fence = q25 - 1.5 * iqr_val
    high_fence = q75 + 1.5 * iqr_val
    outliers_n = int(np.sum((arr < low_fence) | (arr > high_fence)))

    return {
        "count": int(n),
        "mean": round(mean_val, 4),
        "median": round(median_val, 4),
        "std": round(std_val, 4),
        "variance": round(var_val, 4),
        "iqr": round(iqr_val, 4),
        "range": round(val_range, 4),
        "skewness": round(skew_val, 4),
        "iqr_outliers": outliers_n,
    }


def analyze_data(clean_df: pd.DataFrame) -> dict[str, Any]:
    """Stage 5: Compute descriptive stats, distribution metrics, correlation, and group comparison."""
    solar_stats = _compute_variable_stats(clean_df["Solar_Power_kW"], ddof=1)
    charging_stats = _compute_variable_stats(clean_df["Charging_Power_kW"], ddof=1)

    irr = clean_df["Solar_Irradiance_Wm2"].to_numpy(dtype=float)
    sol = clean_df["Solar_Power_kW"].to_numpy(dtype=float)
    if np.std(irr, ddof=1) == 0 or np.std(sol, ddof=1) == 0:
        pearson_r = None
    else:
        pearson_r = round(float(np.corrcoef(irr, sol)[0, 1]), 4)

    groups_summary = []
    for mode_name, grp in clean_df.groupby("Charging_Mode"):
        s_arr = grp["Solar_Power_kW"].to_numpy(dtype=float)
        c_arr = grp["Charging_Power_kW"].to_numpy(dtype=float)
        groups_summary.append({
            "group": mode_name,
            "n": int(len(grp)),
            "solar_mean_kw": round(float(np.mean(s_arr)), 4),
            "solar_std_kw": round(float(np.std(s_arr, ddof=1)), 4),
            "charging_mean_kw": round(float(np.mean(c_arr)), 4),
            "charging_std_kw": round(float(np.std(c_arr, ddof=1)), 4),
        })

    return {
        "solar_power_kw": solar_stats,
        "charging_power_kw": charging_stats,
        "pearson_r_irradiance_vs_solar": pearson_r,
        "groups": groups_summary,
    }


def generate_visualizations(
    clean_df: pd.DataFrame,
    output_dir: str | Path = "outputs",
) -> dict[str, str]:
    """Stage 6 & 8: Generate 3 static graphs (PNG) and 2 interactive/playable animations (HTML)."""
    out_path = Path(output_dir)
    static_dir = out_path / "static"
    anim_dir = out_path / "animations"
    static_dir.mkdir(parents=True, exist_ok=True)
    anim_dir.mkdir(parents=True, exist_ok=True)

    # Static Graph 1: Histogram of Solar Power (kW)
    fig1, ax1 = plt.subplots(figsize=(7, 4.2))
    ax1.hist(clean_df["Solar_Power_kW"], bins=18, edgecolor="black", alpha=0.8)
    ax1.set_title("Solar Power Distribution (Active Demand Response)")
    ax1.set_xlabel("Solar Power (kW)")
    ax1.set_ylabel("Observation Count")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    fig1.tight_layout()
    hist_path = static_dir / "solar_power_hist.png"
    fig1.savefig(hist_path, dpi=150)
    plt.close(fig1)

    # Static Graph 2: Boxplot of Charging Power (kW) by Charging Mode
    fig2, ax2 = plt.subplots(figsize=(7, 4.2))
    modes = ["slow", "fast"]
    data_by_mode = [
        clean_df.loc[clean_df["Charging_Mode"] == m, "Charging_Power_kW"].to_numpy(dtype=float)
        for m in modes
    ]
    ax2.boxplot(data_by_mode, tick_labels=["Slow Mode", "Fast Mode"], patch_artist=True)
    ax2.set_title("EV Charging Power by Charging Mode")
    ax2.set_xlabel("Charging Mode")
    ax2.set_ylabel("Charging Power (kW)")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    fig2.tight_layout()
    box_path = static_dir / "charging_mode_boxplot.png"
    fig2.savefig(box_path, dpi=150)
    plt.close(fig2)

    # Static Graph 3: Scatter Plot of Solar Irradiance vs. Solar Power
    fig3, ax3 = plt.subplots(figsize=(7, 4.2))
    ax3.scatter(
        clean_df["Solar_Irradiance_Wm2"],
        clean_df["Solar_Power_kW"],
        alpha=0.65,
        s=24,
    )
    ax3.set_title("Solar Irradiance vs. Solar Power")
    ax3.set_xlabel("Solar Irradiance (W/m^2)")
    ax3.set_ylabel("Solar Power (kW)")
    ax3.grid(True, linestyle="--", alpha=0.4)
    fig3.tight_layout()
    scatter_path = static_dir / "irradiance_solar_scatter.png"
    fig3.savefig(scatter_path, dpi=150)
    plt.close(fig3)

    # Animation 1 (Plotly): Cumulative observation progression of mean Solar Power (kW)
    cum_df = clean_df[["Observation_Index", "Solar_Power_kW", "Charging_Mode"]].copy()
    cum_df["Cumulative_Mean_Solar_kW"] = cum_df["Solar_Power_kW"].expanding().mean()
    # Sample every 10 observations for smooth frame playback
    step_df = cum_df.iloc[::10].copy()
    fig_anim1 = px.scatter(
        step_df,
        x="Observation_Index",
        y="Cumulative_Mean_Solar_kW",
        animation_frame="Observation_Index",
        color="Charging_Mode",
        range_y=[0, max(55, float(step_df["Cumulative_Mean_Solar_kW"].max()) * 1.15)],
        title="Cumulative Mean Solar Power Across Filtered Observations",
        labels={
            "Observation_Index": "Filtered Observation Index (#)",
            "Cumulative_Mean_Solar_kW": "Cumulative Mean Solar Power (kW)",
        },
    )
    anim1_path = anim_dir / "cumulative_solar_animation.html"
    fig_anim1.write_html(str(anim1_path), include_plotlyjs="cdn", auto_play=False)

    # Animation 2 (Plotly): Charging Power distribution progression across EV count bins
    ev_df = clean_df.copy()
    ev_df["EV_Load_Tier"] = pd.cut(
        ev_df["Num_EVs_Charging"],
        bins=[-1, 3, 6, 10],
        labels=["Low EVs (0-3)", "Moderate EVs (4-6)", "High EVs (7+)"],
    ).astype(str)
    fig_anim2 = go.Figure()
    tiers = ["Low EVs (0-3)", "Moderate EVs (4-6)", "High EVs (7+)"]
    for t in tiers:
        sub_t = ev_df[ev_df["EV_Load_Tier"] == t]["Charging_Power_kW"]
        fig_anim2.add_trace(go.Histogram(x=sub_t, name=t, visible=(t == tiers[0])))

    frames = []
    for t in tiers:
        sub_t = ev_df[ev_df["EV_Load_Tier"] == t]["Charging_Power_kW"]
        frames.append(go.Frame(data=[go.Histogram(x=sub_t)], name=t))
    fig_anim2.frames = frames
    fig_anim2.update_layout(
        title="Charging Power Distribution Across EV Load Tiers",
        xaxis_title="Charging Power (kW)",
        yaxis_title="Count",
        updatemenus=[{
            "type": "buttons",
            "showactive": False,
            "buttons": [
                {"label": "Play", "method": "animate", "args": [None, {"frame": {"duration": 700, "redraw": True}, "fromcurrent": True}]},
                {"label": "Pause", "method": "animate", "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}]},
            ],
        }],
    )
    anim2_path = anim_dir / "ev_tier_charging_animation.html"
    fig_anim2.write_html(str(anim2_path), include_plotlyjs="cdn", auto_play=False)

    return {
        "hist_png": str(hist_path),
        "box_png": str(box_path),
        "scatter_png": str(scatter_path),
        "anim1_html": str(anim1_path),
        "anim2_html": str(anim2_path),
    }


def run_full_pipeline(
    csv_path: str | Path = "data/PV_EV_Charging_Dataset.csv",
    output_dir: str | Path = "outputs",
) -> dict[str, Any]:
    """Execute Stages 1-8 and save cleaned subset + summary JSON."""
    raw_df = load_dataset(csv_path)
    filtered_df, filter_meta = standardize_and_filter(raw_df, demand_response_flag=1)
    clean_df, cleaning_summary = clean_subset(filtered_df)
    stats = analyze_data(clean_df)
    artifacts = generate_visualizations(clean_df, output_dir=output_dir)

    out_path = Path(output_dir)
    tables_dir = out_path / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    cleaned_csv_path = tables_dir / "cleaned_subset.csv"
    clean_df.to_csv(cleaned_csv_path, index=False)

    report = {
        "topic_id": "REN-03",
        "project_title": "Solar PV Generation and EV Charging Behavior Under Active Demand Response",
        "filter_meta": filter_meta,
        "cleaning_summary": cleaning_summary,
        "statistics": stats,
        "artifacts": {**artifacts, "cleaned_csv": str(cleaned_csv_path)},
        "preview_rows": clean_df.head(10).to_dict(orient="records"),
    }

    summary_json_path = tables_dir / "analysis_summary.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report