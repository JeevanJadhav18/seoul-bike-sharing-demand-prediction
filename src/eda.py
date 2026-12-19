"""Exploratory Data Analysis (EDA) plotting and summary statistics module."""

from pathlib import Path
from typing import Dict, List

import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    DEW_POINT_COL,
    FIGURES_DIR,
    FUNCTIONING_DAY_COL,
    HOLIDAY_COL,
    HOUR_COL,
    HUMIDITY_COL,
    RAINFALL_COL,
    SEASONS_COL,
    SNOWFALL_COL,
    SOLAR_RADIATION_COL,
    TARGET_COL,
    TEMPERATURE_COL,
    VALID_SEASONS,
    VISIBILITY_COL,
    WIND_SPEED_COL,
)
from src.preprocessing import estimate_relative_humidity_magnus

# Consistent visual theme across all charts
SEASON_PALETTE = {
    "Winter": "#4C78A8",
    "Spring": "#54A24B",
    "Summer": "#E45756",
    "Autumn": "#F58518",
}
PRIMARY_COLOR = "#2B5C8F"
ACCENT_COLOR = "#E45756"
NEUTRAL_COLOR = "#7F8C8D"


def configure_style() -> None:
    """Apply a clean, consistent publication-style plotting theme."""
    sns.set_theme(style="whitegrid", context="notebook", palette="deep")
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 150,
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _save_fig(fig: plt.Figure, filename: str, output_dir: Path, show: bool = False) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    if not show:
        plt.close(fig)
    return path


def plot_demand_distribution(
    df: pd.DataFrame, output_dir: Path = FIGURES_DIR, show: bool = False
) -> Path:
    """Plot raw, operational-only, and log1p-transformed bike rental demand."""
    configure_style()
    op = df[df[FUNCTIONING_DAY_COL] == "Yes"][TARGET_COL]
    raw_all = df[TARGET_COL]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    sns.histplot(raw_all, bins=40, kde=True, color=PRIMARY_COLOR, alpha=0.65, ax=axes[0], label="All hours (n=8,760)")
    sns.histplot(op, bins=40, kde=False, color=ACCENT_COLOR, alpha=0.25, ax=axes[0], label="Operational only")
    axes[0].axvline(raw_all.mean(), color="#1B2631", linestyle="--", linewidth=1.6, label=f"Mean: {raw_all.mean():.1f}")
    axes[0].axvline(raw_all.median(), color="#D35400", linestyle=":", linewidth=1.8, label=f"Median: {raw_all.median():.1f}")
    axes[0].set_title("Rented Bike Count Distribution")
    axes[0].set_xlabel("Rented Bike Count (per hour)")
    axes[0].set_ylabel("Frequency")
    axes[0].legend(fontsize=8.5)

    sns.histplot(np.log1p(op), bins=40, kde=True, color="#2E8B57", alpha=0.7, ax=axes[1])
    axes[1].set_title("log(1 + Rented Bike Count) — Operational Hours")
    axes[1].set_xlabel("log1p(Rented Bike Count)")
    axes[1].set_ylabel("Frequency")
    axes[1].text(
        0.03,
        0.92,
        f"Raw skew: {raw_all.skew():.2f}\nOp. raw skew: {op.skew():.2f}\nOp. log1p skew: {np.log1p(op).skew():.2f}",
        transform=axes[1].transAxes,
        va="top",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CBD5E1"),
    )

    fig.suptitle("Seoul Bike Sharing — Demand Distribution", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_fig(fig, "01_demand_distribution.png", output_dir, show=show)


def plot_hourly_patterns(
    df: pd.DataFrame, output_dir: Path = FIGURES_DIR, show: bool = False
) -> Path:
    """Plot hourly demand patterns: overall, weekday vs weekend, and by season."""
    configure_style()
    op = df[df[FUNCTIONING_DAY_COL] == "Yes"].copy()
    op["DayType"] = np.where(op["IsWeekend"] == 1, "Weekend", "Weekday")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))

    # Weekday vs Weekend + overall
    hourly_all = op.groupby(HOUR_COL)[TARGET_COL].mean()
    hourly_dt = op.groupby(["DayType", HOUR_COL])[TARGET_COL].mean().reset_index()

    sns.lineplot(
        data=hourly_dt,
        x=HOUR_COL,
        y=TARGET_COL,
        hue="DayType",
        marker="o",
        linewidth=2.3,
        palette={"Weekday": PRIMARY_COLOR, "Weekend": ACCENT_COLOR},
        ax=axes[0],
    )
    axes[0].plot(
        hourly_all.index,
        hourly_all.values,
        color="#34495E",
        linestyle="--",
        linewidth=1.5,
        label="Overall Operational Mean",
    )
    axes[0].set_title("Hourly Demand: Weekday vs Weekend (Operational)")
    axes[0].set_xlabel("Hour of Day (0–23)")
    axes[0].set_ylabel("Mean Rented Bikes / Hour")
    axes[0].set_xticks(range(0, 24, 2))
    axes[0].legend(fontsize=8.5)

    # By Season
    hourly_season = op.groupby([SEASONS_COL, HOUR_COL])[TARGET_COL].mean().reset_index()
    sns.lineplot(
        data=hourly_season,
        x=HOUR_COL,
        y=TARGET_COL,
        hue=SEASONS_COL,
        hue_order=VALID_SEASONS,
        palette=SEASON_PALETTE,
        marker="o",
        markersize=4.5,
        linewidth=2.0,
        ax=axes[1],
    )
    axes[1].set_title("Hourly Demand Profile by Season (Operational)")
    axes[1].set_xlabel("Hour of Day (0–23)")
    axes[1].set_ylabel("Mean Rented Bikes / Hour")
    axes[1].set_xticks(range(0, 24, 2))
    axes[1].legend(title="Season", fontsize=8.5)

    fig.suptitle("Hourly Bike Rental Patterns", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_fig(fig, "02_hourly_patterns.png", output_dir, show=show)


def plot_daily_and_monthly_demand(
    df: pd.DataFrame,
    split_date: pd.Timestamp | None = None,
    output_dir: Path = FIGURES_DIR,
    show: bool = False,
) -> Path:
    """Plot full-year daily trend (with optional split cutoff), day-of-week, and monthly demand."""
    configure_style()
    daily = df.groupby("Date_parsed")[TARGET_COL].mean().reset_index()
    daily["Rolling7"] = daily[TARGET_COL].rolling(7, center=True).mean()

    op = df[df[FUNCTIONING_DAY_COL] == "Yes"].copy()
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow = op.groupby("DayName")[TARGET_COL].mean().reindex(day_order)

    op["YearMonth"] = op["Date_parsed"].dt.to_period("M").astype(str)
    monthly = op.groupby("YearMonth")[TARGET_COL].mean().reset_index()

    fig = plt.figure(figsize=(14, 8.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.0])

    # Top panel spans both columns: full-year daily trend
    ax_top = fig.add_subplot(gs[0, :])
    ax_top.plot(daily["Date_parsed"], daily[TARGET_COL], color="#95B8D1", linewidth=1.0, label="Daily Mean (all hours)")
    ax_top.plot(daily["Date_parsed"], daily["Rolling7"], color=PRIMARY_COLOR, linewidth=2.3, label="7-day Rolling Mean")
    if split_date is not None:
        ax_top.axvline(split_date, color=ACCENT_COLOR, linestyle="--", linewidth=1.8, label=f"80/20 Split ({split_date.date()})")
        ax_top.axvspan(split_date, daily["Date_parsed"].max(), color=ACCENT_COLOR, alpha=0.07, label="Chronological Test Period")
    ax_top.set_title("Daily Mean Bike Demand (Dec 2017 – Nov 2018)")
    ax_top.set_ylabel("Mean Rented Bikes / Hour")
    ax_top.xaxis.set_major_locator(mdates.MonthLocator())
    ax_top.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax_top.legend(loc="upper left", ncol=4, fontsize=8.5)

    # Bottom left: Day of Week
    ax_dow = fig.add_subplot(gs[1, 0])
    colors_dow = [PRIMARY_COLOR if d not in ("Saturday", "Sunday") else ACCENT_COLOR for d in day_order]
    bars = ax_dow.bar([d[:3] for d in day_order], dow.values, color=colors_dow, alpha=0.88)
    ax_dow.bar_label(bars, fmt="%.0f", padding=3, fontsize=8.5)
    ax_dow.set_title("Mean Hourly Demand by Day of Week (Operational)")
    ax_dow.set_ylabel("Mean Rented Bikes / Hour")
    ax_dow.set_ylim(0, dow.max() * 1.16)

    # Bottom right: Monthly trend
    ax_mon = fig.add_subplot(gs[1, 1])
    bars_m = ax_mon.bar(monthly["YearMonth"], monthly[TARGET_COL], color="#2E8B57", alpha=0.85)
    ax_mon.bar_label(bars_m, fmt="%.0f", padding=2, fontsize=7.5)
    ax_mon.set_title("Mean Hourly Demand by Month (Operational)")
    ax_mon.set_ylabel("Mean Rented Bikes / Hour")
    ax_mon.tick_params(axis="x", rotation=45)
    ax_mon.set_ylim(0, monthly[TARGET_COL].max() * 1.16)

    fig.suptitle("Temporal Trends: Daily, Weekly & Monthly Bike Demand", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    return _save_fig(fig, "03_daily_and_monthly_demand.png", output_dir, show=show)


def plot_seasonal_demand(
    df: pd.DataFrame, output_dir: Path = FIGURES_DIR, show: bool = False
) -> Path:
    """Plot seasonal demand distribution and summary statistics."""
    configure_style()
    op = df[df[FUNCTIONING_DAY_COL] == "Yes"]
    stats = op.groupby(SEASONS_COL)[TARGET_COL].agg(["mean", "median"]).reindex(VALID_SEASONS)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    sns.boxplot(
        data=op,
        x=SEASONS_COL,
        y=TARGET_COL,
        order=VALID_SEASONS,
        hue=SEASONS_COL,
        hue_order=VALID_SEASONS,
        palette=SEASON_PALETTE,
        legend=False,
        ax=axes[0],
        fliersize=2.5,
    )
    axes[0].set_title("Seasonal Demand Distribution (Operational)")
    axes[0].set_xlabel("Season")
    axes[0].set_ylabel("Rented Bike Count / Hour")

    x = np.arange(len(VALID_SEASONS))
    w = 0.36
    b1 = axes[1].bar(x - w / 2, stats["mean"], width=w, color=PRIMARY_COLOR, label="Mean")
    b2 = axes[1].bar(x + w / 2, stats["median"], width=w, color="#F58518", label="Median")
    axes[1].bar_label(b1, fmt="%.0f", padding=3, fontsize=8.5)
    axes[1].bar_label(b2, fmt="%.0f", padding=3, fontsize=8.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(VALID_SEASONS)
    axes[1].set_title("Mean vs Median Hourly Demand by Season")
    axes[1].set_xlabel("Season")
    axes[1].set_ylabel("Rented Bike Count / Hour")
    axes[1].set_ylim(0, stats["mean"].max() * 1.18)
    axes[1].legend()

    fig.suptitle("Seasonal Bike Rental Demand", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_fig(fig, "04_seasonal_demand.png", output_dir, show=show)


def plot_holiday_comparison(
    df: pd.DataFrame, output_dir: Path = FIGURES_DIR, show: bool = False
) -> Path:
    """Compare Holiday vs No Holiday demand overall and across hours."""
    configure_style()
    op = df[df[FUNCTIONING_DAY_COL] == "Yes"]
    palette = {"No Holiday": PRIMARY_COLOR, "Holiday": ACCENT_COLOR}

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    sns.boxplot(
        data=op,
        x=HOLIDAY_COL,
        y=TARGET_COL,
        order=["No Holiday", "Holiday"],
        hue=HOLIDAY_COL,
        hue_order=["No Holiday", "Holiday"],
        palette=palette,
        legend=False,
        ax=axes[0],
        fliersize=2.5,
    )
    means = op.groupby(HOLIDAY_COL)[TARGET_COL].mean()
    axes[0].set_title(
        f"Holiday vs Non-Holiday Distribution\n"
        f"(Mean: No Holiday={means['No Holiday']:.0f}, Holiday={means['Holiday']:.0f})"
    )
    axes[0].set_xlabel("Day Type")
    axes[0].set_ylabel("Rented Bike Count / Hour")

    hourly_hol = op.groupby([HOLIDAY_COL, HOUR_COL])[TARGET_COL].mean().reset_index()
    sns.lineplot(
        data=hourly_hol,
        x=HOUR_COL,
        y=TARGET_COL,
        hue=HOLIDAY_COL,
        hue_order=["No Holiday", "Holiday"],
        palette=palette,
        marker="o",
        linewidth=2.2,
        ax=axes[1],
    )
    axes[1].set_title("Hourly Profile: Holiday vs Non-Holiday (Operational)")
    axes[1].set_xlabel("Hour of Day (0–23)")
    axes[1].set_ylabel("Mean Rented Bikes / Hour")
    axes[1].set_xticks(range(0, 24, 2))
    axes[1].legend(title="")

    fig.suptitle("Holiday Impact on Bike Demand", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_fig(fig, "05_holiday_vs_non_holiday.png", output_dir, show=show)


def plot_temperature_vs_demand(
    df: pd.DataFrame, output_dir: Path = FIGURES_DIR, show: bool = False
) -> Path:
    """Plot temperature vs bike demand scatter (by season) and binned mean trend."""
    configure_style()
    op = df[df[FUNCTIONING_DAY_COL] == "Yes"].copy()

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))

    sns.scatterplot(
        data=op,
        x=TEMPERATURE_COL,
        y=TARGET_COL,
        hue=SEASONS_COL,
        hue_order=VALID_SEASONS,
        palette=SEASON_PALETTE,
        alpha=0.28,
        s=14,
        edgecolor="none",
        ax=axes[0],
    )
    axes[0].set_title("Temperature vs Demand (Colored by Season)")
    axes[0].set_xlabel("Temperature (°C)")
    axes[0].set_ylabel("Rented Bike Count / Hour")
    axes[0].legend(title="Season", markerscale=2.2, fontsize=8.5)

    bins = np.arange(-20, 45, 5)
    op["TempBin"] = pd.cut(op[TEMPERATURE_COL], bins=bins)
    binned = op.groupby("TempBin", observed=True)[TARGET_COL].agg(["mean", "std", "count"]).reset_index()
    binned["mid"] = binned["TempBin"].apply(lambda x: x.mid).astype(float)

    axes[1].plot(binned["mid"], binned["mean"], marker="o", color=PRIMARY_COLOR, linewidth=2.3, label="Mean Demand")
    axes[1].fill_between(
        binned["mid"],
        np.maximum(0, binned["mean"] - binned["std"]),
        binned["mean"] + binned["std"],
        color=PRIMARY_COLOR,
        alpha=0.15,
        label="±1 Std Dev",
    )
    axes[1].set_title("Binned Mean Demand Across 5°C Intervals")
    axes[1].set_xlabel("Temperature (°C)")
    axes[1].set_ylabel("Rented Bike Count / Hour")
    axes[1].legend()

    fig.suptitle("Temperature Effect on Bike Rental Demand (Operational Hours)", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_fig(fig, "06_temperature_vs_demand.png", output_dir, show=show)


def plot_humidity_vs_demand(
    df_cleaned: pd.DataFrame, output_dir: Path = FIGURES_DIR, show: bool = False
) -> Path:
    """Plot humidity vs bike demand, highlighting the 17 Magnus-Tetens repaired records."""
    configure_style()
    op = df_cleaned[df_cleaned[FUNCTIONING_DAY_COL] == "Yes"].copy()
    repaired = op[op["Humidity_WasRepaired"] == 1]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))

    sns.scatterplot(
        data=op[op["Humidity_WasRepaired"] == 0],
        x=HUMIDITY_COL,
        y=TARGET_COL,
        color=PRIMARY_COLOR,
        alpha=0.22,
        s=14,
        edgecolor="none",
        ax=axes[0],
        label="Recorded Humidity",
    )
    if not repaired.empty:
        axes[0].scatter(
            repaired[HUMIDITY_COL],
            repaired[TARGET_COL],
            color=ACCENT_COLOR,
            s=42,
            zorder=5,
            edgecolor="white",
            linewidth=0.6,
            label=f"Repaired zero-humidity (n={len(repaired)})",
        )
    axes[0].set_title("Humidity vs Demand (Operational Hours)")
    axes[0].set_xlabel("Humidity (%)")
    axes[0].set_ylabel("Rented Bike Count / Hour")
    axes[0].legend(fontsize=8.5)

    bins = np.arange(0, 105, 10)
    op["HumBin"] = pd.cut(op[HUMIDITY_COL], bins=bins)
    binned = op.groupby("HumBin", observed=True)[TARGET_COL].agg(["mean", "median"]).reset_index()
    binned["mid"] = binned["HumBin"].apply(lambda x: x.mid).astype(float)

    axes[1].plot(binned["mid"], binned["mean"], marker="o", color=PRIMARY_COLOR, linewidth=2.3, label="Mean")
    axes[1].plot(binned["mid"], binned["median"], marker="s", color="#F58518", linewidth=2.0, linestyle="--", label="Median")
    axes[1].set_title("Demand by 10% Humidity Bins")
    axes[1].set_xlabel("Humidity (%)")
    axes[1].set_ylabel("Rented Bike Count / Hour")
    axes[1].legend()

    fig.suptitle("Humidity Effect on Bike Rental Demand", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_fig(fig, "07_humidity_vs_demand.png", output_dir, show=show)


def plot_precipitation_effects(
    df: pd.DataFrame, output_dir: Path = FIGURES_DIR, show: bool = False
) -> Path:
    """Plot rainfall and snowfall effects on hourly bike demand."""
    configure_style()
    op = df[df[FUNCTIONING_DAY_COL] == "Yes"].copy()

    op["RainCat"] = pd.cut(
        op[RAINFALL_COL],
        bins=[-0.01, 0.0, 1.0, 5.0, 50.0],
        labels=["No Rain\n(0 mm)", "Light\n(0–1 mm)", "Moderate\n(1–5 mm)", "Heavy\n(>5 mm)"],
    )
    op["SnowCat"] = pd.cut(
        op[SNOWFALL_COL],
        bins=[-0.01, 0.0, 0.5, 2.0, 20.0],
        labels=["No Snow\n(0 cm)", "Light\n(0–0.5 cm)", "Moderate\n(0.5–2 cm)", "Heavy\n(>2 cm)"],
    )

    rain_stats = op.groupby("RainCat", observed=True)[TARGET_COL].agg(["mean", "count"])
    snow_stats = op.groupby("SnowCat", observed=True)[TARGET_COL].agg(["mean", "count"])

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.9))

    b_r = axes[0].bar(rain_stats.index.astype(str), rain_stats["mean"], color=["#2E8B57", "#6BAED6", "#3182BD", "#08519C"])
    labels_r = [f"{m:.0f}\n(n={c:,})" for m, c in zip(rain_stats["mean"], rain_stats["count"])]
    axes[0].bar_label(b_r, labels=labels_r, padding=3, fontsize=8.3)
    axes[0].set_title("Mean Demand by Rainfall Intensity")
    axes[0].set_ylabel("Mean Rented Bikes / Hour")
    axes[0].set_ylim(0, rain_stats["mean"].max() * 1.22)

    b_s = axes[1].bar(snow_stats.index.astype(str), snow_stats["mean"], color=["#2E8B57", "#BDD7E7", "#6BAED6", "#2171B5"])
    labels_s = [f"{m:.0f}\n(n={c:,})" for m, c in zip(snow_stats["mean"], snow_stats["count"])]
    axes[1].bar_label(b_s, labels=labels_s, padding=3, fontsize=8.3)
    axes[1].set_title("Mean Demand by Snowfall Intensity")
    axes[1].set_ylabel("Mean Rented Bikes / Hour")
    axes[1].set_ylim(0, snow_stats["mean"].max() * 1.22)

    fig.suptitle("Rainfall & Snowfall Effects on Bike Demand (Operational Hours)", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_fig(fig, "08_precipitation_effects.png", output_dir, show=show)


def plot_correlation_heatmap(
    df: pd.DataFrame, output_dir: Path = FIGURES_DIR, show: bool = False
) -> Path:
    """Plot lower-triangle Pearson correlation heatmap for numeric raw features + target."""
    configure_style()
    cols = [
        TARGET_COL,
        HOUR_COL,
        TEMPERATURE_COL,
        HUMIDITY_COL,
        WIND_SPEED_COL,
        VISIBILITY_COL,
        DEW_POINT_COL,
        SOLAR_RADIATION_COL,
        RAINFALL_COL,
        SNOWFALL_COL,
    ]
    corr = df[cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(10.5, 8.2))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.6,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Pearson Correlation Matrix — Numeric Features & Target (All Hours)", pad=14)
    plt.xticks(rotation=35, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    fig.tight_layout()
    return _save_fig(fig, "09_correlation_heatmap.png", output_dir, show=show)


def plot_outliers_and_humidity_repair(
    df_raw: pd.DataFrame, output_dir: Path = FIGURES_DIR, show: bool = False
) -> Path:
    """Plot numeric feature outlier distributions and Magnus-Tetens humidity verification."""
    configure_style()
    key_cols = [
        TARGET_COL,
        TEMPERATURE_COL,
        HUMIDITY_COL,
        WIND_SPEED_COL,
        VISIBILITY_COL,
        SOLAR_RADIATION_COL,
    ]

    fig = plt.figure(figsize=(14, 7.6))
    gs = fig.add_gridspec(2, 3)

    for idx, col in enumerate(key_cols):
        ax = fig.add_subplot(gs[idx // 3, idx % 3])
        sns.boxplot(y=df_raw[col], color="#6BAED6", fliersize=2, ax=ax)
        ax.set_title(col, fontsize=10.5)
        ax.set_ylabel("")

    fig.suptitle("Numeric Feature Distributions & IQR Outlier Inspection (Raw Data)", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    return _save_fig(fig, "10_outliers_boxplots.png", output_dir, show=show)


def plot_zero_humidity_investigation(
    df_raw: pd.DataFrame, output_dir: Path = FIGURES_DIR, show: bool = False
) -> Path:
    """Compare recorded Humidity(%) vs Magnus-Tetens estimate, highlighting the 17 zeros."""
    configure_style()
    rh_est = estimate_relative_humidity_magnus(
        df_raw[TEMPERATURE_COL], df_raw[DEW_POINT_COL]
    )
    zero_mask = df_raw[HUMIDITY_COL] == 0

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9))

    axes[0].scatter(
        rh_est[~zero_mask],
        df_raw.loc[~zero_mask, HUMIDITY_COL],
        color=PRIMARY_COLOR,
        alpha=0.25,
        s=12,
        edgecolor="none",
        label="Recorded > 0%",
    )
    axes[0].scatter(
        rh_est[zero_mask],
        df_raw.loc[zero_mask, HUMIDITY_COL],
        color=ACCENT_COLOR,
        s=45,
        zorder=5,
        edgecolor="white",
        linewidth=0.6,
        label=f"Recorded = 0% (n={zero_mask.sum()})",
    )
    axes[0].plot([0, 100], [0, 100], color="#1B2631", linestyle="--", linewidth=1.3, label="Identity (y = x)")
    axes[0].set_title("Recorded vs Magnus-Tetens Estimated Humidity")
    axes[0].set_xlabel("Magnus-Tetens Estimated Humidity (%)")
    axes[0].set_ylabel("Recorded Humidity (%)")
    axes[0].legend(fontsize=8.5)

    # Timeline of the 17 zero-humidity occurrences in May 2018
    may = df_raw.copy()
    may["DateTime"] = pd.to_datetime(may["Date"], format="%d/%m/%Y") + pd.to_timedelta(may[HOUR_COL], unit="h")
    may["RH_est"] = rh_est
    may_win = may[(may["DateTime"] >= "2018-05-18") & (may["DateTime"] <= "2018-05-29 23:00")]
    may_zero = may_win[may_win[HUMIDITY_COL] == 0]

    axes[1].plot(may_win["DateTime"], may_win[HUMIDITY_COL], color=PRIMARY_COLOR, linewidth=1.0, alpha=0.8, label="Recorded Humidity (%)")
    axes[1].scatter(may_zero["DateTime"], may_zero["RH_est"], color="#2E8B57", s=38, zorder=5, label="Magnus-Tetens Repaired Value")
    axes[1].set_title("May 18–29, 2018 Window: Zero-Humidity Sensor Dropouts")
    axes[1].set_xlabel("Date")
    axes[1].set_ylabel("Humidity (%)")
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].legend(fontsize=8.5)

    fig.suptitle("Investigation of the 17 Zero-Humidity Anomalies", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_fig(fig, "11_zero_humidity_investigation.png", output_dir, show=show)


def plot_non_functioning_days(
    df: pd.DataFrame,
    split_date: pd.Timestamp | None = None,
    output_dir: Path = FIGURES_DIR,
    show: bool = False,
) -> Path:
    """Visualize the 13 non-functioning dates (295 hours) across the year."""
    configure_style()
    daily_nf = (
        df.groupby("Date_parsed")
        .agg(
            nf_hours=(FUNCTIONING_DAY_COL, lambda s: (s == "No").sum()),
            mean_demand=(TARGET_COL, "mean"),
        )
        .reset_index()
    )
    nf_only = daily_nf[daily_nf["nf_hours"] > 0]

    fig, ax = plt.subplots(figsize=(13, 4.4))
    ax.bar(nf_only["Date_parsed"], nf_only["nf_hours"], width=3.5, color=ACCENT_COLOR, alpha=0.88, label="Non-functioning hours/day")
    if split_date is not None:
        ax.axvline(split_date, color=PRIMARY_COLOR, linestyle="--", linewidth=2.0, label=f"80/20 Split ({split_date.date()})")
        ax.axvspan(split_date, daily_nf["Date_parsed"].max(), color=PRIMARY_COLOR, alpha=0.07, label="Chronological Test Set")
    ax.set_xlim(daily_nf["Date_parsed"].min() - pd.Timedelta(days=5), daily_nf["Date_parsed"].max() + pd.Timedelta(days=5))
    ax.set_ylim(0, 28)
    ax.set_title("Non-Functioning Days Timeline (13 Dates, 295 Total Hours — All Demand = 0)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Non-Functioning Hours")
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.legend(loc="upper left")
    fig.tight_layout()
    return _save_fig(fig, "12_non_functioning_days.png", output_dir, show=show)


def compute_iqr_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Compute IQR outlier bounds and counts for every numeric column."""
    rows = []
    for col in df.select_dtypes(include=[np.number]).columns:
        q1 = float(df[col].quantile(0.25))
        q3 = float(df[col].quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        below = int((df[col] < lower).sum())
        above = int((df[col] > upper).sum())
        rows.append(
            {
                "Feature": col,
                "Q1": round(q1, 2),
                "Q3": round(q3, 2),
                "IQR": round(iqr, 2),
                "Lower Bound": round(lower, 2),
                "Upper Bound": round(upper, 2),
                "Below": below,
                "Above": above,
                "Total Outliers": below + above,
                "Percent (%)": round((below + above) / len(df) * 100, 2),
            }
        )
    return pd.DataFrame(rows)


def generate_all_eda_figures(
    df_raw: pd.DataFrame,
    df_cleaned: pd.DataFrame,
    split_date: pd.Timestamp | None = None,
    output_dir: Path = FIGURES_DIR,
) -> List[Path]:
    """Generate and save all Stage 2 EDA figures."""
    return [
        plot_demand_distribution(df_cleaned, output_dir),
        plot_hourly_patterns(df_cleaned, output_dir),
        plot_daily_and_monthly_demand(df_cleaned, split_date=split_date, output_dir=output_dir),
        plot_seasonal_demand(df_cleaned, output_dir),
        plot_holiday_comparison(df_cleaned, output_dir),
        plot_temperature_vs_demand(df_cleaned, output_dir),
        plot_humidity_vs_demand(df_cleaned, output_dir),
        plot_precipitation_effects(df_cleaned, output_dir),
        plot_correlation_heatmap(df_cleaned, output_dir),
        plot_outliers_and_humidity_repair(df_raw, output_dir),
        plot_zero_humidity_investigation(df_raw, output_dir),
        plot_non_functioning_days(df_cleaned, split_date=split_date, output_dir=output_dir),
    ]
