"""
eda.py
------
Full Exploratory Data Analysis for the Dynamic Pricing dataset.
Saves all plots to outputs/eda/
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

warnings.filterwarnings("ignore")

# ── Style ──────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.dpi": 130,
    "figure.facecolor": "#0f1117",
    "axes.facecolor": "#1a1d27",
    "axes.edgecolor": "#3a3d4d",
    "axes.labelcolor": "#e0e0e0",
    "axes.titlecolor": "#ffffff",
    "xtick.color": "#aaaaaa",
    "ytick.color": "#aaaaaa",
    "text.color": "#e0e0e0",
    "grid.color": "#2a2d3d",
    "grid.alpha": 0.5,
    "legend.facecolor": "#1a1d27",
    "legend.edgecolor": "#3a3d4d",
    "font.family": "DejaVu Sans",
})

PALETTE = ["#00d4aa", "#ff6b6b", "#4ecdc4", "#ffd93d", "#a78bfa", "#f97316"]
OUT_DIR = "outputs/eda"

def _save(fig, name: str):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = f"{OUT_DIR}/{name}.png"
    fig.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  [EDA] Saved → {path}")


# ─────────────────────────────────────────────
# 1. Dataset Overview
# ─────────────────────────────────────────────
def plot_missing_values(df: pd.DataFrame):
    """Heatmap + bar of missing values."""
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    summary = pd.DataFrame({"Missing": missing, "Pct": missing_pct})
    summary = summary[summary["Missing"] > 0]

    fig, ax = plt.subplots(figsize=(8, max(3, len(summary) * 0.5 + 1)))
    if summary.empty:
        ax.text(0.5, 0.5, "✅  No Missing Values", ha="center", va="center",
                fontsize=16, color="#00d4aa", transform=ax.transAxes)
        ax.set_axis_off()
    else:
        summary["Pct"].sort_values().plot(kind="barh", ax=ax, color="#ff6b6b")
        ax.set_xlabel("Missing %")
        ax.set_title("Missing Value Analysis")
    fig.tight_layout()
    _save(fig, "01_missing_values")
    return summary


# ─────────────────────────────────────────────
# 2. Distributions
# ─────────────────────────────────────────────
def plot_distributions(df: pd.DataFrame):
    """Distribution plots for key numeric features."""
    cols = ["price", "effective_price", "competitor_price",
            "demand", "revenue", "seller_rating", "stock_level"]
    cols = [c for c in cols if c in df.columns]

    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    axes = axes.flatten()

    for i, col in enumerate(cols):
        ax = axes[i]
        data = df[col].dropna()
        ax.hist(data, bins=40, color=PALETTE[i % len(PALETTE)],
                edgecolor="none", alpha=0.85)
        ax.axvline(data.mean(), color="white", ls="--", lw=1.2,
                   label=f"mean={data.mean():.1f}")
        ax.set_title(col.replace("_", " ").title())
        ax.set_xlabel("")
        ax.legend(fontsize=8)

    for j in range(len(cols), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Feature Distributions", fontsize=16, y=1.01, color="white")
    fig.tight_layout()
    _save(fig, "02_distributions")


# ─────────────────────────────────────────────
# 3. Demand vs Price (Elasticity Scatter)
# ─────────────────────────────────────────────
def plot_demand_vs_price(df: pd.DataFrame):
    """Scatter: demand vs effective price, coloured by category."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Overall scatter (sampled)
    sample = df.sample(min(2000, len(df)), random_state=1)
    cats = df["category"].unique()
    for i, cat in enumerate(cats):
        sub = sample[sample["category"] == cat]
        axes[0].scatter(sub["effective_price"], sub["demand"],
                        alpha=0.4, s=14, color=PALETTE[i % len(PALETTE)],
                        label=cat)
    axes[0].set_xlabel("Effective Price ($)")
    axes[0].set_ylabel("Demand (units)")
    axes[0].set_title("Demand vs Price by Category")
    axes[0].legend(fontsize=8, markerscale=1.5)

    # Category-aggregated line
    agg = df.groupby(["category", pd.cut(df["effective_price"], 20)]) \
            .agg(avg_demand=("demand", "mean")).reset_index()
    agg["price_mid"] = agg["effective_price"].apply(
        lambda x: x.mid if hasattr(x, "mid") else x)

    for i, cat in enumerate(cats):
        sub = agg[agg["category"] == cat].dropna()
        axes[1].plot(sub["price_mid"], sub["avg_demand"],
                     color=PALETTE[i % len(PALETTE)], marker="o",
                     markersize=4, label=cat)
    axes[1].set_xlabel("Price Bin Midpoint ($)")
    axes[1].set_ylabel("Avg Demand")
    axes[1].set_title("Avg Demand vs Price (Binned)")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    _save(fig, "03_demand_vs_price")


# ─────────────────────────────────────────────
# 4. Correlation Heatmap
# ─────────────────────────────────────────────
def plot_correlation(df: pd.DataFrame):
    """Heatmap of numeric feature correlations."""
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    corr = df[num_cols].corr()

    fig, ax = plt.subplots(figsize=(13, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    cmap = sns.diverging_palette(220, 10, as_cmap=True)
    sns.heatmap(corr, mask=mask, cmap=cmap, vmax=1, vmin=-1, center=0,
                annot=True, fmt=".2f", linewidths=0.4,
                linecolor="#0f1117", ax=ax, annot_kws={"size": 7})
    ax.set_title("Feature Correlation Matrix", fontsize=15, pad=12)
    fig.tight_layout()
    _save(fig, "04_correlation_heatmap")


# ─────────────────────────────────────────────
# 5. Temporal Patterns
# ─────────────────────────────────────────────
def plot_temporal_patterns(df: pd.DataFrame):
    """Demand by hour-of-day and day-of-week."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Hour
    hourly = df.groupby("hour")["demand"].mean()
    axes[0].bar(hourly.index, hourly.values, color="#00d4aa", alpha=0.85)
    axes[0].set_xlabel("Hour of Day")
    axes[0].set_ylabel("Avg Demand")
    axes[0].set_title("Avg Demand by Hour")
    axes[0].set_xticks(range(0, 24, 2))

    # Day
    day_map = {0:"Mon",1:"Tue",2:"Wed",3:"Thu",4:"Fri",5:"Sat",6:"Sun"}
    daily = df.groupby("day_of_week")["demand"].mean()
    daily.index = daily.index.map(day_map)
    colors = ["#ffd93d" if d in ["Sat","Sun"] else "#4ecdc4"
              for d in daily.index]
    axes[1].bar(daily.index, daily.values, color=colors, alpha=0.85)
    axes[1].set_xlabel("Day of Week")
    axes[1].set_ylabel("Avg Demand")
    axes[1].set_title("Avg Demand by Day (yellow = weekend)")

    fig.tight_layout()
    _save(fig, "05_temporal_patterns")


# ─────────────────────────────────────────────
# 6. Category Analysis
# ─────────────────────────────────────────────
def plot_category_analysis(df: pd.DataFrame):
    """Revenue and demand breakdown by category."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    cat_rev = df.groupby("category")["revenue"].sum().sort_values(ascending=False)
    axes[0].barh(cat_rev.index, cat_rev.values / 1e6,
                 color=PALETTE[:len(cat_rev)], alpha=0.85)
    axes[0].set_xlabel("Total Revenue ($M)")
    axes[0].set_title("Revenue by Category")

    cat_dem = df.groupby("category")["demand"].mean().sort_values(ascending=False)
    axes[1].barh(cat_dem.index, cat_dem.values,
                 color=PALETTE[:len(cat_dem)], alpha=0.85)
    axes[1].set_xlabel("Avg Demand (units)")
    axes[1].set_title("Avg Demand by Category")

    fig.tight_layout()
    _save(fig, "06_category_analysis")


# ─────────────────────────────────────────────
# Master EDA runner
# ─────────────────────────────────────────────
def run_eda(df: pd.DataFrame):
    print("\n[EDA] Running full exploratory data analysis …")
    print(f"  Shape : {df.shape}")
    print(f"  Cols  : {list(df.columns)}")
    print(f"  Dtypes:\n{df.dtypes.to_string()}\n")
    print(df.describe().T.to_string())

    plot_missing_values(df)
    plot_distributions(df)
    plot_demand_vs_price(df)
    plot_correlation(df)
    plot_temporal_patterns(df)
    plot_category_analysis(df)
    print("[EDA] ✅ All EDA plots saved to outputs/eda/\n")


if __name__ == "__main__":
    from data_loader import load_data
    df = load_data()
    run_eda(df)
