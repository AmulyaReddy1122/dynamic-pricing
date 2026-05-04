"""
optimize.py
-----------
Simulates revenue across price points to find the optimal price.
Plots:
  - Revenue vs Price curve
  - Price Elasticity curve
  - Revenue heatmap by category × price
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

warnings.filterwarnings("ignore")

OUTPUTS_DIR = "outputs"
PALETTE = ["#00d4aa", "#ff6b6b", "#4ecdc4", "#ffd93d", "#a78bfa", "#f97316"]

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
})


def _save(fig, name: str):
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    path = f"{OUTPUTS_DIR}/{name}.png"
    fig.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  [Optimize] Saved → {path}")


# ─────────────────────────────────────────────
# Revenue Simulation
# ─────────────────────────────────────────────
def simulate_revenue(model, base_row: pd.Series, feature_cols: list,
                     price_col: str = "effective_price",
                     price_range: tuple = None) -> pd.DataFrame:
    """
    Sweep prices and predict demand → compute revenue for each price.

    Parameters
    ----------
    model       : trained model with .predict()
    base_row    : representative product feature row (pd.Series)
    feature_cols: list of feature column names
    price_col   : name of price column in features
    price_range : (min_price, max_price) – defaults to ±60% of base price

    Returns
    -------
    pd.DataFrame with columns [price, predicted_demand, predicted_revenue]
    """
    base_price = base_row[price_col]
    if price_range is None:
        lo = max(1, base_price * 0.4)
        hi = base_price * 1.8
    else:
        lo, hi = price_range

    prices = np.linspace(lo, hi, 120)
    records = []

    for p in prices:
        row = base_row.copy()
        row[price_col] = p
        # Update derived features that depend on price
        if "price_ratio_vs_comp" in row.index:
            row["price_ratio_vs_comp"] = p / (row.get("competitor_price", p) + 1e-6)
        if "margin_proxy" in row.index:
            row["margin_proxy"] = p - row.get("base_price", p * 0.7)
        if "price_x_rating" in row.index:
            row["price_x_rating"] = p * row.get("seller_rating", 4.0)

        x = row[feature_cols].values.reshape(1, -1)
        demand = max(0, model.predict(x)[0])
        revenue = demand * p
        records.append({"price": p, "predicted_demand": demand,
                        "predicted_revenue": revenue})

    return pd.DataFrame(records)


def find_optimal_price(sim_df: pd.DataFrame) -> dict:
    """Return the price point that maximises predicted revenue."""
    idx = sim_df["predicted_revenue"].idxmax()
    row = sim_df.iloc[idx]
    return {
        "optimal_price"  : round(row["price"], 2),
        "predicted_demand": round(row["predicted_demand"], 1),
        "predicted_revenue": round(row["predicted_revenue"], 2),
    }


# ─────────────────────────────────────────────
# Plot: Revenue vs Price Curve
# ─────────────────────────────────────────────
def plot_revenue_vs_price(sim_df: pd.DataFrame, opt: dict,
                          category: str = "Product"):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # ── Revenue curve ──
    ax = axes[0]
    ax.plot(sim_df["price"], sim_df["predicted_revenue"] / 1000,
            color="#00d4aa", lw=2.5)
    ax.fill_between(sim_df["price"],
                    sim_df["predicted_revenue"] / 1000,
                    alpha=0.15, color="#00d4aa")
    ax.axvline(opt["optimal_price"], color="#ffd93d", ls="--", lw=2,
               label=f"Optimal price: ${opt['optimal_price']}")
    ax.scatter([opt["optimal_price"]],
               [opt["predicted_revenue"] / 1000],
               color="#ffd93d", s=120, zorder=5)
    ax.set_xlabel("Price ($)")
    ax.set_ylabel("Predicted Revenue ($K)")
    ax.set_title(f"Revenue vs Price — {category}")
    ax.legend()
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.1f}K"))

    # ── Demand curve ──
    ax2 = axes[1]
    ax2.plot(sim_df["price"], sim_df["predicted_demand"],
             color="#ff6b6b", lw=2.5)
    ax2.fill_between(sim_df["price"], sim_df["predicted_demand"],
                     alpha=0.15, color="#ff6b6b")
    ax2.axvline(opt["optimal_price"], color="#ffd93d", ls="--", lw=2,
                label=f"Optimal: ${opt['optimal_price']}")
    ax2.set_xlabel("Price ($)")
    ax2.set_ylabel("Predicted Demand (units)")
    ax2.set_title(f"Demand vs Price — {category}")
    ax2.legend()

    fig.tight_layout()
    _save(fig, "11_revenue_vs_price")
    return fig


# ─────────────────────────────────────────────
# Plot: Price Elasticity Curve
# ─────────────────────────────────────────────
def plot_price_elasticity(sim_df: pd.DataFrame, category: str = "Product"):
    """
    Price elasticity = % change in demand / % change in price
    Computed numerically from the simulation results.
    """
    df = sim_df.copy().reset_index(drop=True)
    df["pct_demand_change"] = df["predicted_demand"].pct_change() * 100
    df["pct_price_change"]  = df["price"].pct_change() * 100
    df["elasticity"] = df["pct_demand_change"] / (df["pct_price_change"] + 1e-9)
    df = df.dropna().iloc[1:]  # remove first NaN row

    fig, ax = plt.subplots(figsize=(12, 5))
    color = np.where(df["elasticity"] < -1, "#ff6b6b", "#4ecdc4")
    ax.bar(df["price"], df["elasticity"], width=(df["price"].max() - df["price"].min()) / 120,
           color=color, alpha=0.8)
    ax.axhline(-1, color="#ffd93d", ls="--", lw=1.5, label="Elasticity = -1 (unit elastic)")
    ax.axhline(0,  color="white",   ls=":",  lw=1.0)
    ax.set_xlabel("Price ($)")
    ax.set_ylabel("Price Elasticity of Demand")
    ax.set_title(f"Price Elasticity Curve — {category}\n"
                 "Red = Elastic (|e|>1)  |  Teal = Inelastic (|e|<1)")
    ax.legend()
    ax.set_ylim(-8, 3)
    fig.tight_layout()
    _save(fig, "12_price_elasticity")


# ─────────────────────────────────────────────
# Category-level Optimal Prices
# ─────────────────────────────────────────────
def optimize_all_categories(model, df_fe: pd.DataFrame,
                             feature_cols: list) -> pd.DataFrame:
    """
    For each category, pick a representative row and find optimal price.
    Returns summary DataFrame.
    """
    results = []
    for cat in df_fe["category"].unique():
        sub = df_fe[df_fe["category"] == cat]
        base_row = sub.iloc[len(sub) // 2][feature_cols]
        sim = simulate_revenue(model, base_row, feature_cols)
        opt = find_optimal_price(sim)
        opt["category"] = cat
        opt["base_price"] = sub["base_price"].mean()
        results.append(opt)

    result_df = pd.DataFrame(results).sort_values("predicted_revenue", ascending=False)
    return result_df


def plot_category_optimal_prices(opt_df: pd.DataFrame):
    """Bar chart of optimal price and predicted revenue by category."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    cats = opt_df["category"].tolist()
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(cats))]

    # Optimal price
    axes[0].bar(cats, opt_df["optimal_price"], color=colors, alpha=0.85)
    axes[0].set_title("Optimal Price by Category")
    axes[0].set_ylabel("Optimal Price ($)")
    axes[0].set_xlabel("Category")
    for ax in [axes[0]]:
        ax.tick_params(axis="x", rotation=20)

    # Revenue
    axes[1].bar(cats, opt_df["predicted_revenue"] / 1000, color=colors, alpha=0.85)
    axes[1].set_title("Predicted Revenue at Optimal Price")
    axes[1].set_ylabel("Revenue ($K)")
    axes[1].set_xlabel("Category")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"${x:.1f}K"))

    fig.tight_layout()
    _save(fig, "13_category_optimal_prices")
    return opt_df


# ─────────────────────────────────────────────
# Master optimizer runner
# ─────────────────────────────────────────────
def run_optimization(model, df_fe: pd.DataFrame, feature_cols: list):
    print("\n[Optimize] Running price optimization …")

    # Pick Electronics as demo category
    demo_cat = "Electronics"
    sub = df_fe[df_fe["category"] == demo_cat]
    base_row = sub.iloc[len(sub) // 2][feature_cols]

    sim_df = simulate_revenue(model, base_row, feature_cols)
    opt    = find_optimal_price(sim_df)

    print(f"\n  🏷️  Category          : {demo_cat}")
    print(f"  ✅  Optimal Price     : ${opt['optimal_price']}")
    print(f"  📦  Predicted Demand  : {opt['predicted_demand']} units")
    print(f"  💰  Predicted Revenue : ${opt['predicted_revenue']}")

    plot_revenue_vs_price(sim_df, opt, demo_cat)
    plot_price_elasticity(sim_df, demo_cat)

    opt_df = optimize_all_categories(model, df_fe, feature_cols)
    plot_category_optimal_prices(opt_df)

    print("\n  Optimal Prices by Category:")
    print(opt_df.to_string(index=False))
    print("\n[Optimize] ✅ Done\n")
    return opt_df


if __name__ == "__main__":
    from data_loader import load_data
    from features import engineer_features, get_X_y, FEATURE_COLS
    from train import load_model
    df = load_data()
    df = engineer_features(df)
    model = load_model("lightgbm_demand.pkl")
    run_optimization(model, df, FEATURE_COLS)
