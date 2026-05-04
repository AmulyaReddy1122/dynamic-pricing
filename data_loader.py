"""
data_loader.py
--------------
Generates a realistic synthetic e-commerce pricing dataset
and provides loading utilities.

Business Context: Simulates a marketplace with products across
multiple categories, tracking price, competitor price, demand,
and temporal patterns – mirroring real Walmart/Mercado Libre data.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os

# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────
CATEGORIES = ["Electronics", "Clothing", "Home & Kitchen", "Sports", "Beauty", "Toys"]
CATEGORY_BASE_PRICE = {
    "Electronics": 250, "Clothing": 45, "Home & Kitchen": 80,
    "Sports": 65, "Beauty": 35, "Toys": 30
}
CATEGORY_ELASTICITY = {
    "Electronics": -1.8, "Clothing": -1.2, "Home & Kitchen": -1.4,
    "Sports": -1.3, "Beauty": -0.9, "Toys": -1.1
}

# ─────────────────────────────────────────────
# Dataset Generator
# ─────────────────────────────────────────────
def generate_dataset(n_rows: int = 8000, seed: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic retail pricing dataset with realistic patterns.

    Parameters
    ----------
    n_rows : int – number of records to generate
    seed   : int – random seed for reproducibility

    Returns
    -------
    pd.DataFrame – synthetic pricing/demand dataset
    """
    np.random.seed(seed)

    # ── Temporal features ──────────────────────────────────────
    start_date = datetime(2023, 1, 1)
    dates = [start_date + timedelta(hours=i * 3) for i in range(n_rows)]
    hours = [d.hour for d in dates]
    days  = [d.weekday() for d in dates]      # 0=Mon … 6=Sun
    weeks = [d.isocalendar()[1] for d in dates]
    months= [d.month for d in dates]

    # ── Product / category features ────────────────────────────
    categories = np.random.choice(CATEGORIES, n_rows)
    base_prices = np.array([CATEGORY_BASE_PRICE[c] for c in categories])

    # Price varies ±30% around base
    price_multiplier = np.random.uniform(0.7, 1.3, n_rows)
    price = np.round(base_prices * price_multiplier, 2)

    # Competitor price: correlated with our price + noise
    competitor_price = np.round(
        price * np.random.uniform(0.85, 1.15, n_rows), 2
    )
    price_diff_vs_competitor = np.round(price - competitor_price, 2)

    # Discount flag (15% of rows have a promo)
    discount = np.random.choice([0, 1], n_rows, p=[0.85, 0.15])
    discount_pct = np.where(discount == 1,
                            np.random.uniform(5, 30, n_rows).round(1), 0)
    effective_price = np.round(price * (1 - discount_pct / 100), 2)

    # Stock level (1–100 units)
    stock_level = np.random.randint(1, 101, n_rows)

    # Seller rating (3.0 – 5.0)
    seller_rating = np.round(np.random.uniform(3.0, 5.0, n_rows), 1)

    # ── Demand simulation (price elasticity) ───────────────────
    elasticities = np.array([CATEGORY_ELASTICITY[c] for c in categories])

    # Hour-of-day demand multiplier (peak: 12–14h & 20–22h)
    hour_arr = np.array(hours)
    hour_multiplier = (
        1.0
        + 0.3 * np.sin((hour_arr - 6) * np.pi / 12)
        + 0.2 * (hour_arr >= 20).astype(float)
    )

    # Weekend uplift
    day_arr = np.array(days)
    weekend_mult = np.where(day_arr >= 5, 1.15, 1.0)

    # Seasonal uplift (Nov–Dec holiday season)
    month_arr = np.array(months)
    seasonal_mult = np.where(month_arr.isin([11, 12])
                             if hasattr(month_arr, 'isin')
                             else np.isin(month_arr, [11, 12]), 1.25, 1.0)

    # Base demand per category
    base_demand = base_prices / 10.0  # heuristic

    # Price elasticity effect: demand ∝ (effective_price / base_price)^elasticity
    price_ratio = effective_price / base_prices
    demand_raw = (
        base_demand
        * (price_ratio ** elasticities)
        * hour_multiplier
        * weekend_mult
        * seasonal_mult
        * (1 + 0.05 * (seller_rating - 3.0))         # quality bonus
        * (1 + 0.1 * discount)                        # promo lift
        * np.random.lognormal(0, 0.15, n_rows)        # noise
    )
    demand = np.clip(demand_raw, 0, None).round().astype(int)

    # Revenue
    revenue = np.round(demand * effective_price, 2)

    # ── Lag features (demand from previous 3-hour window) ──────
    lag_demand = np.concatenate([[np.nan], demand[:-1]])

    # ── Assemble DataFrame ─────────────────────────────────────
    df = pd.DataFrame({
        "datetime": dates,
        "hour": hours,
        "day_of_week": days,
        "week_of_year": weeks,
        "month": months,
        "is_weekend": (day_arr >= 5).astype(int),
        "category": categories,
        "base_price": base_prices,
        "price": price,
        "competitor_price": competitor_price,
        "price_diff_vs_competitor": price_diff_vs_competitor,
        "discount": discount,
        "discount_pct": discount_pct,
        "effective_price": effective_price,
        "stock_level": stock_level,
        "seller_rating": seller_rating,
        "demand": demand,
        "revenue": revenue,
        "lag_demand": lag_demand,
    })

    # Fill lag NaN with median
    df["lag_demand"] = df["lag_demand"].fillna(df["demand"].median()).astype(int)

    return df


# ─────────────────────────────────────────────
# Load / cache
# ─────────────────────────────────────────────
def load_data(path: str = "data/pricing_dataset.csv",
              force_regenerate: bool = False) -> pd.DataFrame:
    """Load dataset from disk or generate it fresh."""
    if os.path.exists(path) and not force_regenerate:
        print(f"[DataLoader] Loading cached dataset from {path}")
        df = pd.read_csv(path, parse_dates=["datetime"])
    else:
        print("[DataLoader] Generating synthetic dataset …")
        df = generate_dataset()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df.to_csv(path, index=False)
        print(f"[DataLoader] Dataset saved → {path}  ({len(df):,} rows)")
    return df


if __name__ == "__main__":
    df = load_data()
    print(df.head())
    print(df.dtypes)
