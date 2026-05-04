"""
features.py
-----------
Feature engineering pipeline for the Dynamic Pricing model.
Creates price-competition features, time features, lag features,
and encodes categoricals.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder


# ─────────────────────────────────────────────
# Feature Engineering
# ─────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full feature engineering pipeline.

    Steps
    -----
    1. Price & competition features
    2. Time-based features (cyclical encoding)
    3. Lag & rolling demand
    4. Category encoding
    5. Interaction terms

    Parameters
    ----------
    df : raw DataFrame from data_loader

    Returns
    -------
    pd.DataFrame with engineered features
    """
    df = df.copy()

    # ── 1. Price & competition ─────────────────────────────────
    df["price_ratio_vs_comp"]  = df["effective_price"] / (df["competitor_price"] + 1e-6)
    df["price_pct_diff"]       = ((df["effective_price"] - df["competitor_price"])
                                   / (df["competitor_price"] + 1e-6) * 100).round(2)
    df["is_cheaper_than_comp"] = (df["effective_price"] < df["competitor_price"]).astype(int)
    df["margin_proxy"]         = (df["effective_price"] - df["base_price"]).round(2)
    df["discount_value"]       = (df["price"] - df["effective_price"]).round(2)

    # ── 2. Cyclical time encoding ──────────────────────────────
    # Encodes hour/day as sin-cos so 23→0 wrap-around is handled correctly
    df["hour_sin"]  = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"]  = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"]   = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"]   = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["week_sin"]  = np.sin(2 * np.pi * df["week_of_year"] / 52)
    df["week_cos"]  = np.cos(2 * np.pi * df["week_of_year"] / 52)

    # Peak hours flag (lunch 11-14, evening 19-22)
    df["is_peak_hour"] = df["hour"].apply(
        lambda h: 1 if (11 <= h <= 14) or (19 <= h <= 22) else 0)

    # ── 3. Lag & rolling demand ────────────────────────────────
    df["lag_demand_2"]       = df["lag_demand"].shift(1).fillna(df["lag_demand"].median())
    df["rolling_demand_3"]   = df["demand"].shift(1).rolling(3, min_periods=1).mean() \
                                            .fillna(df["demand"].median())
    df["rolling_demand_7"]   = df["demand"].shift(1).rolling(7, min_periods=1).mean() \
                                            .fillna(df["demand"].median())
    df["demand_momentum"]    = (df["lag_demand"] - df["lag_demand_2"]).fillna(0)

    # ── 4. Category encoding ───────────────────────────────────
    le = LabelEncoder()
    df["category_enc"] = le.fit_transform(df["category"])

    # Mean-target encoding per category (demand)
    cat_mean = df.groupby("category")["demand"].mean()
    df["category_demand_mean"] = df["category"].map(cat_mean)

    # ── 5. Stock-based features ────────────────────────────────
    df["low_stock_flag"]   = (df["stock_level"] < 15).astype(int)
    df["stock_log"]        = np.log1p(df["stock_level"])

    # ── 6. Interaction terms ───────────────────────────────────
    df["price_x_rating"]   = df["effective_price"] * df["seller_rating"]
    df["discount_x_peak"]  = df["discount"] * df["is_peak_hour"]
    df["comp_diff_x_stock"]= df["price_diff_vs_competitor"] * df["stock_level"]

    return df


# ─────────────────────────────────────────────
# Feature column selector
# ─────────────────────────────────────────────
FEATURE_COLS = [
    # Price features
    "effective_price", "base_price", "competitor_price",
    "price_ratio_vs_comp", "price_pct_diff", "is_cheaper_than_comp",
    "margin_proxy", "discount_value", "discount", "discount_pct",
    "price_diff_vs_competitor",
    # Time features
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    "month_sin", "month_cos", "week_sin", "week_cos",
    "is_weekend", "is_peak_hour",
    # Lag/rolling
    "lag_demand", "lag_demand_2", "rolling_demand_3",
    "rolling_demand_7", "demand_momentum",
    # Product features
    "seller_rating", "stock_level", "stock_log", "low_stock_flag",
    # Category
    "category_enc", "category_demand_mean",
    # Interactions
    "price_x_rating", "discount_x_peak", "comp_diff_x_stock",
]

TARGET_COL = "demand"


def get_X_y(df: pd.DataFrame):
    """Return feature matrix X and target vector y."""
    available = [c for c in FEATURE_COLS if c in df.columns]
    X = df[available].fillna(0)
    y = df[TARGET_COL]
    return X, y


if __name__ == "__main__":
    from data_loader import load_data
    df = load_data()
    df_fe = engineer_features(df)
    X, y = get_X_y(df_fe)
    print(f"Features shape : {X.shape}")
    print(f"Feature names  : {list(X.columns)}")
