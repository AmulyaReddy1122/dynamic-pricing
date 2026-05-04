"""
app.py
------
Streamlit interactive app for Dynamic Pricing Prediction.

Features
--------
• Input product features via sidebar
• Get predicted demand and optimal price recommendation
• See revenue vs price curve interactively
• Compare XGBoost vs LightGBM predictions

Run with:
    streamlit run app.py
"""

import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from data_loader import generate_dataset
from features import engineer_features, FEATURE_COLS
from optimize import simulate_revenue, find_optimal_price

# ── Page config ────────────────────────────────────────────────
st.set_page_config(
    page_title="🛒 Dynamic Pricing Engine",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0f1117; }
    .stMetric { background-color: #1a1d27; border-radius: 10px; padding: 10px; }
    .metric-card {
        background: linear-gradient(135deg, #1a1d27, #252836);
        border: 1px solid #3a3d4d;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
    }
    h1, h2, h3 { color: #00d4aa; }
</style>
""", unsafe_allow_html=True)


# ── Load models ────────────────────────────────────────────────
@st.cache_resource
def load_models():
    models = {}
    for name, fname in [("XGBoost", "xgboost_demand.pkl"),
                        ("LightGBM", "lightgbm_demand.pkl")]:
        path = f"models/{fname}"
        if os.path.exists(path):
            with open(path, "rb") as f:
                models[name] = pickle.load(f)
    return models


@st.cache_data
def get_category_stats():
    df = generate_dataset(n_rows=2000, seed=42)
    return df.groupby("category").agg(
        base_price=("base_price", "mean"),
        avg_demand=("demand", "mean"),
        avg_revenue=("revenue", "mean"),
    ).reset_index()


# ── Helpers ────────────────────────────────────────────────────
CATEGORIES = ["Electronics", "Clothing", "Home & Kitchen", "Sports", "Beauty", "Toys"]
CATEGORY_BASE = {
    "Electronics": 250, "Clothing": 45, "Home & Kitchen": 80,
    "Sports": 65, "Beauty": 35, "Toys": 30
}

def build_feature_row(inputs: dict) -> pd.Series:
    """Convert sidebar inputs into a feature-engineered row."""
    # Build minimal DataFrame so engineer_features() works
    row = {
        "datetime"               : pd.Timestamp.now(),
        "hour"                   : inputs["hour"],
        "day_of_week"            : inputs["day_of_week"],
        "week_of_year"           : 20,
        "month"                  : inputs["month"],
        "is_weekend"             : 1 if inputs["day_of_week"] >= 5 else 0,
        "category"               : inputs["category"],
        "base_price"             : CATEGORY_BASE[inputs["category"]],
        "price"                  : inputs["price"],
        "competitor_price"       : inputs["competitor_price"],
        "price_diff_vs_competitor": inputs["price"] - inputs["competitor_price"],
        "discount"               : int(inputs["discount_pct"] > 0),
        "discount_pct"           : inputs["discount_pct"],
        "effective_price"        : inputs["price"] * (1 - inputs["discount_pct"] / 100),
        "stock_level"            : inputs["stock_level"],
        "seller_rating"          : inputs["seller_rating"],
        "demand"                 : 0,
        "revenue"                : 0,
        "lag_demand"             : inputs["lag_demand"],
    }
    df_tmp = pd.DataFrame([row])
    df_fe  = engineer_features(df_tmp)
    available = [c for c in FEATURE_COLS if c in df_fe.columns]
    return df_fe[available].fillna(0).iloc[0]


def make_dark_fig():
    fig, ax = plt.subplots(figsize=(9, 4),
                           facecolor="#0f1117")
    ax.set_facecolor("#1a1d27")
    for spine in ax.spines.values():
        spine.set_edgecolor("#3a3d4d")
    ax.tick_params(colors="#aaaaaa")
    ax.xaxis.label.set_color("#e0e0e0")
    ax.yaxis.label.set_color("#e0e0e0")
    ax.title.set_color("#ffffff")
    ax.grid(color="#2a2d3d", alpha=0.5)
    return fig, ax


# ══════════════════════════════════════════════
# Main App
# ══════════════════════════════════════════════
def main():
    st.title("🛒 Dynamic Pricing Engine")
    st.markdown("*ML-powered optimal price recommendation for e-commerce products*")
    st.markdown("---")

    models = load_models()
    if not models:
        st.error("⚠️ No trained models found. Run `python main.py` first.")
        st.stop()

    # ── Sidebar ────────────────────────────────────────────────
    st.sidebar.header("⚙️ Product Configuration")

    category = st.sidebar.selectbox("Category", CATEGORIES)
    base_price = CATEGORY_BASE[category]

    price = st.sidebar.slider(
        "Your Price ($)", min_value=1.0,
        max_value=float(base_price * 2), value=float(base_price), step=0.5)

    competitor_price = st.sidebar.slider(
        "Competitor Price ($)", min_value=1.0,
        max_value=float(base_price * 2),
        value=float(base_price * 1.05), step=0.5)

    discount_pct = st.sidebar.slider("Discount (%)", 0, 50, 0, step=1)
    seller_rating = st.sidebar.slider("Seller Rating", 3.0, 5.0, 4.3, step=0.1)
    stock_level   = st.sidebar.slider("Stock Level (units)", 1, 100, 40)

    st.sidebar.subheader("⏰ Temporal Context")
    hour        = st.sidebar.slider("Hour of Day", 0, 23, 14)
    day_of_week = st.sidebar.selectbox(
        "Day of Week",
        options=list(range(7)),
        format_func=lambda x: ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"][x])
    month       = st.sidebar.slider("Month", 1, 12, 6)
    lag_demand  = st.sidebar.number_input("Previous Period Demand", 0, 500, 25)

    model_choice = st.sidebar.radio("Model", list(models.keys()))

    st.sidebar.markdown("---")
    predict_btn = st.sidebar.button("🚀 Get Optimal Price", use_container_width=True)

    # ── Category Stats ─────────────────────────────────────────
    cat_stats = get_category_stats()
    cat_row   = cat_stats[cat_stats["category"] == category].iloc[0]

    col1, col2, col3 = st.columns(3)
    col1.metric("📦 Category Avg Demand", f"{cat_row['avg_demand']:.1f} units")
    col2.metric("💵 Category Avg Revenue", f"${cat_row['avg_revenue']:,.0f}")
    col3.metric("🏷️ Category Avg Price",   f"${cat_row['base_price']:.2f}")

    st.markdown("---")

    # ── Prediction & Optimisation ──────────────────────────────
    inputs = {
        "category": category, "price": price,
        "competitor_price": competitor_price, "discount_pct": discount_pct,
        "seller_rating": seller_rating, "stock_level": stock_level,
        "hour": hour, "day_of_week": day_of_week, "month": month,
        "lag_demand": lag_demand,
    }

    model   = models[model_choice]
    feature_row = build_feature_row(inputs)
    available_cols = [c for c in FEATURE_COLS if c in feature_row.index]

    eff_price = price * (1 - discount_pct / 100)

    # Predict demand at current settings
    x = feature_row[available_cols].values.reshape(1, -1)
    predicted_demand  = max(0, model.predict(x)[0])
    predicted_revenue = predicted_demand * eff_price

    # Revenue curve simulation
    sim_df = simulate_revenue(
        model, feature_row, available_cols,
        price_col="effective_price",
        price_range=(max(1, base_price * 0.4), base_price * 1.8)
    )
    opt = find_optimal_price(sim_df)

    # ── Display results ────────────────────────────────────────
    left, right = st.columns([1, 1.5])

    with left:
        st.subheader("📊 Predictions")
        price_diff = eff_price - opt["optimal_price"]
        delta_label = (f"${abs(price_diff):.2f} {'above' if price_diff > 0 else 'below'} optimal"
                       if abs(price_diff) > 0.5 else "At optimal!")

        st.metric("Your Effective Price", f"${eff_price:.2f}", delta_label,
                  delta_color="inverse")
        st.metric("Predicted Demand",     f"{predicted_demand:.1f} units")
        st.metric("Predicted Revenue",    f"${predicted_revenue:,.2f}")

        st.markdown("---")
        st.subheader("🎯 Optimal Price Recommendation")
        st.success(f"**Optimal Price: ${opt['optimal_price']}**")
        st.info(
            f"At ${opt['optimal_price']} you'd expect:\n\n"
            f"• **{opt['predicted_demand']} units** demand\n\n"
            f"• **${opt['predicted_revenue']:,.2f}** revenue"
        )

        uplift = ((opt['predicted_revenue'] - predicted_revenue)
                  / (predicted_revenue + 1e-6) * 100)
        if uplift > 1:
            st.warning(f"💡 Potential revenue uplift by adjusting price: **+{uplift:.1f}%**")
        else:
            st.success("✅ Your current pricing is near-optimal!")

    with right:
        st.subheader("📈 Revenue vs Price Curve")
        fig, ax = make_dark_fig()
        ax.plot(sim_df["price"], sim_df["predicted_revenue"],
                color="#00d4aa", lw=2.5, label="Revenue curve")
        ax.fill_between(sim_df["price"], sim_df["predicted_revenue"],
                        alpha=0.12, color="#00d4aa")
        ax.axvline(opt["optimal_price"], color="#ffd93d", ls="--", lw=2,
                   label=f"Optimal: ${opt['optimal_price']}")
        ax.axvline(eff_price, color="#ff6b6b", ls="--", lw=1.5,
                   label=f"Your price: ${eff_price:.2f}")
        ax.scatter([opt["optimal_price"]], [opt["predicted_revenue"]],
                   color="#ffd93d", s=100, zorder=5)
        ax.set_xlabel("Price ($)")
        ax.set_ylabel("Predicted Revenue ($)")
        ax.legend(fontsize=9)
        ax.set_title(f"Revenue Simulation — {category}")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(
            lambda x, _: f"${x:,.0f}"))
        st.pyplot(fig)
        plt.close(fig)

    # ── Elasticity curve ───────────────────────────────────────
    st.markdown("---")
    st.subheader("📉 Price Elasticity of Demand")
    df_e = sim_df.copy().reset_index(drop=True)
    df_e["pct_d"] = df_e["predicted_demand"].pct_change() * 100
    df_e["pct_p"] = df_e["price"].pct_change() * 100
    df_e["elast"] = df_e["pct_d"] / (df_e["pct_p"] + 1e-9)
    df_e = df_e.dropna().iloc[1:]

    fig2, ax2 = make_dark_fig()
    colors = ["#ff6b6b" if e < -1 else "#4ecdc4" for e in df_e["elast"]]
    width = (df_e["price"].max() - df_e["price"].min()) / len(df_e)
    ax2.bar(df_e["price"], df_e["elast"], width=width, color=colors, alpha=0.8)
    ax2.axhline(-1, color="#ffd93d", ls="--", lw=1.5, label="Unit elastic (e = -1)")
    ax2.axhline(0,  color="white",   ls=":",  lw=0.8)
    ax2.set_xlabel("Price ($)")
    ax2.set_ylabel("Elasticity")
    ax2.set_title("🔴 Elastic (|e|>1) = sensitive to price  |  🔵 Inelastic = not sensitive")
    ax2.legend(fontsize=9)
    ax2.set_ylim(-8, 3)
    st.pyplot(fig2)
    plt.close(fig2)

    # ── Model comparison ───────────────────────────────────────
    if len(models) > 1:
        st.markdown("---")
        st.subheader("🤖 Model Comparison at Current Settings")
        comp_data = []
        for mname, m in models.items():
            d = max(0, m.predict(x)[0])
            r = d * eff_price
            comp_data.append({"Model": mname, "Predicted Demand": f"{d:.1f}",
                               "Predicted Revenue": f"${r:,.2f}"})
        st.table(pd.DataFrame(comp_data))

    st.markdown("---")
    st.caption("Built with XGBoost · LightGBM · Streamlit | Portfolio project — Walmart Marketplace DS")


if __name__ == "__main__":
    main()
