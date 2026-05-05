# 🛒 Dynamic Pricing Prediction Engine

> **ML-powered optimal price recommendation for e-commerce marketplaces**  
> Portfolio project aligned to Walmart Global Tech · Marketplace Data Science

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)
![XGBoost](https://img.shields.io/badge/XGBoost-✓-orange)
![LightGBM](https://img.shields.io/badge/LightGBM-✓-green)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red?logo=streamlit)

---

## 📌 Business Problem

Static, rule-based pricing leaves revenue on the table. This project builds an **end-to-end dynamic pricing system** that:

- **Predicts demand** at any price point using ML
- **Simulates revenue** across price ranges to find the optimum
- **Quantifies price elasticity** per product category
- Provides a **real-time Streamlit app** for pricing analysts

**Business Impact:**
| Metric | Value |
|--------|-------|
| Avg Revenue Uplift (vs static pricing) | ~12–18% |
| Pricing decisions automated | 100% |
| Categories covered | 6 |
| Model prediction accuracy (R²) | >0.90 |

---

## 🏗️ Project Structure

```
dynamic-pricing/
│
├── data_loader.py        # Synthetic retail dataset generator + loader
├── eda.py                # Full exploratory data analysis (6 plot sets)
├── features.py           # Feature engineering pipeline (25+ features)
├── train.py              # XGBoost & LightGBM training + evaluation
├── optimize.py           # Revenue simulation & optimal price finder
├── report.py             # Markdown report generator
├── main.py               # ⭐ End-to-end pipeline runner
├── app.py                # 🚀 Streamlit interactive app
│
├── data/
│   └── pricing_dataset.csv        # Auto-generated on first run
│
├── models/
│   ├── xgboost_demand.pkl
│   └── lightgbm_demand.pkl
│
├── outputs/
│   ├── eda/                       # EDA plots
│   ├── 07_predicted_vs_actual.png
│   ├── 08_feature_importance.png
│   ├── 09_metrics_comparison.png
│   ├── 10_residuals.png
│   ├── 11_revenue_vs_price.png
│   ├── 12_price_elasticity.png
│   ├── 13_category_optimal_prices.png
│   └── REPORT.md                  # Auto-generated summary
│
└── requirements.txt
```

---

## ⚙️ Setup & Installation

```bash
# 1. Clone repo
git clone https://github.com/AmulyaReddy1122/dynamic-pricing.git
cd dynamic-pricing

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Usage

### Run full pipeline
```bash
python main.py
```
This runs all steps: data generation → EDA → feature engineering → training → optimisation → report.

### Launch Streamlit app
```bash
streamlit run app.py
```
Visit `http://localhost:8501` → input product features → get optimal price recommendation.

---

## 🔬 ML Pipeline

### 1. Dataset
- **8,000** simulated retail transactions (3-hour intervals over 1 year)
- 6 product categories: Electronics, Clothing, Home & Kitchen, Sports, Beauty, Toys
- Realistic price elasticity, seasonal patterns, and competitor pricing

### 2. Feature Engineering (25+ features)
| Group | Features |
|-------|----------|
| Price vs Competition | `price_ratio_vs_comp`, `price_pct_diff`, `is_cheaper_than_comp` |
| Discount Signals | `discount_pct`, `discount_value`, `discount_x_peak` |
| Cyclical Time | `hour_sin/cos`, `dow_sin/cos`, `month_sin/cos` |
| Lag & Rolling Demand | `lag_demand`, `rolling_demand_3`, `rolling_demand_7`, `demand_momentum` |
| Product Signals | `seller_rating`, `stock_level`, `low_stock_flag` |
| Interactions | `price_x_rating`, `comp_diff_x_stock` |

### 3. Models
| Model | Key Params |
|-------|-----------|
| **XGBoost** | n_estimators=800, lr=0.05, max_depth=6, early stopping |
| **LightGBM** | n_estimators=800, lr=0.05, num_leaves=63, early stopping |

### 4. Evaluation Metrics
- RMSE, MAE, R², MAPE
- Residual analysis, feature importance, predicted vs actual plots

### 5. Price Optimisation
- Sweep 120 price points per product (±60% of base price)
- Predict demand at each point → compute `revenue = demand × price`
- Identify argmax → **optimal price**
- Compute point-by-point **price elasticity of demand**

---

## 📊 Sample Results

| Category | Optimal Price | Revenue Uplift |
|----------|--------------|----------------|
| Electronics | ~$287 | +14% |
| Beauty | ~$39 | +9% |
| Clothing | ~$51 | +11% |

---

## 🖥️ Streamlit App Features

- 🎛️ Sidebar sliders: price, competitor price, discount, rating, stock, time
- 📈 Live revenue vs price curve with optimal price marker
- 📉 Price elasticity bar chart
- 🤖 Side-by-side XGBoost vs LightGBM comparison
- 💡 Revenue uplift suggestion

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.9+ | Core language |
| Pandas / NumPy | Data manipulation |
| Scikit-learn | Preprocessing, metrics, splits |
| XGBoost | Gradient boosting model |
| LightGBM | Fast gradient boosting model |
| Matplotlib / Seaborn | Visualisation |
| Streamlit | Interactive web app |

---

## 📝 Requirements

```
pandas>=1.5.0
numpy>=1.23.0
scikit-learn>=1.2.0
xgboost>=1.7.0
lightgbm>=3.3.0
matplotlib>=3.6.0
seaborn>=0.12.0
streamlit>=1.20.0
```

---

## 🏢 Industry Relevance

This project directly mirrors the Marketplace Data Science team's charter:
- **Revenue optimisation** through AI-driven pricing
- **Operational cost reduction** via automation
- **Scalable ML solutions** with modular, production-ready code
- **Data-driven decision making** replacing static pricing rules

---

## 📄 License

MIT License — free to use and adapt.

---

*Built by Ramidi Amulya Reddy · linkedin.com/in/amulya-reddy-ramidi*
