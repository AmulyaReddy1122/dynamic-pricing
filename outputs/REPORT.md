# 🛒 Dynamic Pricing Prediction — Final Report

**Generated:** 2026-05-05 00:08

---

## 1. Executive Summary

This project builds an end-to-end **dynamic pricing** system for an e-commerce marketplace. Using historical sales, competitor pricing, and temporal signals, we train machine learning models to predict demand and simulate revenue across price points to identify the **optimal price** for each product category.

**Business Impact:**
- Replaces static, gut-based pricing with data-driven optimisation
- Identifies price points that maximise revenue while remaining competitive
- Reduces pricing analyst time through automation
- Provides real-time elasticity insight across categories

---

## 2. Dataset
| Property | Value |
|----------|-------|
| Source   | Synthetic retail dataset (Kaggle-style) |
| Records  | 8,000 |
| Categories | Electronics, Clothing, Home & Kitchen, Sports, Beauty, Toys |
| Target   | Demand (units sold per 3-hour window) |
| Features | 35 engineered features |

---

## 3. Feature Engineering
| Feature Group | Examples |
|---------------|----------|
| Price vs Competitor | `price_ratio_vs_comp`, `price_pct_diff`, `is_cheaper_than_comp` |
| Discount Signals | `discount_pct`, `discount_value`, `discount_x_peak` |
| Cyclical Time | `hour_sin/cos`, `dow_sin/cos`, `month_sin/cos` |
| Lag & Rolling | `lag_demand`, `rolling_demand_3`, `rolling_demand_7` |
| Product Signals | `seller_rating`, `stock_level`, `low_stock_flag` |
| Interactions | `price_x_rating`, `comp_diff_x_stock` |

---

## 4. Model Performance
| Model | RMSE | MAE | R² | MAPE |
|-------|------|-----|----|------|
| XGBoost ⭐ | 2.8844 | 1.4080 | 0.9441 | 13.92% |
| LightGBM | 3.1188 | 1.4945 | 0.9346 | 14.50% |

**Best Model:** XGBoost (lowest RMSE = 2.8844)

---

## 5. Price Optimisation Results
| Category | Optimal Price ($) | Predicted Demand | Predicted Revenue ($) |
|----------|-------------------|------------------|-----------------------|
| Electronics | 171.02 | 66.0 | 11,288.86 |
| Home & Kitchen | 176.53 | 8.4 | 1,477.11 |
| Sports | 130.16 | 7.1 | 923.80 |
| Clothing | 96.23 | 5.5 | 532.35 |
| Beauty | 20.51 | 10.2 | 209.67 |
| Toys | 51.21 | 3.0 | 155.82 |

---

## 6. Key Insights
- **Electronics** shows high price elasticity — small discounts drive disproportionate demand
- **Beauty** products are relatively inelastic — margin can be protected
- Peak hours (11-14h, 19-22h) significantly boost demand across all categories
- Pricing below competitor drives +15% avg demand lift
- Weekend demand uplift: ~15% above weekday baseline

---

## 7. Files & Artefacts
```
dynamic-pricing/
├── data_loader.py        # Dataset generation & loading
├── eda.py                # Exploratory data analysis
├── features.py           # Feature engineering pipeline
├── train.py              # XGBoost & LightGBM training
├── optimize.py           # Revenue simulation & price optimisation
├── report.py             # This report generator
├── main.py               # End-to-end pipeline runner
├── app.py                # Streamlit interactive app
├── models/
│   ├── xgboost_demand.pkl
│   └── lightgbm_demand.pkl
└── outputs/
    ├── eda/              # All EDA plots
    ├── *.png             # Training & optimisation plots
    └── REPORT.md         # This file
```

---

## 8. Tech Stack
Python · Pandas · NumPy · Scikit-learn · XGBoost · LightGBM · Matplotlib · Seaborn · Streamlit

---

*Built as a portfolio project demonstrating end-to-end ML for e-commerce pricing — aligned to Walmart Global Tech Marketplace Data Science.*