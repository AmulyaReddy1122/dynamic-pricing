"""
train.py
--------
Trains two gradient-boosting models for demand prediction:
  • Model A  – sklearn GradientBoostingRegressor  (mirrors XGBoost)
  • Model B  – sklearn HistGradientBoostingRegressor (mirrors LightGBM)

NOTE: In a real env with network access, swap these for:
  xgboost.XGBRegressor  and  lgb.LGBMRegressor
  The rest of the pipeline is identical.
"""

import os, pickle, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor

warnings.filterwarnings("ignore")

MODELS_DIR  = "models"
OUTPUTS_DIR = "outputs"

plt.rcParams.update({
    "figure.dpi": 130, "figure.facecolor": "#0f1117",
    "axes.facecolor": "#1a1d27", "axes.edgecolor": "#3a3d4d",
    "axes.labelcolor": "#e0e0e0", "axes.titlecolor": "#ffffff",
    "xtick.color": "#aaaaaa", "ytick.color": "#aaaaaa",
    "text.color": "#e0e0e0", "grid.color": "#2a2d3d",
    "grid.alpha": 0.5, "legend.facecolor": "#1a1d27",
})
PALETTE = ["#00d4aa", "#ff6b6b", "#4ecdc4", "#ffd93d", "#a78bfa", "#f97316"]


def compute_metrics(y_true, y_pred, model_name):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((np.array(y_true) - np.array(y_pred)) / (np.array(y_true) + 1e-6))) * 100
    metrics = {"model": model_name, "RMSE": rmse, "MAE": mae, "R2": r2, "MAPE": mape}
    print(f"\n  {'─'*45}\n  📊  {model_name}\n  {'─'*45}")
    print(f"  RMSE : {rmse:.4f}\n  MAE  : {mae:.4f}\n  R²   : {r2:.4f}\n  MAPE : {mape:.2f}%")
    return metrics


def train_xgboost(X_train, y_train, X_val=None, y_val=None):
    print("\n[Train] Training GradientBoostingRegressor (XGBoost-equivalent) …")
    model = GradientBoostingRegressor(
        n_estimators=400, learning_rate=0.05, max_depth=5,
        subsample=0.8, max_features=0.8, min_samples_leaf=10, random_state=42,
    )
    model.fit(X_train, y_train)
    print("  Done.")
    return model


def train_lightgbm(X_train, y_train, X_val=None, y_val=None):
    print("\n[Train] Training HistGradientBoostingRegressor (LightGBM-equivalent) …")
    model = HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.05, max_leaf_nodes=63,
        min_samples_leaf=20, l2_regularization=1.0, random_state=42,
    )
    model.fit(X_train, y_train)
    print("  Done.")
    return model


def _save(fig, name):
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    path = f"{OUTPUTS_DIR}/{name}.png"
    fig.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  [Train] Saved → {path}")


def plot_predicted_vs_actual(y_test, preds_dict):
    n = len(preds_dict)
    fig, axes = plt.subplots(1, n, figsize=(7*n, 6))
    if n == 1: axes = [axes]
    for ax, (name, y_pred) in zip(axes, preds_dict.items()):
        color = PALETTE[list(preds_dict.keys()).index(name) % len(PALETTE)]
        ax.scatter(y_test, y_pred, alpha=0.25, s=10, color=color)
        lims = [min(float(min(y_test)), float(min(y_pred))),
                max(float(max(y_test)), float(max(y_pred)))]
        ax.plot(lims, lims, "w--", lw=1.5, label="Perfect fit")
        ax.set_xlabel("Actual Demand"); ax.set_ylabel("Predicted Demand")
        ax.set_title(f"{name}\nPredicted vs Actual"); ax.legend()
    fig.tight_layout(); _save(fig, "07_predicted_vs_actual")


def plot_feature_importance(xgb_model, lgb_model, feature_names):
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    for model, label, color, ax in [
        (xgb_model, "XGBoost (GBR)",    "#00d4aa", axes[0]),
        (lgb_model,  "LightGBM (HGBR)", "#ff6b6b", axes[1]),
    ]:
        if hasattr(model, "feature_importances_"):
            imp = pd.Series(model.feature_importances_, index=feature_names).nlargest(20).sort_values()
        else:
            imp = pd.Series(np.ones(min(20, len(feature_names))), index=feature_names[:20])
        ax.barh(imp.index, imp.values, color=color, alpha=0.85)
        ax.set_title(f"{label} – Feature Importance (Top 20)")
        ax.set_xlabel("Importance Score")
    fig.tight_layout(); _save(fig, "08_feature_importance")


def plot_metrics_comparison(metrics_list):
    mdf = pd.DataFrame(metrics_list).set_index("model")
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    for ax, metric in zip(axes, ["RMSE", "MAE", "R2", "MAPE"]):
        vals = mdf[metric]; colors = [PALETTE[i] for i in range(len(vals))]
        bars = ax.bar(vals.index, vals.values, color=colors, alpha=0.85)
        for bar, val in zip(bars, vals.values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + vals.max()*0.01,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=10)
        ax.set_title(f"Model Comparison – {metric}"); ax.set_ylabel(metric)
        ax.set_xticks(range(len(vals))); ax.set_xticklabels(vals.index, rotation=10)
    fig.tight_layout(); _save(fig, "09_metrics_comparison")


def plot_residuals(y_test, preds_dict):
    fig, axes = plt.subplots(1, len(preds_dict), figsize=(7*len(preds_dict), 5))
    if len(preds_dict) == 1: axes = [axes]
    for ax, (name, y_pred) in zip(axes, preds_dict.items()):
        residuals = np.array(y_test) - np.array(y_pred)
        ax.hist(residuals, bins=50,
                color=PALETTE[list(preds_dict.keys()).index(name) % len(PALETTE)],
                alpha=0.8, edgecolor="none")
        ax.axvline(0, color="white", ls="--", lw=1.5)
        ax.set_title(f"{name} – Residuals"); ax.set_xlabel("Residual (Actual − Predicted)")
    fig.tight_layout(); _save(fig, "10_residuals")


def save_model(model, filename):
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = f"{MODELS_DIR}/{filename}"
    with open(path, "wb") as f: pickle.dump(model, f)
    print(f"  [Train] Model saved → {path}")


def load_model(filename):
    with open(f"{MODELS_DIR}/{filename}", "rb") as f: return pickle.load(f)


def run_training(X, y):
    print("\n[Train] Splitting data …")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.15, random_state=42)
    print(f"  Train: {X_tr.shape} | Val: {X_val.shape} | Test: {X_test.shape}")

    xgb_model = train_xgboost(X_tr, y_tr, X_val, y_val)
    lgb_model  = train_lightgbm(X_tr, y_tr, X_val, y_val)
    xgb_pred = xgb_model.predict(X_test)
    lgb_pred  = lgb_model.predict(X_test)

    metrics_xgb = compute_metrics(y_test, xgb_pred, "XGBoost")
    metrics_lgb  = compute_metrics(y_test, lgb_pred,  "LightGBM")
    metrics_list = [metrics_xgb, metrics_lgb]

    preds = {"XGBoost": xgb_pred, "LightGBM": lgb_pred}
    plot_predicted_vs_actual(y_test.values, preds)
    plot_feature_importance(xgb_model, lgb_model, list(X.columns))
    plot_metrics_comparison(metrics_list)
    plot_residuals(y_test.values, preds)

    save_model(xgb_model, "xgboost_demand.pkl")
    save_model(lgb_model,  "lightgbm_demand.pkl")

    return {"xgb_model": xgb_model, "lgb_model": lgb_model,
            "X_test": X_test, "y_test": y_test,
            "xgb_pred": xgb_pred, "lgb_pred": lgb_pred, "metrics": metrics_list}
