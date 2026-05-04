"""
main.py
-------
End-to-end pipeline runner for the Dynamic Pricing project.
Run this to execute all steps in order:
  1. Load / generate data
  2. EDA
  3. Feature engineering
  4. Model training & evaluation
  5. Price optimisation
  6. Report generation
"""

import time
from data_loader import load_data
from eda import run_eda
from features import engineer_features, get_X_y, FEATURE_COLS
from train import run_training
from optimize import run_optimization
from report import generate_report


def main():
    t0 = time.time()
    print("\n" + "═" * 60)
    print("  🛒  DYNAMIC PRICING PREDICTION PIPELINE")
    print("═" * 60)

    # ── Step 1: Data ───────────────────────────────────────────
    print("\n[Step 1/5] Data Loading")
    df = load_data("data/pricing_dataset.csv")

    # ── Step 2: EDA ────────────────────────────────────────────
    print("\n[Step 2/5] Exploratory Data Analysis")
    run_eda(df)

    # ── Step 3: Feature Engineering ────────────────────────────
    print("\n[Step 3/5] Feature Engineering")
    df_fe = engineer_features(df)
    X, y = get_X_y(df_fe)
    print(f"  Feature matrix: {X.shape}")

    # ── Step 4: Training ───────────────────────────────────────
    print("\n[Step 4/5] Model Training & Evaluation")
    results = run_training(X, y)

    # ── Step 5: Optimisation ───────────────────────────────────
    print("\n[Step 5/5] Price Optimisation")
    best_model = results["lgb_model"]   # use best-performing
    opt_df = run_optimization(best_model, df_fe, list(X.columns))

    # ── Report ─────────────────────────────────────────────────
    generate_report(results["metrics"], opt_df, list(X.columns))

    elapsed = time.time() - t0
    print(f"\n✅  Full pipeline complete in {elapsed:.1f}s")
    print("   → Models saved to  : models/")
    print("   → Plots saved to   : outputs/")
    print("   → Report saved to  : outputs/REPORT.md")
    print("\n   Run 'streamlit run app.py' to launch the interactive app.\n")


if __name__ == "__main__":
    main()
