
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "featured_crop_yield.csv"
MODEL_PATH = BASE_DIR / "models" / "best_crop_yield_model.pkl"

REPORT_DIR = BASE_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

RESULT_PATH = REPORT_DIR / "evaluation_results.csv"
PREDICTION_PATH = REPORT_DIR / "prediction_results.csv"


# ==========================================
# EVALUATION FUNCTION
# ==========================================

def evaluate_model():

    print("\n" + "=" * 60)
    print("AGROSENSE - MODEL EVALUATION")
    print("=" * 60)

    # Load dataset
    print("\nLoading dataset...")

    df = pd.read_csv(DATA_PATH)

    # Load saved model
    print("Loading trained model...")

    saved_data = joblib.load(MODEL_PATH)

    model = saved_data["model"]
    model_name = saved_data["model_name"]
    features = saved_data["features"]

    print("Model:", model_name)

    # Prepare data
    target = saved_data.get("target", "Yield")

    df = df[features + [target]].copy()

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()

    X = df[features]
    y = df[target]

    # Same train-test split as training
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    # Generate predictions
    print("\nGenerating predictions...")

    predictions = model.predict(X_test)

    # Calculate metrics
    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    # Print results
    print("\nMODEL EVALUATION RESULTS")
    print("-" * 50)

    print("Model:", model_name)
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2 Score: {r2:.4f}")

    # Create output folders
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    # Save predictions
    predictions_df = pd.DataFrame({
        "Actual_Yield": y_test.values,
        "Predicted_Yield": predictions,
        "Residual": y_test.values - predictions
    })

    predictions_df.to_csv(
        PREDICTION_PATH,
        index=False
    )

    # Save metrics
    metrics_df = pd.DataFrame([{
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2_Score": r2
    }])

    metrics_df.to_csv(
        RESULT_PATH,
        index=False
    )

    # ======================================
    # ACTUAL VS PREDICTED PLOT
    # ======================================

    plt.figure(figsize=(8, 6))

    plt.scatter(
        y_test,
        predictions,
        alpha=0.5
    )

    min_value = min(y_test.min(), predictions.min())
    max_value = max(y_test.max(), predictions.max())

    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        linestyle="--"
    )

    plt.xlabel("Actual Yield")
    plt.ylabel("Predicted Yield")
    plt.title("Actual vs Predicted Crop Yield")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "actual_vs_predicted.png",
        dpi=300
    )

    plt.close()

    # ======================================
    # RESIDUAL DISTRIBUTION
    # ======================================

    residuals = y_test.values - predictions

    plt.figure(figsize=(8, 6))

    plt.hist(
        residuals,
        bins=40,
        edgecolor="black"
    )

    plt.xlabel("Residual Error")
    plt.ylabel("Frequency")
    plt.title("Residual Distribution")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "residual_distribution.png",
        dpi=300
    )

    plt.close()

    # ======================================
    # FINAL SUMMARY
    # ======================================

    print("\nEVALUATION COMPLETED SUCCESSFULLY!")

    print("\nGenerated Files:")
    print("1.", RESULT_PATH)
    print("2.", PREDICTION_PATH)
    print("3.", FIGURE_DIR / "actual_vs_predicted.png")
    print("4.", FIGURE_DIR / "residual_distribution.png")

    print("\n" + "=" * 60)


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":
    evaluate_model()
