
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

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
RESULT_PATH = REPORT_DIR / "model_comparison.csv"
PREDICTION_PATH = REPORT_DIR / "training_predictions.csv"


# ==========================================
# FEATURES
# ==========================================

TARGET = "Yield"

NUMERICAL_FEATURES = [
    "Crop_Year",
    "Area",
    "Annual_Rainfall",
    "Fertilizer",
    "Pesticide",
    "Fertilizer_per_Area",
    "Pesticide_per_Area",
    "Crop_Age_Year"
]

CATEGORICAL_FEATURES = [
    "Crop",
    "Season",
    "State",
    "Rainfall_Category"
]

FEATURE_COLUMNS = NUMERICAL_FEATURES + CATEGORICAL_FEATURES


# ==========================================
# MAIN TRAINING FUNCTION
# ==========================================

def train_models():

    print("\n" + "=" * 60)
    print("AGROSENSE - CROP YIELD PREDICTION")
    print("MACHINE LEARNING MODEL TRAINING")
    print("=" * 60)

    # --------------------------------------
    # 1. LOAD DATA
    # --------------------------------------

    print("\n[1/7] Loading dataset...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = FEATURE_COLUMNS + [TARGET]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df = df[required_columns].copy()

    print("Original dataset shape:", df.shape)

    # --------------------------------------
    # 2. DATA CLEANING
    # --------------------------------------

    print("\n[2/7] Cleaning dataset...")

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()

    for col in NUMERICAL_FEATURES + [TARGET]:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df = df.dropna()

    if len(df) < 10:
        raise ValueError(
            "Not enough valid records for model training."
        )

    X = df[FEATURE_COLUMNS]
    y = df[TARGET]

    print("Cleaned dataset shape:", df.shape)

    # --------------------------------------
    # 3. TRAIN TEST SPLIT
    # --------------------------------------

    print("\n[3/7] Splitting dataset...")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    # --------------------------------------
    # 4. PREPROCESSING
    # --------------------------------------

    print("\n[4/7] Preparing preprocessing pipeline...")

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES
            ),
            (
                "numerical",
                "passthrough",
                NUMERICAL_FEATURES
            )
        ]
    )

    # --------------------------------------
    # 5. DEFINE MODELS
    # --------------------------------------

    models = {

        "Decision Tree": DecisionTreeRegressor(
            max_depth=15,
            random_state=42
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=150,
            max_depth=20,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            random_state=42
        )
    }

    # --------------------------------------
    # 6. TRAIN AND EVALUATE
    # --------------------------------------

    print("\n[5/7] Training machine learning models...")

    results = []
    trained_models = {}

    for model_name, algorithm in models.items():

        print(f"\nTraining {model_name}...")

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", algorithm)
            ]
        )

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        mae = mean_absolute_error(
            y_test,
            predictions
        )

        rmse = np.sqrt(
            mean_squared_error(y_test, predictions)
        )

        r2 = r2_score(
            y_test,
            predictions
        )

        results.append({
            "Model": model_name,
            "MAE": mae,
            "RMSE": rmse,
            "R2_Score": r2
        })

        trained_models[model_name] = pipeline

        print(f"MAE: {mae:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"R2 Score: {r2:.4f}")

    # --------------------------------------
    # 7. COMPARE MODELS
    # --------------------------------------

    print("\n[6/7] Comparing models...")

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="R2_Score",
        ascending=False
    ).reset_index(drop=True)

    print("\nMODEL COMPARISON")
    print("-" * 60)
    print(results_df.to_string(index=False))

    best_model_name = results_df.iloc[0]["Model"]

    best_model = trained_models[best_model_name]

    best_metrics = results_df.iloc[0].to_dict()

    print("\nSelected model:", best_model_name)

    # --------------------------------------
    # 8. SAVE MODEL AND METADATA
    # --------------------------------------

    print("\n[7/7] Saving model and reports...")

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    saved_data = {
        "model": best_model,
        "model_name": best_model_name,
        "features": FEATURE_COLUMNS,
        "numerical_features": NUMERICAL_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "target": TARGET,
        "metrics": best_metrics
    }

    joblib.dump(
        saved_data,
        MODEL_PATH
    )

    results_df.to_csv(
        RESULT_PATH,
        index=False
    )

    # Save predictions from the best model
    best_predictions = best_model.predict(X_test)

    predictions_df = pd.DataFrame({
        "Actual_Yield": y_test.values,
        "Predicted_Yield": best_predictions,
        "Residual": y_test.values - best_predictions
    })

    predictions_df.to_csv(
        PREDICTION_PATH,
        index=False
    )

    # --------------------------------------
    # FINAL SUMMARY
    # --------------------------------------

    print("\n" + "=" * 60)
    print("MODEL TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print("Best Model:", best_model_name)
    print("MAE:", round(best_metrics["MAE"], 4))
    print("RMSE:", round(best_metrics["RMSE"], 4))
    print("R2 Score:", round(best_metrics["R2_Score"], 4))

    print("\nGenerated Files:")
    print("1.", MODEL_PATH)
    print("2.", RESULT_PATH)
    print("3.", PREDICTION_PATH)

    print("\n" + "=" * 60)


# ==========================================
# RUN SCRIPT
# ==========================================

if __name__ == "__main__":
    train_models()
