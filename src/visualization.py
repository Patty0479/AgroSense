
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

RESULT_PATH = BASE_DIR / "reports" / "model_comparison.csv"
EVALUATION_PATH = BASE_DIR / "reports" / "evaluation_results.csv"

FIGURE_DIR = BASE_DIR / "reports" / "figures"


# ==========================================
# VISUALIZATION FUNCTION
# ==========================================

def create_visualizations():

    print("\nCreating model visualizations...")

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    results = pd.read_csv(RESULT_PATH)
    evaluation = pd.read_csv(EVALUATION_PATH)

    sns.set_theme(style="whitegrid")

    # ======================================
    # 1. MODEL R2 COMPARISON
    # ======================================

    plt.figure(figsize=(9, 6))

    sns.barplot(
        data=results,
        x="Model",
        y="R2_Score"
    )

    plt.title("Model R2 Score Comparison")
    plt.xlabel("Machine Learning Model")
    plt.ylabel("R2 Score")
    plt.xticks(rotation=15)

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "model_r2_comparison.png",
        dpi=300
    )

    plt.close()

    # ======================================
    # 2. MODEL MAE COMPARISON
    # ======================================

    plt.figure(figsize=(9, 6))

    sns.barplot(
        data=results,
        x="Model",
        y="MAE"
    )

    plt.title("Model MAE Comparison")
    plt.xlabel("Machine Learning Model")
    plt.ylabel("Mean Absolute Error")
    plt.xticks(rotation=15)

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "model_mae_comparison.png",
        dpi=300
    )

    plt.close()

    # ======================================
    # 3. MODEL RMSE COMPARISON
    # ======================================

    plt.figure(figsize=(9, 6))

    sns.barplot(
        data=results,
        x="Model",
        y="RMSE"
    )

    plt.title("Model RMSE Comparison")
    plt.xlabel("Machine Learning Model")
    plt.ylabel("Root Mean Squared Error")
    plt.xticks(rotation=15)

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "model_rmse_comparison.png",
        dpi=300
    )

    plt.close()

    # ======================================
    # 4. EVALUATION METRICS
    # ======================================

    plt.figure(figsize=(8, 5))

    metrics = evaluation[
        ["MAE", "RMSE", "R2_Score"]
    ].melt(
        var_name="Metric",
        value_name="Score"
    )

    sns.barplot(
        data=metrics,
        x="Metric",
        y="Score"
    )

    plt.title("Best Model Evaluation Metrics")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "evaluation_metrics.png",
        dpi=300
    )

    plt.close()

    print("\nVisualizations created successfully!")

    print("Generated charts:")
    print("- model_r2_comparison.png")
    print("- model_mae_comparison.png")
    print("- model_rmse_comparison.png")
    print("- evaluation_metrics.png")


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":
    create_visualizations()
