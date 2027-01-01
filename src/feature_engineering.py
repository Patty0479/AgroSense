
import pandas as pd
from pathlib import Path

INPUT_PATH = Path("data/processed/cleaned_crop_yield.csv")
OUTPUT_PATH = Path("data/processed/featured_crop_yield.csv")


def engineer_features():

    print("Loading cleaned dataset...")

    df = pd.read_csv(INPUT_PATH)

    # Production per cultivated area
    df["Production_per_Area"] = (
        df["Production"] / df["Area"]
    )

    # Fertilizer usage per area
    df["Fertilizer_per_Area"] = (
        df["Fertilizer"] / df["Area"]
    )

    # Pesticide usage per area
    df["Pesticide_per_Area"] = (
        df["Pesticide"] / df["Area"]
    )

    # Rainfall categories based on dataset distribution
    df["Rainfall_Category"] = pd.qcut(
        df["Annual_Rainfall"].rank(method="first"),
        q=3,
        labels=["Low", "Medium", "High"]
    )

    # Years since the earliest crop year
    df["Crop_Age_Year"] = (
        df["Crop_Year"] - df["Crop_Year"].min()
    )

    # Save engineered dataset
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(OUTPUT_PATH, index=False)

    print("\nFEATURE ENGINEERING COMPLETED")
    print("--------------------------------")
    print("Dataset shape:", df.shape)

    print("\nNew features:")
    print([
        "Production_per_Area",
        "Fertilizer_per_Area",
        "Pesticide_per_Area",
        "Rainfall_Category",
        "Crop_Age_Year"
    ])

    print("\nFirst five records:")
    print(df.head())

    print("\nSaved to:", OUTPUT_PATH)

    return df


if __name__ == "__main__":
    engineer_features()
