
import pandas as pd
from pathlib import Path

# File paths
INPUT_PATH = Path("data/raw/crop_yield.csv")
OUTPUT_PATH = Path("data/processed/cleaned_crop_yield.csv")

def clean_data():

    print("Loading dataset...")
    df = pd.read_csv(INPUT_PATH)

    original_rows = len(df)

    # Remove duplicate records
    df = df.drop_duplicates()

    # Remove rows with missing essential values
    essential_columns = [
        "Crop", "Crop_Year", "Season", "State",
        "Area", "Production", "Yield"
    ]

    df = df.dropna(subset=essential_columns)

    # Standardize categorical columns
    for column in ["Crop", "Season", "State"]:
        df[column] = df[column].astype(str).str.strip()

    # Convert numerical columns
    numerical_columns = [
        "Crop_Year", "Area", "Production",
        "Annual_Rainfall", "Fertilizer",
        "Pesticide", "Yield"
    ]

    for column in numerical_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Remove rows with invalid numerical values
    df = df.dropna(subset=numerical_columns)

    # Remove invalid values
    df = df[
        (df["Area"] > 0) &
        (df["Production"] >= 0) &
        (df["Annual_Rainfall"] >= 0) &
        (df["Fertilizer"] >= 0) &
        (df["Pesticide"] >= 0) &
        (df["Yield"] >= 0)
    ]

    # Save cleaned dataset
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print("\nDATA CLEANING SUMMARY")
    print("---------------------")
    print("Original rows:", original_rows)
    print("Cleaned rows:", len(df))
    print("Removed rows:", original_rows - len(df))
    print("Missing values remaining:", df.isnull().sum().sum())
    print("Duplicate rows remaining:", df.duplicated().sum())
    print("\nCleaned dataset saved:", OUTPUT_PATH)

    return df


if __name__ == "__main__":
    clean_data()
