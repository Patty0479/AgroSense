
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project paths
DATA_PATH = Path("data/raw/crop_yield.csv")
REPORT_PATH = Path("reports")
FIGURE_PATH = REPORT_PATH / "figures"

FIGURE_PATH.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

print("=" * 50)
print("AGROSENSE - EXPLORATORY DATA ANALYSIS")
print("=" * 50)

# 1. Dataset overview
print("\n1. Dataset Shape:")
print(df.shape)

print("\n2. Column Information:")
print(df.info())

print("\n3. Statistical Summary:")
print(df.describe())

# 2. Missing values
print("\n4. Missing Values:")
print(df.isnull().sum())

# 3. Duplicate records
print("\n5. Duplicate Records:")
print(df.duplicated().sum())

# 4. Unique values
print("\n6. Unique Crops:", df["Crop"].nunique())
print("Unique States:", df["State"].nunique())
print("Unique Seasons:", df["Season"].nunique())

# 5. Crop distribution
plt.figure(figsize=(12, 6))
df["Crop"].value_counts().head(15).plot(kind="bar")
plt.title("Top 15 Crops by Number of Records")
plt.xlabel("Crop")
plt.ylabel("Number of Records")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(FIGURE_PATH / "crop_distribution.png")
plt.close()

# 6. Annual rainfall distribution
plt.figure(figsize=(10, 5))
sns.histplot(df["Annual_Rainfall"].dropna(), bins=40, kde=True)
plt.title("Annual Rainfall Distribution")
plt.xlabel("Annual Rainfall")
plt.tight_layout()
plt.savefig(FIGURE_PATH / "rainfall_distribution.png")
plt.close()

# 7. Yield distribution
plt.figure(figsize=(10, 5))
sns.histplot(df["Yield"].dropna(), bins=50, kde=True)
plt.title("Crop Yield Distribution")
plt.xlabel("Yield")
plt.tight_layout()
plt.savefig(FIGURE_PATH / "yield_distribution.png")
plt.close()

# 8. Correlation analysis
numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(10, 7))
sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(FIGURE_PATH / "correlation_heatmap.png")
plt.close()

print("\nEDA completed successfully!")
print("Charts saved in reports/figures/")
