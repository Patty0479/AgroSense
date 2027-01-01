
from datasets import load_dataset
from pathlib import Path

print("Downloading agricultural dataset...")

# Load dataset from Hugging Face
ds = load_dataset(
    "light453215/akshatgupta7_crop-yield-in-indian-states-dataset"
)

# Display dataset information
print("\nDataset information:")
print(ds)

# Select the training split if available
split_name = "train" if "train" in ds else list(ds.keys())[0]

df = ds[split_name].to_pandas()

# Display initial records and columns
print("\nDataset columns:")
print(df.columns.tolist())

print("\nFirst five records:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

# Save dataset locally
output_path = Path("data/raw/crop_yield.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(output_path, index=False)

print(f"\nDataset saved successfully: {output_path}")
