
import joblib

model_path = "models/best_crop_yield_model.pkl"

# Load saved model
saved_data = joblib.load(model_path)

# Display model information
print("Model loaded successfully!")

print("\nModel Name:")
print(saved_data["model_name"])

print("\nFeatures:")
print(saved_data["features"])

print("\nEvaluation Metrics:")
print(saved_data["metrics"])
