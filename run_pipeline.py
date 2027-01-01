
import subprocess
import sys

from pathlib import Path


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

SCRIPTS = [
    ("Exploratory Data Analysis", "src/eda.py"),
    ("Data Cleaning", "src/data_processing.py"),
    ("Feature Engineering", "src/feature_engineering.py"),
    ("Model Training", "src/model_training.py"),
    ("Model Evaluation", "src/evaluation.py"),
    ("Model Visualization", "src/visualization.py")
]


# ==========================================
# PIPELINE EXECUTION
# ==========================================

def run_pipeline():

    print("\n" + "=" * 60)
    print("       AGROSENSE - COMPLETE ML PIPELINE")
    print("=" * 60)

    for step_name, script_path in SCRIPTS:

        print("\n" + "-" * 60)
        print(f"STARTING: {step_name}")
        print("-" * 60)

        full_script_path = BASE_DIR / script_path

        if not full_script_path.exists():
            print(f"ERROR: Script not found: {full_script_path}")
            sys.exit(1)

        result = subprocess.run(
            [sys.executable, str(full_script_path)],
            cwd=BASE_DIR
        )

        if result.returncode != 0:
            print(f"\nFAILED: {step_name}")
            sys.exit(result.returncode)

        print(f"\nCOMPLETED: {step_name}")

    print("\n" + "=" * 60)
    print("AGROSENSE PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 60)


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":
    run_pipeline()
