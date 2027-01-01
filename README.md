# 🌾 AgroSense – Crop Yield Prediction

<p align="center">
  <strong>An End-to-End Data Science & Machine Learning Project</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/Machine%20Learning-Regression-orange" alt="Machine Learning">
  <img src="https://img.shields.io/badge/Framework-Scikit--learn-F7931E?logo=scikitlearn" alt="Scikit-learn">
  <img src="https://img.shields.io/badge/Analysis-Jupyter-orange?logo=jupyter" alt="Jupyter">
  <img src="https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit" alt="Streamlit">
</p>

## 📌 Overview

**AgroSense** is an end-to-end Data Science and Machine Learning project that analyzes historical agricultural data and predicts crop yield across Indian states.

The project uses historical information about crops, cultivation seasons, agricultural areas, rainfall, fertilizer usage, pesticide usage, and crop production to explore agricultural patterns and build predictive regression models.

It demonstrates a complete machine learning workflow, from raw data exploration and preprocessing to model training, evaluation, and prediction.

## 🎯 Project Objectives

- Analyze historical agricultural data from Indian states.
- Explore crop-wise and state-wise agricultural patterns.
- Understand relationships between rainfall, fertilizer, pesticide usage, and crop yield.
- Clean and preprocess raw agricultural data.
- Perform feature engineering.
- Train and compare multiple regression algorithms.
- Evaluate model performance using standard regression metrics.
- Build a reusable crop yield prediction model.

## 📊 Dataset Information

**Dataset:** Indian Crop Yield Dataset

**Source:** [Hugging Face – Crop Yield Dataset](https://huggingface.co/datasets/light453215/akshatgupta7_crop-yield-in-indian-states-dataset)

| Property | Details |
|---|---|
| Dataset records | 19,689 |
| Original columns | 10 |
| Data domain | Agriculture |
| Geographic coverage | Indian states |
| Problem type | Regression |
| Target variable | Yield |

### Dataset Features

| Feature | Description |
|---|---|
| Crop | Name of the crop |
| Crop_Year | Cultivation year |
| Season | Agricultural season |
| State | Indian state |
| Area | Cultivated area |
| Production | Total crop production |
| Annual_Rainfall | Annual rainfall |
| Fertilizer | Fertilizer usage |
| Pesticide | Pesticide usage |
| Yield | Crop yield (target variable) |

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Manipulation | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Model Serialization | Joblib |
| Development | VS Code, Jupyter Notebook |
| Web Application | Streamlit |
| Version Control | Git, GitHub |

## 🔍 Project Workflow

1. **Data Collection:** Load the agricultural dataset.
2. **Data Exploration:** Examine dataset structure, distributions, missing values, and correlations.
3. **Data Cleaning:** Handle duplicates, missing values, invalid records, and categorical inconsistencies.
4. **Feature Engineering:** Create additional agricultural features.
5. **Model Training:** Train three regression algorithms.
6. **Model Comparison:** Compare models using MAE, RMSE, and R².
7. **Model Evaluation:** Analyze predictions and residuals.
8. **Prediction:** Use the saved model to predict crop yield.
9. **Deployment Interface:** Provide a Streamlit-based prediction application.

## 📈 Exploratory Data Analysis

The following visualizations are generated during the analysis.

### 1. Crop Distribution

Shows the distribution of agricultural records across different crop types.

![Crop Distribution](reports/figures/crop_distribution.png)

### 2. State-wise Agricultural Records

Explores the distribution of agricultural records across Indian states.

*Generated in the Jupyter Notebook.*

### 3. Annual Rainfall Distribution

Examines the distribution of annual rainfall.

![Rainfall Distribution](reports/figures/rainfall_distribution.png)

### 4. Crop Yield Distribution

Visualizes the distribution of the target variable.

![Yield Distribution](reports/figures/yield_distribution.png)

### 5. Correlation Heatmap

Explores relationships among numerical agricultural variables.

![Correlation Heatmap](reports/figures/correlation_heatmap.png)

## ⚙️ Feature Engineering

The following additional features are generated:

| Engineered Feature | Description |
|---|---|
| Production_per_Area | Production divided by cultivated area |
| Fertilizer_per_Area | Fertilizer usage per unit area |
| Pesticide_per_Area | Pesticide usage per unit area |
| Rainfall_Category | Categorizes rainfall into Low, Medium, and High |
| Crop_Age_Year | Derived year-based feature |

**Note:** `Production_per_Area` is excluded from model inputs because it may directly represent or reveal the target variable, Yield.

## 🤖 Machine Learning Models

Three regression algorithms are implemented and compared.

### Algorithms

1. Decision Tree Regressor
2. Random Forest Regressor
3. Gradient Boosting Regressor

### Evaluation Metrics

| Metric | Purpose | Preferred Result |
|---|---|---|
| MAE | Average absolute prediction error | Lower |
| RMSE | Penalizes larger prediction errors | Lower |
| R² Score | Measures explained variance | Higher |

### Model Comparison

![R2 Score Comparison](reports/figures/model_r2_comparison.png)

![MAE Comparison](reports/figures/model_mae_comparison.png)

![RMSE Comparison](reports/figures/model_rmse_comparison.png)

The best-performing model is selected based on the model comparison results and saved for future predictions.

## 📉 Model Evaluation

### Actual vs Predicted Values

Compares the model's predicted crop yields with the actual values.

![Actual vs Predicted](reports/figures/actual_vs_predicted.png)

### Residual Distribution

Examines the distribution of prediction errors.

![Residual Distribution](reports/figures/residual_distribution.png)

### Evaluation Metrics

![Evaluation Metrics](reports/figures/evaluation_metrics.png)

## 📁 Project Structure

```text
AgroSense/
│
├── data/
│   ├── raw/
│   │   └── crop_yield.csv
│   └── processed/
│       ├── cleaned_crop_yield.csv
│       └── featured_crop_yield.csv
│
├── notebooks/
│   └── AgroSense_Analysis.ipynb
│
├── src/
│   ├── __init__.py
│   ├── download_data.py
│   ├── data_processing.py
│   ├── eda.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   ├── evaluation.py
│   └── visualization.py
│
├── models/
│   └── best_crop_yield_model.pkl
│
├── reports/
│   ├── figures/
│   ├── model_comparison.csv
│   ├── training_predictions.csv
│   ├── evaluation_results.csv
│   └── prediction_results.csv
│
├── app.py
├── run_pipeline.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 🚀 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Patty0479/AgroSense.git
cd AgroSense
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate the Environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
pip install datasets
```

### 5. Download the Dataset (if not included)

```bash
python src/download_data.py
```

### 6. Run the Complete Machine Learning Pipeline

```bash
python run_pipeline.py
```

This executes the available project scripts for EDA, preprocessing, feature engineering, model training, evaluation, and visualization.

### 7. Launch the Streamlit Application

```bash
streamlit run app.py
```

## 📓 Jupyter Notebook

The complete analysis is documented in:

`notebooks/AgroSense_Analysis.ipynb`

It includes:

- Dataset loading and exploration.
- Exploratory Data Analysis.
- Data preprocessing.
- Feature engineering.
- Model comparison.
- Model evaluation.
- Sample crop yield prediction.
- Project conclusions.

## 📌 Key Deliverables

- Cleaned agricultural dataset.
- Engineered agricultural features.
- Exploratory data analysis visualizations.
- Three trained regression models for comparison.
- Best-performing serialized model.
- Model evaluation reports.
- Jupyter Notebook documentation.
- Streamlit prediction application.

## 🔮 Future Improvements

- Perform time-based validation using future crop years.
- Apply hyperparameter optimization.
- Explore advanced ensemble algorithms.
- Incorporate soil quality and crop-specific weather information.
- Improve prediction reliability for unseen states and seasons.
- Enhance the Streamlit dashboard with interactive visualizations.

## ⚠️ Limitations

- Model evaluation currently uses a random train-test split.
- Performance on future years and unseen geographical regions requires separate validation.
- Predictions depend on the quality and coverage of the historical dataset.
- Correlation between agricultural variables does not establish causation.

## 👨‍💻 Author

**Parthivsinh Mori**

Aspiring Data Scientist | Python | Machine Learning | Data Analytics


