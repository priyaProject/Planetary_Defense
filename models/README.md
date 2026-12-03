# ☄️ Planetary Defense Analytics
### Machine Learning System for Asteroid Classification and Diameter Prediction

## Project Overview

Planetary Defense Analytics is a Machine Learning project that uses NASA asteroid data to predict whether an asteroid is Potentially Hazardous (PHA) and estimate its diameter.

The project includes two Machine Learning tasks:

- **PHA Classification:** Predicts whether an asteroid is potentially hazardous or non-hazardous.
- **Diameter Prediction:** Estimates the asteroid's diameter in kilometers.

## Project Objectives

- Analyze and understand asteroid orbital data.
- Perform data cleaning and exploratory data analysis.
- Identify important features for prediction.
- Build and compare multiple Machine Learning models.
- Improve model performance through hyperparameter tuning.
- Deploy trained models using Streamlit.

## Dataset

- **Source:** NASA JPL Small-Body Database
- **Original records:** 958,524
- **Original features:** 45
- **Classification target:** `pha`
- **Regression target:** `diameter`

Note: The original dataset is not included in this repository because of its large file size.

## Machine Learning Models

### 1. PHA Classification

Predicts whether an asteroid belongs to the Potentially Hazardous Asteroid category.

**Selected model:** Logistic Regression

**Features:**
- Eccentricity (`e`)
- Semi-major axis (`a`)
- Inclination (`i`)
- Longitude of ascending node (`om`)
- Argument of perihelion (`w`)
- Mean anomaly (`ma`)

### 2. Asteroid Diameter Prediction

Predicts the approximate diameter of an asteroid in kilometers.

**Selected model:** Random Forest Regressor

**Features:**
- Absolute magnitude (`H`)
- Albedo
- Eccentricity (`e`)
- Semi-major axis (`a`)
- Inclination (`i`)
- Longitude of ascending node (`om`)
- Argument of perihelion (`w`)
- Mean anomaly (`ma`)

## Project Structure

```text
Planetary_Defense/
│
├── app.py
├── README.md
├── .gitignore
│
├── dataset/
│   └── asteroids.csv
│
├── models/
│   └── README.md
│
└── notebooks/
    ├── 01_dataset_inspection.ipynb
    ├── 02_missing_value_analysis.ipynb
    ├── 03_eda.ipynb
    ├── 04_correlation_analysis.ipynb
    ├── 05_feature_selection.ipynb
    ├── 06_data_cleaning.ipynb
    ├── 07_train_test_split.ipynb
    ├── 08_preprocessing_pipeline.ipynb
    ├── 09_classification_model.ipynb
    ├── 10_regression_model.ipynb
    ├── 11_hyperparameter_tuning.ipynb
    ├── 12_model_evaluation.ipynb
    └── 13_model_saving.ipynb
```

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib
- Jupyter Notebook

## Streamlit Application

The application provides:

- Interactive dashboard
- Asteroid PHA classification
- Asteroid diameter prediction
- User-defined orbital and physical parameters
- Prediction results and input summaries

## How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/priyaProject/Planetary_Defense.git
cd Planetary_Defense
```

### 2. Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn streamlit joblib jupyter
```

### 3. Add the dataset

Place the NASA asteroid dataset at:

```text
dataset/asteroids.csv
```

### 4. Generate trained models

Run the notebooks in sequence, especially:

```text
notebooks/13_model_saving.ipynb
```

Ensure the saved model files are available inside the `models/` folder.

### 5. Run the Streamlit application

```bash
streamlit run app.py
```

## Important Notes

- Dataset and trained `.pkl` model files are excluded from GitHub because of their large file sizes.
- The model probability is an estimated classification probability, not an actual asteroid collision probability.
- Diameter predictions are machine learning estimates and should not be treated as official measurements.

## Author

**Planetary Defense Analytics – Machine Learning Project**