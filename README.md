# Smart Diet Model Training

This project trains machine learning models to predict **Smart_Diet** - a health-based classification derived from diet adherence, BMI, activity levels, and blood sugar metrics.

## Target Variable

**Smart_Diet** (4 classes):
- 0 = Poor health
- 1 = Fair health  
- 2 = Good health
- 3 = Excellent health

## Quick Start

### 1. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 2. Run Training Script

```powershell
python "Ai Lab Project.py"
```

## What It Does

The script will:
- Load and clean the dataset (`Personalized_Diet_Recommendations.csv`)
- Engineer features (BMI calculations, ratio features, activity scores)
- Create the Smart_Diet target based on health metrics
- Train 3 models:
  - **RandomForest** (200 estimators)
  - **XGBoost** (200 estimators)
  - **LogisticRegression** (best performer)
- Save trained models in `models/smart_diet/` directory

## Best Results

| Model | Accuracy |
|-------|----------|
| **LogisticRegression** | **83.90%** ✓ |
| XGBoost | ~82% |
| RandomForest | 81.40% |

## Output Files

Models saved in `models/smart_diet/`:
- `Smart_Diet_LogisticRegression.joblib` (0.01 MB)
- `Smart_Diet_XGBoost.joblib` (1.66 MB)
- `Smart_Diet_RandomForest.joblib` (28.77 MB)

## Requirements

- Python 3.8+
- pandas, numpy, scikit-learn, xgboost, joblib

## Feature Engineering

The script creates several derived features:
- **BMI calculations** (Calculated_BMI, BP_Difference, High_BP)
- **Ratio features** (Calorie_Ratio, Protein_Ratio, Carb_Ratio, Fat_Ratio)
- **Activity scores** (Daily_Steps × Exercise_Frequency)
- **Diet adherence** (mean of ratio features)

The Smart_Diet target is calculated using:
- Diet adherence (weighted 2x)
- BMI deviation from optimal (22)
- Normalized activity score
- Blood sugar level (lower is better)
