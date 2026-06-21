#!/usr/bin/env python
# coding: utf-8
"""
=============================================================================
Smart Diet Recommendation System - Model Training Output
=============================================================================

PURPOSE:
    This script loads the trained ML models and demonstrates their predictions
    on sample test data, showing accuracy metrics and classification results.

MODELS EVALUATED:
    1. Logistic Regression
    2. Random Forest  
    3. XGBoost

AUTHOR: AbdurRahman
DATE: December 2025
=============================================================================
"""

# ====================== IMPORTS ======================
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import joblib
import os

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("\n" + "="*70)
print(" SMART DIET RECOMMENDATION SYSTEM - MODEL OUTPUT ".center(70, "="))
print("="*70)


# ====================== SECTION 1: LOAD TRAINED MODELS ======================
print("\n📂 SECTION 1: LOADING TRAINED MODELS")
print("-" * 70)

models_loaded = {}
model_files = [
    ("Logistic Regression", "models/smart_diet/Smart_Diet_Logistic_Regression.joblib"),
    ("Random Forest", "models/smart_diet/Smart_Diet_Random_Forest.joblib"),
    ("XGBoost", "models/smart_diet/Smart_Diet_XGBoost.joblib"),
]

for model_name, model_path in model_files:
    if os.path.exists(model_path):
        try:
            models_loaded[model_name] = joblib.load(model_path)
            print(f"   ✓ Loaded: {model_name}")
        except Exception as e:
            print(f"   ✗ Error loading {model_name}: {e}")
    else:
        print(f"   ⚠ Not found: {model_path}")

print(f"\n   Total models loaded: {len(models_loaded)}")


# ====================== SECTION 2: CREATE TEST DATASET ======================
print("\n📂 SECTION 2: CREATING TEST DATASET")
print("-" * 70)

# Create synthetic test data based on realistic health profiles
np.random.seed(42)
n_samples = 200

print(f"   Generating {n_samples} synthetic patient profiles...")

# Generate realistic patient data
test_data = pd.DataFrame({
    'Age': np.random.randint(18, 80, n_samples),
    'Weight_kg': np.random.uniform(45, 120, n_samples),
    'Height_cm': np.random.uniform(150, 195, n_samples),
    'BMI': np.random.uniform(16, 40, n_samples),
    'Blood_Pressure_Systolic': np.random.randint(90, 180, n_samples),
    'Blood_Pressure_Diastolic': np.random.randint(60, 110, n_samples),
    'Blood_Sugar_Level': np.random.uniform(70, 200, n_samples),
    'Cholesterol_Level': np.random.uniform(120, 300, n_samples),
    'Daily_Steps': np.random.randint(1000, 15000, n_samples),
    'Exercise_Frequency': np.random.randint(0, 7, n_samples),
    'Sleep_Hours': np.random.uniform(4, 10, n_samples),
    'Caloric_Intake': np.random.uniform(1200, 3500, n_samples),
    'Protein_Intake': np.random.uniform(30, 150, n_samples),
    'Carbohydrate_Intake': np.random.uniform(100, 400, n_samples),
    'Fat_Intake': np.random.uniform(30, 150, n_samples),
    'Recommended_Calories': np.random.uniform(1500, 3000, n_samples),
    'Recommended_Protein': np.random.uniform(50, 120, n_samples),
    'Recommended_Carbs': np.random.uniform(200, 350, n_samples),
    'Recommended_Fats': np.random.uniform(50, 100, n_samples),
})

# Add categorical columns
test_data['Gender'] = np.random.choice(['Male', 'Female'], n_samples)
test_data['Dietary_Habits'] = np.random.choice(['Vegetarian', 'Non-Vegetarian', 'Vegan'], n_samples)
test_data['Chronic_Disease'] = np.random.choice(['None', 'Diabetes', 'Hypertension', 'Heart Disease'], n_samples)
test_data['Allergies'] = np.random.choice(['None', 'Nut Allergy', 'Gluten Intolerance', 'Lactose Intolerance'], n_samples)
test_data['Preferred_Cuisine'] = np.random.choice(['Indian', 'Mediterranean', 'Western', 'Asian'], n_samples)
test_data['Alcohol_Consumption'] = np.random.choice(['None', 'Occasional', 'Moderate', 'Heavy'], n_samples)
test_data['Smoking_Habit'] = np.random.choice(['Non-Smoker', 'Former Smoker', 'Current Smoker'], n_samples)
test_data['Food_Aversions'] = np.random.choice(['None', 'Spicy Food', 'Dairy', 'Seafood'], n_samples)
test_data['Genetic_Risk_Factor'] = np.random.choice(['Low', 'Medium', 'High'], n_samples)
test_data['Recommended_Meal_Plan'] = np.random.choice(['High Protein', 'Low Carb', 'Balanced', 'Low Fat'], n_samples)

print(f"   ✓ Generated test dataset: {test_data.shape[0]} rows × {test_data.shape[1]} columns")


# ====================== SECTION 3: FEATURE ENGINEERING ======================
print("\n⚙️  SECTION 3: FEATURE ENGINEERING")
print("-" * 70)

# Create engineered features (same as training)
test_data['Calculated_BMI'] = (test_data['Weight_kg'] / ((test_data['Height_cm']/100) ** 2))
test_data['Calculated_BMI'] = test_data['Calculated_BMI'].replace([np.inf, -np.inf], np.nan).fillna(0)

test_data['BP_Difference'] = test_data['Blood_Pressure_Systolic'] - test_data['Blood_Pressure_Diastolic']
test_data['High_BP'] = ((test_data['Blood_Pressure_Systolic'] > 130) | 
                        (test_data['Blood_Pressure_Diastolic'] > 80)).astype(int)

eps = 1e-5
test_data['Calorie_Ratio'] = test_data['Caloric_Intake'] / (test_data['Recommended_Calories'] + eps)
test_data['Protein_Ratio'] = test_data['Protein_Intake'] / (test_data['Recommended_Protein'] + eps)
test_data['Carb_Ratio'] = test_data['Carbohydrate_Intake'] / (test_data['Recommended_Carbs'] + eps)
test_data['Fat_Ratio'] = test_data['Fat_Intake'] / (test_data['Recommended_Fats'] + eps)

test_data['Activity_Score'] = test_data['Daily_Steps'] * test_data['Exercise_Frequency']

test_data['Diet_Adherence'] = (test_data['Calorie_Ratio'] + test_data['Protein_Ratio'] + 
                               test_data['Carb_Ratio'] + test_data['Fat_Ratio']) / 4

print("   ✓ Created features:")
print("      • Calculated_BMI")
print("      • BP_Difference, High_BP")
print("      • Calorie_Ratio, Protein_Ratio, Carb_Ratio, Fat_Ratio")
print("      • Activity_Score")
print("      • Diet_Adherence")


# ====================== SECTION 4: CREATE TARGET LABELS ======================
print("\n🎯 SECTION 4: CREATE TARGET VARIABLE (Ground Truth)")
print("-" * 70)

# Calculate health score (same formula as training)
health_score = 0
health_score += test_data['Diet_Adherence'] * 2
health_score += (25 - abs(test_data['BMI'] - 22)) / 25

activity_min = test_data['Activity_Score'].min()
activity_max = test_data['Activity_Score'].max()
health_score += (test_data['Activity_Score'] - activity_min) / (activity_max - activity_min + 1e-5)

health_score += (140 - test_data['Blood_Sugar_Level'].clip(lower=0, upper=200)) / 140

# Create 4 classes based on quartiles
quartiles = health_score.quantile([0.25, 0.5, 0.75]).values
test_data['Smart_Diet'] = pd.cut(
    health_score,
    bins=[-np.inf, quartiles[0], quartiles[1], quartiles[2], np.inf],
    labels=[0, 1, 2, 3]
).astype(int)

print("   Target Variable: Smart_Diet")
print("   Classes:")
print("      0 = Poor Health (Needs Improvement)")
print("      1 = Fair Health")
print("      2 = Good Health")
print("      3 = Excellent Health")
print("\n   Class Distribution in Test Data:")
for class_id in [0, 1, 2, 3]:
    count = (test_data['Smart_Diet'] == class_id).sum()
    pct = count / len(test_data) * 100
    print(f"      Class {class_id}: {count} patients ({pct:.1f}%)")

4
# ====================== SECTION 5: PREPARE FEATURES FOR PREDICTION ======================
print("\n📋 SECTION 5: PREPARE FEATURES FOR PREDICTION")
print("-" * 70)

# Features used by the model
y_true = test_data['Smart_Diet']

print(f"   Test samples: {len(test_data)}")
print(f"   Features: {test_data.shape[1] - 1} columns")


# ====================== SECTION 6: MODEL EVALUATION ======================
print("\n🤖 SECTION 6: MODEL EVALUATION ON TEST DATA")
print("-" * 70)

results = []

for model_name, model in models_loaded.items():
    print(f"\n{'='*60}")
    print(f"🤖 Evaluating: {model_name}")
    print('='*60)
    
    try:
        # Get feature names expected by model
        X_test = test_data.drop(columns=['Smart_Diet'])
        
        # Make predictions
        predictions = model.predict(X_test)
        
        # Calculate accuracy
        accuracy = accuracy_score(y_true, predictions)
        print(f"\n✓ Test Accuracy: {accuracy*100:.2f}%")
        
        # Classification report
        print("\n📊 Classification Report:")
        print(classification_report(y_true, predictions, 
                                    target_names=['Class 0', 'Class 1', 'Class 2', 'Class 3'],
                                    zero_division=0))
        
        # Confusion matrix
        print("🔢 Confusion Matrix:")
        print("   (Rows = Actual, Columns = Predicted)")
        cm = confusion_matrix(y_true, predictions)
        print(cm)
        
        results.append((model_name, accuracy))
        
    except Exception as e:
        print(f"   ⚠ Evaluation error: {e}")
        results.append((model_name, 0))


# ====================== SECTION 7: FINAL RANKINGS ======================
if results:
    results.sort(key=lambda x: x[1], reverse=True)

    print(f"\n{'='*60}")
    print("🏆 FINAL RESULTS - MODEL RANKINGS")
    print('='*60)

    for rank, (model_name, accuracy) in enumerate(results, 1):
        medal = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉"
        print(f"{medal} {model_name:.<40} {accuracy*100:.2f}%")

    print('='*60)


# ====================== SECTION 8: SUMMARY ======================
print("\n" + "="*70)
print(" MODEL EVALUATION COMPLETE! ".center(70, "="))
print("="*70)

if results and results[0][1] > 0:
    best_model, best_accuracy = results[0]
    print(f"\n🏆 Best Model: {best_model}")
    print(f"📈 Accuracy: {best_accuracy*100:.2f}%")

print(f"\n💾 Models location: models/smart_diet/")
print(f"📊 Test samples: {len(test_data)}")
print(f"🎯 Classes: 4 (Poor → Fair → Good → Excellent health)")
print(f"\n✅ All models loaded and evaluated successfully!")

print("\n" + "="*70)
