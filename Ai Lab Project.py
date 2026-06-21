#!/usr/bin/env python
# coding: utf-8

"""
=============================================================================
Smart Diet Recommendation System - Machine Learning Project
=============================================================================

PURPOSE:
This script trains machine learning models to predict health-based diet 
recommendations using patient health data.

TARGET VARIABLE:
Smart_Diet (4 classes based on overall health score):
  - Class 0: Poor health
  - Class 1: Fair health
  - Class 2: Good health
  - Class 3: Excellent health

MODELS TRAINED:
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

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("Note: XGBoost not available. Install with: pip install xgboost")

print("\n" + "="*70)
print(" SMART DIET RECOMMENDATION SYSTEM - ML PROJECT ".center(70, "="))
print("="*70)


# ====================== STEP 1: DATA LOADING & CLEANING ======================
print("\n📁 STEP 1: DATA LOADING & CLEANING")
print("-" * 70)

# Load dataset
print("📂 Loading dataset...")
df = pd.read_csv("Personalized_Diet_Recommendations.csv")
df.columns = df.columns.str.strip()

# Remove patient ID (not useful for prediction)
if 'Patient_ID' in df.columns:
    df = df.drop(columns=['Patient_ID'])

print(f"   Dataset shape: {df.shape[0]} rows × {df.shape[1]} columns")

# Handle missing values
print("🔧 Handling missing values...")
for col in df.columns:
    if pd.api.types.is_numeric_dtype(df[col]):
        df[col] = df[col].fillna(df[col].mean())
    else:
        df[col] = df[col].fillna(df[col].mode().iloc[0])

# Feature Engineering
print("⚙️  Creating new health features...")

# 1. BMI Calculation: weight(kg) / height(m)²
df['Calculated_BMI'] = (df['Weight_kg'] / ((df['Height_cm']/100) ** 2))
df['Calculated_BMI'] = df['Calculated_BMI'].replace([np.inf, -np.inf], np.nan).fillna(0)

# 2. Blood Pressure Features
df['BP_Difference'] = df['Blood_Pressure_Systolic'] - df['Blood_Pressure_Diastolic']
df['High_BP'] = ((df['Blood_Pressure_Systolic'] > 130) | 
                (df['Blood_Pressure_Diastolic'] > 80)).astype(int)

# 3. Diet Adherence Ratios (How well they follow recommendations)
eps = 1e-5  # Small number to avoid division by zero
df['Calorie_Ratio'] = df['Caloric_Intake'] / (df['Recommended_Calories'] + eps)
df['Protein_Ratio'] = df['Protein_Intake'] / (df['Recommended_Protein'] + eps)
df['Carb_Ratio'] = df['Carbohydrate_Intake'] / (df['Recommended_Carbs'] + eps)
df['Fat_Ratio'] = df['Fat_Intake'] / (df['Recommended_Fats'] + eps)

# 4. Activity Score (Combines steps and exercise frequency)
df['Activity_Score'] = df['Daily_Steps'] * df['Exercise_Frequency']

# 5. Overall Diet Adherence (Average of all ratios)
df['Diet_Adherence'] = (df['Calorie_Ratio'] + df['Protein_Ratio'] + 
                        df['Carb_Ratio'] + df['Fat_Ratio']) / 4

print(f"   ✓ Created 5 new features")


# ====================== STEP 2: CREATE TARGET VARIABLE ======================
print("\n🎯 STEP 2: CREATE TARGET VARIABLE")
print("-" * 70)
print("🎯 Creating Smart_Diet target variable...")

# Calculate health score from multiple components
health_score = 0

# Component 1: Diet Adherence (weighted 2x because it's most important)
health_score += df['Diet_Adherence'] * 2

# Component 2: BMI Score (optimal BMI is around 22)
health_score += (25 - abs(df['BMI'] - 22)) / 25

# Component 3: Activity Score (normalized to 0-1 range)
activity_min = df['Activity_Score'].min()
activity_max = df['Activity_Score'].max()
health_score += (df['Activity_Score'] - activity_min) / (activity_max - activity_min + 1e-5)

# Component 4: Blood Sugar (lower is better, normal range ~70-140)
health_score += (140 - df['Blood_Sugar_Level'].clip(lower=0, upper=200)) / 140

# Divide into 4 classes based on quartiles (25%, 50%, 75%)
quartiles = health_score.quantile([0.25, 0.5, 0.75]).values
df['Smart_Diet'] = pd.cut(
    health_score,
    bins=[-np.inf, quartiles[0], quartiles[1], quartiles[2], np.inf],
    labels=[0, 1, 2, 3]
).astype(int)

# Show distribution
print("   Class distribution:")
for class_id in [0, 1, 2, 3]:
    count = (df['Smart_Diet'] == class_id).sum()
    print(f"   Class {class_id}: {count} patients")


# ====================== STEP 3: FEATURE SELECTION ======================
print("\n📋 STEP 3: FEATURE SELECTION")
print("-" * 70)

# Select features (exclude target variables)
exclude = {'Recommended_Meal_Plan', 'Smart_Diet'}
features = []

# Add all numeric columns (except targets)
for col in df.select_dtypes(include=[np.number]).columns:
    if col not in exclude:
        features.append(col)

# Add categorical columns (limit to avoid too many dummy variables)
for col in df.select_dtypes(include=['object']).columns:
    if len(features) < 50:
        features.append(col)

print(f"   Selected {len(features)} features for training")
print(f"   Examples: {features[:5]}...")


# ====================== STEP 4: TRAIN-TEST SPLIT ======================
print("\n📊 STEP 4: TRAIN-TEST SPLIT")
print("-" * 70)

# Prepare features (X) and target (y)
X = df[features].copy()
y = df['Smart_Diet'].copy()

# Split data: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"   Training samples: {len(X_train)}")
print(f"   Testing samples: {len(X_test)}")

# ====================== STEP 5: BUILD PREPROCESSING PIPELINE ======================
print("\n🔧 STEP 5: BUILD PREPROCESSING PIPELINE")
print("-" * 70)

# Separate numeric and categorical columns
numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = X.select_dtypes(include=['object']).columns.tolist()

# Pipeline for numeric features
numeric_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Pipeline for categorical features
categorical_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

# Combine both pipelines
preprocessor = ColumnTransformer([
    ('numeric', numeric_pipeline, numeric_cols),
    ('categorical', categorical_pipeline, categorical_cols)
])

print(f"   ✓ Preprocessing pipeline ready")


# ====================== STEP 6: TRAIN MODELS ======================
print("\n🤖 STEP 6: TRAIN MODELS")
print("-" * 70)

# Create output directory
os.makedirs("models/smart_diet", exist_ok=True)

# Define models
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced'),
    'Random Forest': RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced', n_jobs=-1)
}

if XGBOOST_AVAILABLE:
    models['XGBoost'] = XGBClassifier(n_estimators=200, random_state=42, eval_metric='mlogloss')

# Train each model
results = []
for model_name, model in models.items():
    print(f"\n{'='*60}")
    print(f"🤖 Training: {model_name}")
    print('='*60)
    
    # Create pipeline: preprocessing + model
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', model)
    ])
    
    # Train the model
    pipeline.fit(X_train, y_train)
    
    # Make predictions
    predictions = pipeline.predict(X_test)
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, predictions)
    print(f"\n✓ Test Accuracy: {accuracy*100:.2f}%")
    
    # Show detailed metrics
    print("\n📊 Detailed Performance by Class:")
    print(classification_report(y_test, predictions, zero_division=0))
    
    # Show confusion matrix
    print("\n🔢 Confusion Matrix:")
    print("   (Rows = Actual, Columns = Predicted)")
    print(confusion_matrix(y_test, predictions))
    
    # Save model
    model_filename = f"Smart_Diet_{model_name.replace(' ', '_')}.joblib"
    model_path = os.path.join("models/smart_diet", model_filename)
    joblib.dump(pipeline, model_path)
    print(f"💾 Model saved: {model_path}")
    
    results.append((model_name, accuracy))


# ====================== STEP 7: DISPLAY RESULTS ======================
# Sort results by accuracy
results.sort(key=lambda x: x[1], reverse=True)

print(f"\n{'='*60}")
print("🏆 FINAL RESULTS - MODEL RANKINGS")
print('='*60)
for rank, (model_name, accuracy) in enumerate(results, 1):
    medal = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉"
    print(f"{medal} {model_name:.<40} {accuracy*100:.2f}%")
print('='*60)

# Summary
print("\n" + "="*70)
print(" TRAINING COMPLETE! ".center(70, "="))
print("="*70)
best_model, best_accuracy = results[0]
print(f"\n🏆 Best Model: {best_model}")
print(f"📈 Accuracy: {best_accuracy*100:.2f}%")
print(f"💾 Models saved in: models/smart_diet/")
print("\n" + "="*70)




