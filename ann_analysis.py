
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, accuracy_score
import os

def main():
    print("1. Loading and Preprocessing Data...")
    df = pd.read_csv("Personalized_Diet_Recommendations.csv")
    
    # --- Feature Engineering (Same as Ai Lab Project.py) ---
    # BMI
    df['Calculated_BMI'] = (df['Weight_kg'] / ((df['Height_cm']/100) ** 2))
    df['Calculated_BMI'] = df['Calculated_BMI'].replace([np.inf, -np.inf], np.nan).fillna(0)
    
    # Activity Score
    df['Activity_Score'] = df['Daily_Steps'] * df['Exercise_Frequency']
    
    # Diet Adherence
    eps = 1e-5
    ratios = [
        df['Caloric_Intake'] / (df['Recommended_Calories'] + eps),
        df['Protein_Intake'] / (df['Recommended_Protein'] + eps),
        df['Carbohydrate_Intake'] / (df['Recommended_Carbs'] + eps),
        df['Fat_Intake'] / (df['Recommended_Fats'] + eps)
    ]
    df['Diet_Adherence'] = sum(ratios) / 4

    # --- Create Target Variable (Smart_Diet) ---
    health_score = (df['Diet_Adherence'] * 2) + \
                   ((25 - abs(df['BMI'] - 22)) / 25) + \
                   ((140 - df['Blood_Sugar_Level'].clip(0, 200)) / 140)
    
    # Normalize Activity Score contribution
    act_min, act_max = df['Activity_Score'].min(), df['Activity_Score'].max()
    health_score += (df['Activity_Score'] - act_min) / (act_max - act_min + eps)

    # Create 4 classes
    quartiles = health_score.quantile([0.25, 0.5, 0.75]).values
    df['Smart_Diet'] = pd.cut(health_score, 
                              bins=[-np.inf, quartiles[0], quartiles[1], quartiles[2], np.inf], 
                              labels=[0, 1, 2, 3]).astype(int)

    # --- Prepare X and y ---
    X = df.drop(columns=['Patient_ID', 'Smart_Diet', 'Recommended_Meal_Plan'], errors='ignore')
    y = df['Smart_Diet']

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # --- Preprocessing Pipeline ---
    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns
    categorical_features = X.select_dtypes(include=['object']).columns

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler())
            ]), numeric_features),
            ('cat', Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('onehot', OneHotEncoder(handle_unknown='ignore'))
            ]), categorical_features)
        ])

    # --- Build and Train ANN ---
    print("2. Training ANN (MLPClassifier)...")
    # ANN with 2 hidden layers (64 and 32 neurons)
    ann_model = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', MLPClassifier(hidden_layer_sizes=(64, 32), 
                                     max_iter=500, 
                                     random_state=42,
                                     early_stopping=True))
    ])
    
    ann_model.fit(X_train, y_train)

    # --- Evaluate ---
    print("3. Evaluating...")
    y_pred = ann_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    
    print(f"Accuracy: {accuracy*100:.2f}%")
    print("\nClassification Report:\n", report)

if __name__ == "__main__":
    main()
