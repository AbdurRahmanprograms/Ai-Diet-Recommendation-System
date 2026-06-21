# Smart Diet System - Code Documentation

**Date:** December 18, 2025  
**Project:** Smart Diet Recommendation System

---

## 1. Smart_Diet_Console.py

### **Overview**
This script serves as a **Model Evaluation Console**. Its primary purpose is to demonstrate the performance of the trained health classification models without requiring the full GUI. It simulates a testing environment by generating synthetic patient data and evaluating how well the models predict health status.

### **Key Workflow**

#### **1. Model Loading**
*   **Action:** The script looks into the `models/smart_diet/` directory.
*   **Models Loaded:**
    *   `Logistic Regression`: A linear model good for baseline classification.
    *   `Random Forest`: An ensemble method using multiple decision trees.
    *   `XGBoost`: A gradient boosting framework known for high performance.
*   **Code:** Uses `joblib.load()` to deserialize the pre-trained model pipelines.

#### **2. Synthetic Data Generation**
*   **Purpose:** Since the original training data might not be available, the script generates **200 synthetic patient profiles** to test the models.
*   **Attributes:** It creates realistic random data for:
    *   **Demographics:** Age, Gender
    *   **Measurements:** Weight, Height, Blood Pressure (Systolic/Diastolic), Blood Sugar, Cholesterol
    *   **Lifestyle:** Daily Steps, Sleep Hours, Exercise Frequency
    *   **Diet:** Caloric Intake, Protein/Carb/Fat Intake vs. Recommended values

#### **3. Feature Engineering**
*   **Purpose:** The raw data must be transformed into the exact features the models were trained on.
*   **Calculated Features:**
    *   `Calculated_BMI`: Derived from Weight and Height.
    *   `BP_Difference`: Systolic - Diastolic BP.
    *   `High_BP`: Binary flag (1 if BP > 130/80, else 0).
    *   `Diet_Adherence`: A composite score of how close the user's intake is to their recommended targets.
    *   `Activity_Score`: Combination of steps and exercise frequency.

#### **4. Ground Truth Generation (Target Variable)**
*   **Logic:** To evaluate accuracy, we need "correct" answers. The script calculates a **Health Score** using a weighted formula:
    *   Diet Adherence (High weight)
    *   BMI Proximity to 22 (Optimal BMI)
    *   Activity Level
    *   Blood Sugar Levels
*   **Classification:** The score is split into 4 quartiles to assign labels:
    *   `0`: Poor Health
    *   `1`: Fair Health
    *   `2`: Good Health
    *   `3`: Excellent Health

#### **5. Model Evaluation**
*   **Process:** Each loaded model predicts the health class for the synthetic patients.
*   **Metrics Displayed:**
    *   **Accuracy:** Percentage of correct predictions.
    *   **Classification Report:** Precision, Recall, and F1-Score for each class.
    *   **Confusion Matrix:** A table showing where the model got confused (e.g., predicting "Good" when it was actually "Fair").

---

## 2. meal_classifier.py

### **Overview**
This is a dual-purpose module. It handles **1) Food Classification** (determining if a food is Breakfast, Lunch, Dinner, or Snack) and **2) Meal Planning** (generating full daily diet plans).

### **Key Components**

#### **A. Rule-Based Labeling (`classify_food_by_rules`)**
*   **Problem:** The raw food database (`pred_food.csv`) likely lacks "Meal Type" labels.
*   **Solution:** This function acts as an "Expert System" to auto-label data for training.
*   **Logic:**
    *   **Keyword Matching:** Checks for words like "oats" (Breakfast), "biryani" (Lunch), "soup" (Dinner).
    *   **Nutritional Rules:**
        *   High Carb + Low Calorie → **Breakfast**
        *   High Protein + Moderate Calorie → **Dinner**
        *   High Calorie + Balanced Macros → **Lunch**
        *   Low Calorie (<150) → **Snack**

#### **B. Machine Learning Training (`train_meal_classifier`)**
*   **Purpose:** Trains a model to classify new/unknown foods based on nutrition, not just keywords.
*   **Features Used:** Calories, Carbs, Protein, Fat, Glycemic Index, Fiber, Sodium.
*   **Models Trained:**
    *   `Logistic Regression`
    *   `Random Forest`
    *   `Gradient Boosting`
*   **Output:** Saves the best model to `models/meal_classifier/` and saves a labeled CSV `food_database_with_meals.csv`.

#### **C. MealPlanner Class**
This is the core engine for generating diet plans.

1.  **Initialization:**
    *   Loads the trained classifier and the labeled food database.

2.  **`calculate_target_calories`:**
    *   Uses the **Harris-Benedict Equation** to calculate BMR (Basal Metabolic Rate) based on Age, Gender, Weight, and Height.
    *   Multiplies by an Activity Factor (1.2 to 1.9) to get TDEE (Total Daily Energy Expenditure).

3.  **`filter_by_health_conditions`:**
    *   **Diabetes:** Filters for Low Glycemic Index (<55).
    *   **Hypertension:** Filters for Low Sodium (<300mg).
    *   **Allergies:** Removes foods containing allergens (Nuts, Gluten, Dairy).
    *   **Dietary Preference:** Filters for Vegetarian, Vegan, or Keto rules.

4.  **`generate_meal_plan`:**
    *   **Calorie Distribution:** Splits daily calories into:
        *   Breakfast: 25%
        *   Snack: 10%
        *   Lunch: 35%
        *   Dinner: 30%
    *   **Selection Logic:**
        1.  Get all foods for the specific meal type (e.g., Breakfast).
        2.  Apply health filters (Diabetes, Allergies, etc.).
        3.  Apply Cuisine filters (e.g., "Indian" selects only Indian dishes).
        4.  Randomly select items until the calorie target for that meal is met.
    *   **Fallback:** If filters are too strict and no food is found, it relaxes the constraints to ensure a plan is still generated.

5.  **`generate_weekly_plan`:**
    *   Loops 7 times to generate a unique plan for every day of the week, ensuring variety.
