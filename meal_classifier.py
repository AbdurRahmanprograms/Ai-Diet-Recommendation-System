#!/usr/bin/env python
# coding: utf-8

"""
=============================================================================
Meal Type Classifier & Full Day Meal Planner
=============================================================================

This module classifies foods into meal types (Breakfast, Snack, Lunch, Dinner)
using machine learning and rule-based approaches, then generates full day
meal plans based on user health profiles.

MEAL TYPES:
  - Breakfast: Light-medium calories, carbs for energy, quick foods
  - Snack: Low calories, light foods, fruits, nuts
  - Lunch: Medium-high calories, balanced nutrients, main meals
  - Dinner: Medium calories, protein-rich, lighter than lunch

AUTHOR: AbdurRahman
DATE: December 2025
=============================================================================
"""

import pandas as pd
import numpy as np
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline

# ====================== MEAL TYPE DEFINITIONS ======================
# Rules-based classification for generating training labels

BREAKFAST_KEYWORDS = [
    'oats', 'oat', 'cereal', 'bread', 'toast', 'egg', 'yogurt', 'yoghurt',
    'pancake', 'waffle', 'muffin', 'bagel', 'croissant', 'milk', 'smoothie',
    'juice', 'idli', 'dosa', 'upma', 'paratha', 'poha', 'uttapam', 'pongal',
    'rava', 'chapati', 'roti', 'naan', 'lassi', 'tea', 'coffee', 'dhokla',
    'pesarattu', 'medu vada', 'thepla', 'fruit', 'banana', 'apple', 'orange',
    'berries', 'granola', 'cottage cheese', 'greek yogurt', 'almond milk',
    'soy milk', 'coconut milk', 'chia seed', 'flaxseed',
    # Pakistani/South Asian breakfast items
    'halwa puri', 'channay', 'nihari', 'paye', 'siri paye', 'anda', 'omelette',
    'aloo paratha', 'methi paratha', 'paneer paratha'
]

SNACK_KEYWORDS = [
    'almond', 'walnut', 'peanut', 'cashew', 'nut', 'seed', 'fruit', 'apple',
    'banana', 'orange', 'berries', 'grape', 'watermelon', 'pineapple', 'mango',
    'kiwi', 'strawberr', 'blueberr', 'raspberr', 'cucumber', 'carrot', 'celery',
    'hummus', 'yogurt', 'cheese', 'popcorn', 'chips', 'cracker', 'cookie',
    'bar', 'samosa', 'pakora', 'bhel', 'pani puri', 'chaat', 'tikki',
    'cutlet', 'samboosa', 'sambousek', 'falafel', 'maamoul', 'dates',
    # Pakistani snacks
    'kheer', 'halwa', 'gulab jamun', 'jalebi', 'barfi', 'ladoo', 'gajar halwa',
    'shahi tukda', 'rasgulla', 'kunafa', 'baklava'
]

LUNCH_KEYWORDS = [
    'rice', 'biryani', 'pulao', 'curry', 'dal', 'chicken', 'fish', 'beef',
    'lamb', 'mutton', 'turkey', 'salmon', 'tuna', 'shrimp', 'kebab', 'kofta',
    'shawarma', 'wrap', 'sandwich', 'burger', 'salad', 'soup', 'stew',
    'pasta', 'noodle', 'stir-fry', 'bowl', 'plate', 'rajma', 'chole',
    'paneer', 'korma', 'masala', 'manchurian', 'biryani', 'kabsa', 'mandi',
    'mansaf', 'kibbeh', 'fattoush', 'tabbouleh', 'quinoa salad', 'veggie',
    # Pakistani lunch items
    'karahi', 'handi', 'bhuna', 'achari', 'qorma', 'haleem', 'nihari',
    'seekh kebab', 'chapli kebab', 'gosht', 'keema', 'aloo gosht'
]

DINNER_KEYWORDS = [
    'grilled', 'roasted', 'baked', 'steamed', 'chicken breast', 'salmon',
    'fish', 'lean beef', 'turkey breast', 'tofu', 'soup', 'salad', 'vegetable',
    'broccoli', 'spinach', 'kale', 'cauliflower', 'asparagus', 'zucchini',
    'mushroom', 'light', 'palak', 'saag', 'dal', 'rasam', 'kadhi',
    'vegetable curry', 'fish curry', 'chicken tikka', 'tandoori', 'kebab',
    'grilled chicken', 'grilled salmon', 'steamed vegetables', 'cottage cheese',
    # Pakistani dinner items
    'tikka', 'malai boti', 'seekh', 'reshmi', 'daal', 'palak paneer',
    'shahi paneer', 'matar paneer', 'kadai paneer', 'butter chicken'
]

# Foods that can be for multiple meals
MULTI_MEAL_FOODS = [
    'chicken', 'fish', 'rice', 'salad', 'yogurt', 'vegetable', 'paneer'
]


def classify_food_by_rules(food_name, calories, carbs, protein, fat):
    """
    Classify a food item into meal type using rule-based approach.
    Returns: 'Breakfast', 'Snack', 'Lunch', or 'Dinner'
    """
    food_lower = food_name.lower()
    scores = {'Breakfast': 0, 'Snack': 0, 'Lunch': 0, 'Dinner': 0}
    
    # ========== EXCLUSION RULES (Foods that should NOT be in certain meals) ==========
    # Oils are cooking ingredients, not meals - exclude from meal planning
    if 'oil' in food_lower and food_lower.endswith('oil'):
        return 'Lunch'  # Mark oils for cooking, used in lunch prep
    
    # ========== STRONG BREAKFAST INDICATORS ==========
    breakfast_strong = ['oats', 'oat', 'cereal', 'pancake', 'waffle', 'muffin', 
                       'idli', 'dosa', 'upma', 'poha', 'pongal', 'paratha',
                       'uttapam', 'pesarattu', 'medu vada', 'rava idli', 'dhokla']
    for keyword in breakfast_strong:
        if keyword in food_lower:
            scores['Breakfast'] += 5
            break
    
    # Regular breakfast keywords
    for keyword in BREAKFAST_KEYWORDS:
        if keyword in food_lower:
            scores['Breakfast'] += 2
    
    # ========== STRONG SNACK INDICATORS ==========
    snack_strong = ['almond', 'walnut', 'peanut', 'cashew', 'berry', 'berries',
                   'apple', 'banana', 'orange', 'grape', 'watermelon', 'mango',
                   'kiwi', 'pear', 'strawberr', 'blueberr', 'cucumber', 'carrot',
                   'celery', 'lettuce', 'dates', 'fruit']
    for keyword in snack_strong:
        if keyword in food_lower:
            scores['Snack'] += 4
            break
    
    for keyword in SNACK_KEYWORDS:
        if keyword in food_lower:
            scores['Snack'] += 2
    
    # ========== STRONG LUNCH INDICATORS ==========
    lunch_strong = ['biryani', 'pulao', 'rice', 'curry', 'korma', 'masala',
                   'kabsa', 'mandi', 'shawarma', 'wrap', 'burger', 'pasta',
                   'noodle', 'rajma', 'chole', 'dal', 'sambar', 'stew', 
                   'chili', 'manchurian', 'fried rice']
    for keyword in lunch_strong:
        if keyword in food_lower:
            scores['Lunch'] += 5
            break
    
    for keyword in LUNCH_KEYWORDS:
        if keyword in food_lower:
            scores['Lunch'] += 2
    
    # ========== STRONG DINNER INDICATORS ==========
    dinner_strong = ['grilled chicken', 'grilled salmon', 'baked', 'steamed',
                    'tandoori', 'tikka', 'kebab', 'fish fry', 'roasted',
                    'soup', 'rasam', 'palak', 'saag']
    for keyword in dinner_strong:
        if keyword in food_lower:
            scores['Dinner'] += 5
            break
    
    for keyword in DINNER_KEYWORDS:
        if keyword in food_lower:
            scores['Dinner'] += 2
    
    # ========== NUTRITIONAL RULES ==========
    
    # Breakfast: Carb-focused for morning energy (150-400 cal)
    if 150 <= calories <= 400 and carbs > 20:
        scores['Breakfast'] += 2
    
    # Snack: Low-medium calories (<250), light foods
    if calories < 100:
        scores['Snack'] += 4
    elif calories < 200:
        scores['Snack'] += 3
    elif calories < 250:
        scores['Snack'] += 1
    
    # Lunch: Higher calories (250-500), balanced macros, main meal
    if 250 <= calories <= 500:
        scores['Lunch'] += 2
    if protein > 15 and carbs > 25:
        scores['Lunch'] += 2
    if calories > 350:
        scores['Lunch'] += 3
    
    # Dinner: Protein-focused, moderate calories (150-400)
    if protein > 20:
        scores['Dinner'] += 3
    if 150 <= calories <= 400 and protein > 15:
        scores['Dinner'] += 2
    
    # ========== SPECIAL FOOD CATEGORIES ==========
    
    # Raw vegetables are snacks
    raw_veggies = ['cucumber', 'carrot', 'celery', 'lettuce', 'tomato', 
                  'spinach', 'kale', 'radish']
    for veg in raw_veggies:
        if food_lower == veg or food_lower == veg + 's':
            scores['Snack'] += 5
            break
    
    # Fresh fruits are snacks
    fruits = ['apple', 'banana', 'orange', 'grape', 'watermelon', 'pineapple',
             'mango', 'kiwi', 'pear', 'peach', 'strawberries', 'blueberries',
             'raspberries', 'berries']
    for fruit in fruits:
        if fruit in food_lower and 'salad' not in food_lower:
            scores['Snack'] += 5
            break
    
    # Nuts are snacks
    nuts = ['almond', 'walnut', 'peanut', 'cashew', 'pistachio', 'nut']
    for nut in nuts:
        if nut in food_lower and 'butter' not in food_lower:
            scores['Snack'] += 5
            break
    
    # Complete dishes with rice/bread are lunch
    if ('rice' in food_lower or 'biryani' in food_lower or 'pulao' in food_lower or
        'chawal' in food_lower):
        scores['Lunch'] += 4
    
    # Soups can be lunch or dinner
    if 'soup' in food_lower:
        scores['Lunch'] += 2
        scores['Dinner'] += 3
    
    # Salads can be lunch or dinner
    if 'salad' in food_lower:
        scores['Lunch'] += 3
        scores['Dinner'] += 3
    
    # Desserts are snacks
    desserts = ['halwa', 'kheer', 'gulab jamun', 'rasgulla', 'kunafa', 
               'baklava', 'maamoul', 'ladoo', 'barfi', 'jalebi']
    for dessert in desserts:
        if dessert in food_lower:
            scores['Snack'] += 4
            break
    
    # ========== DETERMINE FINAL CLASSIFICATION ==========
    max_score = max(scores.values())
    if max_score == 0:
        # Default based on calories and macros
        if calories < 150:
            return 'Snack'
        elif calories < 300 and carbs > 20:
            return 'Breakfast'
        elif calories > 300 or (protein > 15 and carbs > 20):
            return 'Lunch'
        else:
            return 'Dinner'
    
    return max(scores, key=scores.get)


def create_meal_labels(df):
    """
    Create meal type labels for all foods in the dataframe.
    """
    labels = []
    for _, row in df.iterrows():
        label = classify_food_by_rules(
            row['Food Name'],
            row['Calories'],
            row['Carbohydrates'],
            row['Protein'],
            row['Fat']
        )
        labels.append(label)
    return labels


def prepare_meal_classifier_data():
    """
    Load food data and create labeled dataset for meal classification.
    """
    print("📂 Loading food database...")
    df = pd.read_csv("pred_food.csv")
    
    # Remove duplicates
    df = df.drop_duplicates(subset=['Food Name'], keep='first')
    print(f"   Unique foods: {len(df)}")
    
    # Create meal type labels
    print("🏷️  Creating meal type labels...")
    df['Meal_Type'] = create_meal_labels(df)
    
    # Show distribution
    print("\n📊 Meal Type Distribution:")
    for meal_type in ['Breakfast', 'Snack', 'Lunch', 'Dinner']:
        count = (df['Meal_Type'] == meal_type).sum()
        print(f"   {meal_type}: {count} foods")
    
    return df


def train_meal_classifier():
    """
    Train a machine learning model to classify foods into meal types.
    """
    print("\n" + "="*70)
    print(" MEAL TYPE CLASSIFIER - TRAINING ".center(70, "="))
    print("="*70)
    
    # Prepare data
    df = prepare_meal_classifier_data()
    
    # Features for classification
    feature_cols = ['Calories', 'Carbohydrates', 'Protein', 'Fat', 
                    'Glycemic Index', 'Fiber Content', 'Sodium Content',
                    'Potassium Content', 'Calcium Content']
    
    X = df[feature_cols].copy()
    y = df['Meal_Type'].copy()
    
    # Handle missing values
    X = X.fillna(X.mean())
    
    # Encode labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    print(f"\n📊 Training Data: {len(X_train)} samples")
    print(f"📊 Test Data: {len(X_test)} samples")
    
    # Create model directory
    os.makedirs("models/meal_classifier", exist_ok=True)
    
    # Train models
    models = {
        'Logistic_Regression': LogisticRegression(max_iter=1000, random_state=42, 
                                                   class_weight='balanced'),
        'Random_Forest': RandomForestClassifier(n_estimators=100, random_state=42,
                                                 class_weight='balanced'),
        'Gradient_Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
    }
    
    results = []
    best_model = None
    best_accuracy = 0
    
    for name, model in models.items():
        print(f"\n{'='*50}")
        print(f"🤖 Training: {name}")
        print('='*50)
        
        # Create pipeline
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('classifier', model)
        ])
        
        # Train
        pipeline.fit(X_train, y_train)
        
        # Predict
        predictions = pipeline.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        
        print(f"✓ Accuracy: {accuracy*100:.2f}%")
        print("\n📊 Classification Report:")
        print(classification_report(y_test, predictions, 
                                    target_names=le.classes_, zero_division=0))
        
        results.append((name, accuracy))
        
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = pipeline
    
    # Save best model and label encoder
    print(f"\n💾 Saving best model (Accuracy: {best_accuracy*100:.2f}%)...")
    joblib.dump(best_model, "models/meal_classifier/meal_classifier_model.joblib")
    joblib.dump(le, "models/meal_classifier/meal_label_encoder.joblib")
    joblib.dump(feature_cols, "models/meal_classifier/feature_columns.joblib")
    
    # Save food database with meal types
    df.to_csv("food_database_with_meals.csv", index=False)
    print("💾 Food database with meal types saved: food_database_with_meals.csv")
    
    # Print final results
    print(f"\n{'='*70}")
    print(" TRAINING COMPLETE! ".center(70, "="))
    print('='*70)
    print("\n🏆 Model Rankings:")
    results.sort(key=lambda x: x[1], reverse=True)
    for i, (name, acc) in enumerate(results):
        medal = "🥇" if i == 0 else "🥈" if i == 1 else "🥉"
        print(f"   {medal} {name}: {acc*100:.2f}%")
    
    return best_model, le, df


class MealPlanner:
    """
    Generate personalized full-day meal plans based on user health profile.
    """
    
    def __init__(self):
        """Initialize the meal planner with trained models."""
        self.model = None
        self.label_encoder = None
        self.feature_cols = None
        self.food_db = None
        self.load_models()
    
    def load_models(self):
        """Load trained meal classifier and food database."""
        try:
            self.model = joblib.load("models/meal_classifier/meal_classifier_model.joblib")
            self.label_encoder = joblib.load("models/meal_classifier/meal_label_encoder.joblib")
            self.feature_cols = joblib.load("models/meal_classifier/feature_columns.joblib")
            
            # Load food database with meal types
            if os.path.exists("food_database_with_meals.csv"):
                self.food_db = pd.read_csv("food_database_with_meals.csv")
            else:
                # Create it if doesn't exist
                self.food_db = prepare_meal_classifier_data()
            
            print("✓ Meal planner models loaded successfully!")
        except FileNotFoundError:
            print("⚠️  Models not found. Training new models...")
            _, self.label_encoder, self.food_db = train_meal_classifier()
            self.model = joblib.load("models/meal_classifier/meal_classifier_model.joblib")
            self.feature_cols = joblib.load("models/meal_classifier/feature_columns.joblib")
    
    def get_foods_by_meal_type(self, meal_type):
        """Get all foods suitable for a specific meal type."""
        return self.food_db[self.food_db['Meal_Type'] == meal_type].copy()
    
    def filter_by_health_conditions(self, foods_df, diabetes=False, blood_pressure=False,
                                    allergies=None, dietary_preference=None):
        """Filter foods based on health conditions and preferences."""
        filtered = foods_df.copy()
        
        # Filter for diabetes
        if diabetes:
            # Low glycemic index foods
            filtered = filtered[filtered['Glycemic Index'] <= 55]
            # Also check the diabetes suitability column if exists
            if 'Suitable for Diabetes' in filtered.columns:
                filtered = filtered[filtered['Suitable for Diabetes'] == 1]
        
        # Filter for blood pressure
        if blood_pressure:
            # Low sodium foods
            filtered = filtered[filtered['Sodium Content'] <= 300]
            if 'Suitable for Blood Pressure' in filtered.columns:
                filtered = filtered[filtered['Suitable for Blood Pressure'] == 1]
        
        # Handle allergies
        if allergies:
            allergies_lower = [a.lower() for a in allergies]
            for allergy in allergies_lower:
                if 'nut' in allergy:
                    nut_words = ['almond', 'walnut', 'peanut', 'cashew', 'nut']
                    for word in nut_words:
                        filtered = filtered[~filtered['Food Name'].str.lower().str.contains(word, na=False)]
                if 'gluten' in allergy:
                    gluten_words = ['bread', 'pasta', 'wheat', 'naan', 'roti', 'chapati', 'paratha']
                    for word in gluten_words:
                        filtered = filtered[~filtered['Food Name'].str.lower().str.contains(word, na=False)]
                if 'lactose' in allergy or 'dairy' in allergy:
                    dairy_words = ['milk', 'cheese', 'yogurt', 'paneer', 'cream', 'butter', 'lassi']
                    for word in dairy_words:
                        filtered = filtered[~filtered['Food Name'].str.lower().str.contains(word, na=False)]
        
        # Handle dietary preferences
        if dietary_preference:
            pref = dietary_preference.lower()
            if pref == 'vegetarian':
                meat_words = ['chicken', 'beef', 'lamb', 'mutton', 'fish', 'salmon', 'tuna', 
                             'shrimp', 'prawn', 'turkey', 'pork', 'meat', 'kebab', 'kofta']
                for word in meat_words:
                    filtered = filtered[~filtered['Food Name'].str.lower().str.contains(word, na=False)]
            elif pref == 'vegan':
                animal_words = ['chicken', 'beef', 'lamb', 'mutton', 'fish', 'salmon', 'tuna',
                               'shrimp', 'prawn', 'turkey', 'pork', 'meat', 'egg', 'milk',
                               'cheese', 'yogurt', 'paneer', 'cream', 'butter', 'honey']
                for word in animal_words:
                    filtered = filtered[~filtered['Food Name'].str.lower().str.contains(word, na=False)]
            elif pref == 'keto':
                # Low carb foods
                filtered = filtered[filtered['Carbohydrates'] <= 20]
        
        return filtered
    
    def calculate_target_calories(self, weight, height, age, gender, activity_level='moderate'):
        """Calculate daily calorie target using Harris-Benedict equation."""
        # Calculate BMR
        if gender.lower() in ['male', 'm']:
            bmr = 88.362 + (13.397 * weight) + (4.799 * height) - (5.677 * age)
        else:
            bmr = 447.593 + (9.247 * weight) + (3.098 * height) - (4.330 * age)
        
        # Activity multipliers
        multipliers = {
            'sedentary': 1.2,
            'light': 1.375,
            'moderate': 1.55,
            'active': 1.725,
            'very_active': 1.9
        }
        
        tdee = bmr * multipliers.get(activity_level, 1.55)
        return int(tdee)
    
    def generate_meal_plan(self, target_calories=2000, diabetes=False, blood_pressure=False,
                          allergies=None, dietary_preference=None, preferred_cuisine=None):
        """
        Generate a full day meal plan (Breakfast, Snack, Lunch, Dinner).
        
        Parameters:
        -----------
        target_calories : int
            Total daily calorie target
        diabetes : bool
            Whether to filter for diabetes-friendly foods
        blood_pressure : bool
            Whether to filter for blood pressure-friendly foods
        allergies : list
            List of allergies (e.g., ['Nut Allergy', 'Gluten Intolerance'])
        dietary_preference : str
            Diet type (e.g., 'Vegetarian', 'Vegan', 'Keto')
        preferred_cuisine : str
            Preferred cuisine style (e.g., 'Indian', 'Mediterranean', 'Asian')
        
        Returns:
        --------
        dict : Full day meal plan with nutritional information
        """
        # Calorie distribution for each meal
        meal_calories = {
            'Breakfast': target_calories * 0.25,  # 25%
            'Snack': target_calories * 0.10,      # 10%
            'Lunch': target_calories * 0.35,      # 35%
            'Dinner': target_calories * 0.30      # 30%
        }
        
        # Define what constitutes a "proper meal" vs ingredient for each meal type
        ingredient_exclusions = ['oil', 'butter', 'cream', 'salt', 'sugar', 'honey',
                                 'vinegar', 'sauce', 'syrup', 'flour', 'powder', 'garlic',
                                 'ginger', 'onions', 'onion', 'seeds', 'seed', 'flaxseed',
                                 'flaxseeds', 'chia seed', 'chia seeds']
        
        meal_plan = {}
        total_nutrition = {
            'Calories': 0, 'Carbohydrates': 0, 'Protein': 0, 
            'Fat': 0, 'Fiber': 0
        }
        
        used_foods = []  # Track used foods to avoid repetition
        
        for meal_type, cal_target in meal_calories.items():
            # Get foods for this meal type
            foods = self.get_foods_by_meal_type(meal_type)
            
            # Remove pure ingredients (things you don't eat alone)
            for excl in ingredient_exclusions:
                foods = foods[~foods['Food Name'].str.lower().str.endswith(excl)]
                # Also remove if it's just the ingredient name
                foods = foods[foods['Food Name'].str.lower() != excl]
            
            # Remove already used foods
            foods = foods[~foods['Food Name'].isin(used_foods)]
            
            # Apply health filters
            foods = self.filter_by_health_conditions(
                foods, diabetes, blood_pressure, allergies, dietary_preference
            )
            
            # Filter by cuisine if specified
            if preferred_cuisine and len(foods) > 3:
                cuisine_lower = preferred_cuisine.lower()
                if cuisine_lower == 'indian':
                    indian_foods = foods[foods['Food Name'].str.lower().str.contains(
                        'dal|curry|biryani|paneer|roti|chapati|dosa|idli|sambar|rasam|paratha|pulao|masala|tikka|tandoori|korma|palak|aloo|gobi|bhaji|chana|rajma|upma|pongal|uttapam|khichdi|poha|dhokla|thepla|vada', 
                        na=False)]
                    if len(indian_foods) >= 2:
                        foods = indian_foods
                elif cuisine_lower == 'mediterranean':
                    med_foods = foods[foods['Food Name'].str.lower().str.contains(
                        'hummus|falafel|salad|olive|greek|quinoa|salmon|chicken|vegetable|tomato|cucumber|yogurt|tabbouleh|pita|grilled', 
                        na=False)]
                    if len(med_foods) >= 2:
                        foods = med_foods
                elif cuisine_lower in ['middle eastern', 'arab', 'arabic']:
                    arab_foods = foods[foods['Food Name'].str.lower().str.contains(
                        'hummus|falafel|shawarma|kebab|kabsa|mandi|tabbouleh|fattoush|labneh|kibbeh|mansaf|kunafa|kofta|shish|samboosa', 
                        na=False)]
                    if len(arab_foods) >= 2:
                        foods = arab_foods
                elif cuisine_lower == 'asian':
                    asian_foods = foods[foods['Food Name'].str.lower().str.contains(
                        'stir|noodle|soy|tofu|rice|miso|sushi|teriyaki|dim sum|wok|sesame', 
                        na=False)]
                    if len(asian_foods) >= 2:
                        foods = asian_foods
                elif cuisine_lower == 'pakistani':
                    pak_foods = foods[foods['Food Name'].str.lower().str.contains(
                        'biryani|nihari|haleem|karahi|korma|seekh|chapli|kebab|paratha|naan|roti|chapati|dal|daal|chana|aloo|gobi|palak|paneer|tikka|tandoori|samosa|pakora|halwa|kheer|lassi|raita|pulao|keema|qorma|sajji|paye|siri|kata kat|brain|maghaz|tawa|handi|dum|gosht|mutton|chicken curry|fish curry|bhuna|achari|lahori|peshawari|karachi', 
                        na=False)]
                    if len(pak_foods) >= 2:
                        foods = pak_foods
                elif cuisine_lower == 'western':
                    western_foods = foods[foods['Food Name'].str.lower().str.contains(
                        'chicken|beef|burger|salad|steak|pasta|sandwich|grilled|baked|roasted|soup|omelette', 
                        na=False)]
                    if len(western_foods) >= 2:
                        foods = western_foods
            
            # Fallback to original foods of this meal type if filters are too restrictive
            if len(foods) == 0:
                foods = self.get_foods_by_meal_type(meal_type)
                for excl in ingredient_exclusions:
                    foods = foods[~foods['Food Name'].str.lower().str.endswith(excl)]
                foods = foods[~foods['Food Name'].isin(used_foods)]
            
            if len(foods) > 0:
                # Calculate a meal score based on:
                # 1. How close to target calories
                # 2. Whether it's a "complete" meal/dish
                foods = foods.copy()
                foods['cal_diff'] = abs(foods['Calories'] - cal_target)
                
                # Bonus for complete dish names (containing certain words)
                complete_meal_words = ['curry', 'biryani', 'soup', 'salad', 'stir', 
                                      'grilled', 'baked', 'roasted', 'fried', 'steamed',
                                      'masala', 'wrap', 'bowl', 'rice', 'noodle', 'pasta']
                
                def meal_quality_score(row):
                    score = 0
                    name_lower = row['Food Name'].lower()
                    # Bonus for complete dishes
                    for word in complete_meal_words:
                        if word in name_lower:
                            score += 100
                    # Penalty for raw single ingredients
                    single_ingredients = ['raw', 'plain', 'fresh']
                    for word in single_ingredients:
                        if word in name_lower:
                            score -= 50
                    # Bonus for balanced macros
                    if row['Protein'] > 5 and row['Carbohydrates'] > 10:
                        score += 50
                    return score
                
                foods['quality_score'] = foods.apply(meal_quality_score, axis=1)
                
                # Combined score (lower is better for cal_diff, higher is better for quality)
                # Normalize and combine
                if len(foods) > 1:
                    cal_diff_norm = (foods['cal_diff'] - foods['cal_diff'].min()) / (foods['cal_diff'].max() - foods['cal_diff'].min() + 1)
                    quality_norm = (foods['quality_score'] - foods['quality_score'].min()) / (foods['quality_score'].max() - foods['quality_score'].min() + 1)
                    foods['combined_score'] = cal_diff_norm - quality_norm  # Lower is better
                else:
                    foods['combined_score'] = 0
                
                # Get top foods and randomly select one for variety
                top_foods = foods.nsmallest(min(5, len(foods)), 'combined_score')
                selected = top_foods.sample(1).iloc[0]
                
                used_foods.append(selected['Food Name'])
                
                meal_plan[meal_type] = {
                    'Food': selected['Food Name'],
                    'Calories': selected['Calories'],
                    'Carbohydrates': selected['Carbohydrates'],
                    'Protein': selected['Protein'],
                    'Fat': selected['Fat'],
                    'Fiber': selected.get('Fiber Content', 0),
                    'Glycemic_Index': selected.get('Glycemic Index', 0)
                }
                
                # Update totals
                total_nutrition['Calories'] += selected['Calories']
                total_nutrition['Carbohydrates'] += selected['Carbohydrates']
                total_nutrition['Protein'] += selected['Protein']
                total_nutrition['Fat'] += selected['Fat']
                total_nutrition['Fiber'] += selected.get('Fiber Content', 0)
            else:
                meal_plan[meal_type] = {
                    'Food': 'No suitable food found',
                    'Calories': 0, 'Carbohydrates': 0,
                    'Protein': 0, 'Fat': 0, 'Fiber': 0
                }
        
        return {
            'meal_plan': meal_plan,
            'total_nutrition': total_nutrition,
            'target_calories': target_calories,
            'calorie_difference': target_calories - total_nutrition['Calories']
        }
    
    def print_meal_plan(self, plan):
        """Pretty print the meal plan."""
        print("\n" + "="*70)
        print(" 🍽️  YOUR PERSONALIZED DAILY MEAL PLAN ".center(70, "="))
        print("="*70)
        
        meal_emojis = {
            'Breakfast': '🌅',
            'Snack': '🥜',
            'Lunch': '🍱',
            'Dinner': '🌙'
        }
        
        for meal_type in ['Breakfast', 'Snack', 'Lunch', 'Dinner']:
            meal = plan['meal_plan'][meal_type]
            emoji = meal_emojis[meal_type]
            
            print(f"\n{emoji} {meal_type.upper()}")
            print("-" * 50)
            print(f"   🍴 {meal['Food']}")
            print(f"   📊 Calories: {meal['Calories']:.0f} kcal")
            print(f"   🥖 Carbs: {meal['Carbohydrates']:.1f}g | "
                  f"🥩 Protein: {meal['Protein']:.1f}g | "
                  f"🧈 Fat: {meal['Fat']:.1f}g")
            if meal.get('Fiber', 0) > 0:
                print(f"   🌾 Fiber: {meal['Fiber']:.1f}g")
        
        # Print totals
        total = plan['total_nutrition']
        print("\n" + "="*70)
        print(" 📈 DAILY NUTRITION SUMMARY ".center(70, "="))
        print("="*70)
        print(f"\n   Total Calories: {total['Calories']:.0f} / {plan['target_calories']} kcal")
        print(f"   Difference: {plan['calorie_difference']:.0f} kcal")
        print(f"\n   Carbohydrates: {total['Carbohydrates']:.1f}g")
        print(f"   Protein: {total['Protein']:.1f}g")
        print(f"   Fat: {total['Fat']:.1f}g")
        print(f"   Fiber: {total['Fiber']:.1f}g")
        print("="*70)


    def generate_weekly_plan(self, target_calories=2000, diabetes=False, blood_pressure=False,
                             allergies=None, dietary_preference=None, preferred_cuisine=None):
        """
        Generate a 7-day meal plan with variety.
        """
        days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        weekly_plan = {}
        
        for day in days:
            # Each day gets a fresh plan with variety
            np.random.seed(hash(day) % 2**32)  # Different seed for each day
            plan = self.generate_meal_plan(
                target_calories=target_calories,
                diabetes=diabetes,
                blood_pressure=blood_pressure,
                allergies=allergies,
                dietary_preference=dietary_preference,
                preferred_cuisine=preferred_cuisine
            )
            weekly_plan[day] = plan
        
        return weekly_plan
    
    def print_weekly_plan(self, weekly_plan):
        """Print a weekly meal plan."""
        print("\n" + "="*80)
        print(" 📅 YOUR 7-DAY PERSONALIZED MEAL PLAN ".center(80, "="))
        print("="*80)
        
        for day, plan in weekly_plan.items():
            print(f"\n{'─'*80}")
            print(f"📆 {day.upper()}")
            print('─'*80)
            
            for meal_type in ['Breakfast', 'Snack', 'Lunch', 'Dinner']:
                meal = plan['meal_plan'][meal_type]
                icon = {'Breakfast': '🌅', 'Snack': '🥜', 'Lunch': '🍱', 'Dinner': '🌙'}[meal_type]
                print(f"   {icon} {meal_type}: {meal['Food']} ({meal['Calories']:.0f} cal)")
            
            total = plan['total_nutrition']['Calories']
            print(f"   📊 Total: {total:.0f} cal")


def main():
    """Main function to train classifier and demonstrate meal planning."""
    print("\n" + "="*70)
    print(" SMART DIET - MEAL CLASSIFIER & PLANNER ".center(70, "="))
    print("="*70)
    
    # Train the meal classifier
    print("\n📚 Training Meal Type Classifier...")
    train_meal_classifier()
    
    # Create meal planner instance
    print("\n" + "="*70)
    print(" GENERATING SAMPLE MEAL PLANS ".center(70, "="))
    print("="*70)
    
    planner = MealPlanner()
    
    # Example 1: Basic meal plan
    print("\n\n🧑 Example 1: Standard Adult (2000 calories)")
    plan1 = planner.generate_meal_plan(target_calories=2000)
    planner.print_meal_plan(plan1)
    
    # Example 2: Diabetic patient
    print("\n\n🧑‍⚕️ Example 2: Diabetic Patient (1800 calories, Low GI)")
    plan2 = planner.generate_meal_plan(
        target_calories=1800,
        diabetes=True,
        dietary_preference='Vegetarian'
    )
    planner.print_meal_plan(plan2)
    
    # Example 3: Indian cuisine preference
    print("\n\n🇮🇳 Example 3: Indian Cuisine Preference (2200 calories)")
    plan3 = planner.generate_meal_plan(
        target_calories=2200,
        preferred_cuisine='Indian'
    )
    planner.print_meal_plan(plan3)
    
    # Example 4: Blood pressure + Nut allergy
    print("\n\n❤️ Example 4: Hypertension + Nut Allergy (1600 calories)")
    plan4 = planner.generate_meal_plan(
        target_calories=1600,
        blood_pressure=True,
        allergies=['Nut Allergy']
    )
    planner.print_meal_plan(plan4)
    
    # Example 5: Middle Eastern cuisine
    print("\n\n🌙 Example 5: Middle Eastern Cuisine (1900 calories)")
    plan5 = planner.generate_meal_plan(
        target_calories=1900,
        preferred_cuisine='Middle Eastern'
    )
    planner.print_meal_plan(plan5)
    
    # Example 6: Weekly meal plan
    print("\n\n📅 Example 6: 7-Day Indian Vegetarian Meal Plan")
    weekly = planner.generate_weekly_plan(
        target_calories=2000,
        dietary_preference='Vegetarian',
        preferred_cuisine='Indian'
    )
    planner.print_weekly_plan(weekly)
    
    print("\n" + "="*70)
    print(" MEAL CLASSIFIER TRAINING COMPLETE! ".center(70, "="))
    print("="*70)
    print("\n✅ Models saved in: models/meal_classifier/")
    print("✅ Food database with meal types: food_database_with_meals.csv")
    print("\n🎯 You can now use MealPlanner class to generate personalized meal plans!")
    print("="*70)


if __name__ == "__main__":
    main()
