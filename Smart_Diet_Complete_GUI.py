"""
Smart Diet Food Recommender & Meal Planner - Complete GUI
Combines food recommendations with full day meal planning (Breakfast, Snack, Lunch, Dinner)
Supports Pakistani cuisine and personalized health goals
"""

import tkinter as tk
from tkinter import ttk, messagebox, font
import pandas as pd
import numpy as np
import joblib
import os
import random
from datetime import datetime

# Import meal planner
from meal_classifier import MealPlanner, train_meal_classifier


class FoodRecommender:
    """Handles food recommendations based on health profile"""
    
    def __init__(self, csv_path="pred_food.csv"):
        self.df = pd.read_csv(csv_path)
        self.model = None
        self.load_model()
    
    def load_model(self):
        """Load the trained model"""
        model_paths = [
            "models/smart_diet/Smart_Diet_XGBoost.joblib",
            "models/smart_diet/Smart_Diet_RandomForest.joblib",
            "models/smart_diet/Smart_Diet_Random_Forest.joblib"
        ]
        
        for path in model_paths:
            if os.path.exists(path):
                try:
                    self.model = joblib.load(path)
                    print(f"✓ Loaded model: {path}")
                    return
                except Exception as e:
                    print(f"Error loading {path}: {e}")
        
        print("⚠ No model found. Using rule-based recommendations.")
    
    def predict_health_class(self, user_data):
        """Predict health class based on user input"""
        if self.model is None:
            return self._rule_based_health_class(user_data)
        
        try:
            features = self._create_features(user_data)
            prediction = self.model.predict(features)[0]
            return int(prediction)
        except Exception as e:
            print(f"Prediction error: {e}")
            return self._rule_based_health_class(user_data)
    
    def _rule_based_health_class(self, user_data):
        """Simple rule-based health classification"""
        score = 50
        
        bmi = user_data['weight'] / ((user_data['height'] / 100) ** 2)
        if 18.5 <= bmi <= 24.9:
            score += 15
        elif bmi < 18.5 or bmi > 30:
            score -= 20
        else:
            score -= 10
        
        if user_data['blood_pressure_sys'] < 120 and user_data['blood_pressure_dia'] < 80:
            score += 10
        elif user_data['blood_pressure_sys'] > 140 or user_data['blood_pressure_dia'] > 90:
            score -= 15
        
        if user_data['blood_sugar'] < 100:
            score += 10
        elif user_data['blood_sugar'] > 126:
            score -= 15
        
        if score >= 70:
            return 3  # Excellent
        elif score >= 55:
            return 2  # Good
        elif score >= 40:
            return 1  # Average
        else:
            return 0  # Poor
    
    def _create_features(self, user_data):
        """Create feature array matching the model's expected input"""
        bmi = user_data['weight'] / ((user_data['height'] / 100) ** 2)
        
        features = {
            'Age': user_data['age'],
            'Weight': user_data['weight'],
            'Height': user_data['height'],
            'BMI': bmi,
            'Systolic_BP': user_data['blood_pressure_sys'],
            'Diastolic_BP': user_data['blood_pressure_dia'],
            'Blood_Sugar_Level': user_data['blood_sugar'],
            'Cholesterol_Level': user_data.get('cholesterol', 180),
            'Activity_Level': user_data.get('activity_level', 1),
            'Daily_Calorie_Target': user_data.get('calorie_target', 2000),
            'Dietary_Preference': user_data.get('dietary_preference', 0),
            'BP_Category': 0 if user_data['blood_pressure_sys'] < 120 else (1 if user_data['blood_pressure_sys'] < 140 else 2),
            'Sugar_Category': 0 if user_data['blood_sugar'] < 100 else (1 if user_data['blood_sugar'] < 126 else 2),
            'BMI_Category': 0 if bmi < 18.5 else (1 if bmi < 25 else (2 if bmi < 30 else 3))
        }
        
        return pd.DataFrame([features])
    
    def get_food_recommendations(self, user_data, health_class, num_recommendations=10, health_goals=None):
        """Get personalized food recommendations"""
        df = self.df.copy()
        
        # Filter based on health conditions
        bmi = user_data['weight'] / ((user_data['height'] / 100) ** 2)
        
        # Calculate health score for each food
        df['Health_Score'] = 50
        
        # Glycemic index scoring
        df.loc[df['Glycemic Index'] <= 55, 'Health_Score'] += 15
        df.loc[(df['Glycemic Index'] > 55) & (df['Glycemic Index'] <= 70), 'Health_Score'] += 5
        df.loc[df['Glycemic Index'] > 70, 'Health_Score'] -= 10
        
        # Fiber scoring
        df.loc[df['Fiber Content'] >= 5, 'Health_Score'] += 10
        df.loc[df['Fiber Content'] >= 3, 'Health_Score'] += 5
        
        # Protein scoring
        df.loc[df['Protein'] >= 15, 'Health_Score'] += 10
        df.loc[df['Protein'] >= 8, 'Health_Score'] += 5
        
        # Sodium penalty
        df.loc[df['Sodium Content'] > 500, 'Health_Score'] -= 10
        df.loc[df['Sodium Content'] > 800, 'Health_Score'] -= 15
        
        # Apply health goals
        if health_goals:
            df = self._apply_health_goals(df, health_goals)
        
        # Diabetes filter
        if user_data['blood_sugar'] > 100:
            df = df[df['Suitable for Diabetes'] == 1]
        
        # Blood pressure filter
        if user_data['blood_pressure_sys'] > 130:
            df = df[df['Suitable for Blood Pressure'] == 1]
        
        # Sort by health score and remove duplicates
        df = df.drop_duplicates(subset=['Food Name'])
        df = df.nlargest(num_recommendations, 'Health_Score')
        
        return df
    
    def _apply_health_goals(self, df, goals):
        """Apply health goal boosts to food scores"""
        for goal, value in goals.items():
            if value:
                if goal == 'lose_weight':
                    df.loc[df['Calories'] < 200, 'Health_Score'] += 15
                    df.loc[df['Fiber Content'] >= 5, 'Health_Score'] += 10
                elif goal == 'build_muscle':
                    df.loc[df['Protein'] >= 15, 'Health_Score'] += 20
                    df.loc[df['Protein'] >= 10, 'Health_Score'] += 10
                elif goal == 'boost_energy':
                    df.loc[(df['Carbohydrates'] >= 20) & (df['Glycemic Index'] <= 70), 'Health_Score'] += 10
                elif goal == 'heart_health':
                    df.loc[df['Sodium Content'] < 300, 'Health_Score'] += 15
                    df.loc[df['Fiber Content'] >= 3, 'Health_Score'] += 10
                elif goal == 'brain_function':
                    df.loc[df['Fat'] >= 5, 'Health_Score'] += 10
                elif goal == 'bone_strength':
                    df.loc[df['Calcium Content'] >= 100, 'Health_Score'] += 15
                elif goal == 'better_sleep':
                    df.loc[df['Carbohydrates'] >= 15, 'Health_Score'] += 5
                elif goal == 'immunity':
                    df.loc[df['Fiber Content'] >= 3, 'Health_Score'] += 10
                elif goal == 'blood_sugar':
                    df.loc[df['Glycemic Index'] <= 55, 'Health_Score'] += 20
                    df.loc[df['Fiber Content'] >= 5, 'Health_Score'] += 10
                elif goal == 'detox':
                    df.loc[df['Fiber Content'] >= 5, 'Health_Score'] += 15
        
        return df


class SmartDietCompleteApp:
    """Complete Smart Diet GUI with Food Recommendations AND Meal Planning"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("🍽️ Smart Diet - Food Recommender & Meal Planner")
        self.root.geometry("1400x900")
        self.root.minsize(1200, 800)
        
        # Modern color scheme
        self.colors = {
            'bg_gradient_1': '#0f0f1a',
            'bg_gradient_2': '#1a1a2e',
            'card_bg': '#16213e',
            'card_hover': '#1f3460',
            'accent_purple': '#9d4edd',
            'accent_blue': '#4cc9f0',
            'accent_gold': '#ffd700',
            'text_primary': '#ffffff',
            'text_secondary': '#a0a0b0',
            'text_muted': '#707080',
            'success': '#00ff88',
            'warning': '#ffaa00',
            'danger': '#ff4444',
            'input_bg': '#1e2746',
            'input_border': '#3a4a6b',
            'button_gradient': '#6c63ff',
            'meal_breakfast': '#FF9800',
            'meal_snack': '#4CAF50',
            'meal_lunch': '#2196F3',
            'meal_dinner': '#9C27B0'
        }
        
        # Food emojis
        self.food_emojis = ['🥗', '🍳', '🥙', '🍲', '🥘', '🍛', '🍜', '🥣', '🍚', '🥦', 
                           '🥕', '🍎', '🍊', '🥑', '🥬', '🍗', '🐟', '🥚', '🧀', '🥜']
        
        # Configure root
        self.root.configure(bg=self.colors['bg_gradient_1'])
        
        # Initialize components
        self.recommender = FoodRecommender()
        self.meal_planner = None
        self._initialize_meal_planner()
        
        # Input variables
        self.vars = {}
        
        # Build UI
        self.setup_ui()
        self.show_welcome_message()
    
    def _initialize_meal_planner(self):
        """Initialize the meal planner"""
        try:
            self.meal_planner = MealPlanner()  # No arguments needed
            print("✓ Meal planner initialized")
        except Exception as e:
            print(f"Meal planner initialization error: {e}")
            import traceback
            traceback.print_exc()
            self.meal_planner = None
    
    def setup_ui(self):
        """Setup the main UI"""
        # Main container
        main_container = tk.Frame(self.root, bg=self.colors['bg_gradient_1'])
        main_container.pack(fill='both', expand=True)
        
        # Header
        self.create_header(main_container)
        
        # Content area
        content_frame = tk.Frame(main_container, bg=self.colors['bg_gradient_1'])
        content_frame.pack(fill='both', expand=True, padx=20, pady=10)
        
        # Left panel - Input
        left_panel = tk.Frame(content_frame, bg=self.colors['card_bg'], width=380)
        left_panel.pack(side='left', fill='y', padx=(0, 15))
        left_panel.pack_propagate(False)
        
        self.create_input_panel(left_panel)
        
        # Right panel - Results (scrollable)
        right_panel = tk.Frame(content_frame, bg=self.colors['bg_gradient_1'])
        right_panel.pack(side='left', fill='both', expand=True)
        
        self.create_results_panel(right_panel)
    
    def create_header(self, parent):
        """Create header with title"""
        header = tk.Frame(parent, bg=self.colors['bg_gradient_2'], height=80)
        header.pack(fill='x')
        header.pack_propagate(False)
        
        # Title
        title_frame = tk.Frame(header, bg=self.colors['bg_gradient_2'])
        title_frame.pack(fill='both', expand=True, padx=30, pady=15)
        
        tk.Label(
            title_frame,
            text="🍽️ Smart Diet Food Recommender & Meal Planner",
            font=('Segoe UI', 24, 'bold'),
            bg=self.colors['bg_gradient_2'],
            fg=self.colors['accent_gold']
        ).pack(side='left')
        
        # Health status indicator
        self.health_status_frame = tk.Frame(title_frame, bg=self.colors['text_muted'], padx=15, pady=8)
        self.health_status_frame.pack(side='right')
        
        self.health_status_icon = tk.Label(
            self.health_status_frame,
            text="❓",
            font=('Segoe UI Emoji', 16),
            bg=self.colors['text_muted'],
            fg='white'
        )
        self.health_status_icon.pack(side='left', padx=(0, 8))
        
        status_text_frame = tk.Frame(self.health_status_frame, bg=self.colors['text_muted'])
        status_text_frame.pack(side='left')
        
        self.health_status_label = tk.Label(
            status_text_frame,
            text="Enter your details",
            font=('Segoe UI', 11, 'bold'),
            bg=self.colors['text_muted'],
            fg='white'
        )
        self.health_status_label.pack(anchor='w')
        
        self.health_status_desc = tk.Label(
            status_text_frame,
            text="to get recommendations",
            font=('Segoe UI', 9),
            bg=self.colors['text_muted'],
            fg='white'
        )
        self.health_status_desc.pack(anchor='w')
    
    def create_input_panel(self, parent):
        """Create input panel with health profile fields - SCROLLABLE"""
        # Scrollable canvas
        self.input_canvas = tk.Canvas(parent, bg=self.colors['card_bg'], highlightthickness=0)
        scrollbar = ttk.Scrollbar(parent, orient="vertical", command=self.input_canvas.yview)
        self.input_scroll_frame = tk.Frame(self.input_canvas, bg=self.colors['card_bg'])
        
        self.input_canvas.create_window((0, 0), window=self.input_scroll_frame, anchor="nw", width=360)
        self.input_canvas.configure(yscrollcommand=scrollbar.set)
        
        # Update scroll region when content changes
        def update_input_scroll(event=None):
            self.input_canvas.configure(scrollregion=self.input_canvas.bbox("all"))
        self.input_scroll_frame.bind("<Configure>", update_input_scroll)
        
        scrollbar.pack(side="right", fill="y")
        self.input_canvas.pack(side="left", fill="both", expand=True)
        
        # Store reference for scroll binding
        scroll_frame = self.input_scroll_frame
        
        # Panel title
        tk.Label(
            scroll_frame,
            text="📋 Your Health Profile",
            font=('Segoe UI', 16, 'bold'),
            bg=self.colors['card_bg'],
            fg=self.colors['accent_purple']
        ).pack(pady=(20, 15), padx=20, anchor='w')
        
        # Input fields
        input_frame = tk.Frame(scroll_frame, bg=self.colors['card_bg'])
        input_frame.pack(fill='x', padx=20)
        
        # Basic info
        self.create_input_field(input_frame, "Age", "age", "years")
        self.create_input_field(input_frame, "Weight", "weight", "kg")
        self.create_input_field(input_frame, "Height", "height", "cm")
        
        # Health metrics
        self.create_input_field(input_frame, "Systolic BP", "bp_sys", "mmHg")
        self.create_input_field(input_frame, "Diastolic BP", "bp_dia", "mmHg")
        self.create_input_field(input_frame, "Blood Sugar", "blood_sugar_level", "mg/dL")
        self.create_input_field(input_frame, "Cholesterol", "cholesterol", "mg/dL")
        
        # Calorie target
        self.create_input_field(input_frame, "Calorie Target", "calorie_target", "kcal")
        
        # Cuisine preference
        tk.Label(
            input_frame,
            text="🍛 Cuisine Preference",
            font=('Segoe UI', 11, 'bold'),
            bg=self.colors['card_bg'],
            fg=self.colors['text_primary']
        ).pack(anchor='w', pady=(15, 5))
        
        self.vars['cuisine'] = tk.StringVar(value="All")
        cuisine_combo = ttk.Combobox(
            input_frame,
            textvariable=self.vars['cuisine'],
            values=["All", "Pakistani", "Indian", "Mediterranean", "Western", "Asian"],
            state='readonly',
            font=('Segoe UI', 10)
        )
        cuisine_combo.pack(fill='x', pady=(0, 10))
        
        # Health Conditions Section
        tk.Label(
            input_frame,
            text="🏥 Health Conditions",
            font=('Segoe UI', 11, 'bold'),
            bg=self.colors['card_bg'],
            fg=self.colors['text_primary']
        ).pack(anchor='w', pady=(15, 5))
        
        conditions_frame = tk.Frame(input_frame, bg=self.colors['card_bg'])
        conditions_frame.pack(fill='x', pady=5)
        
        conditions = [
            ('has_diabetes', '🩸 Diabetes'),
            ('has_bp', '💓 High Blood Pressure'),
            ('has_cholesterol', '🫀 High Cholesterol')
        ]
        
        for key, label in conditions:
            self.vars[key] = tk.BooleanVar(value=False)
            cb = tk.Checkbutton(
                conditions_frame,
                text=label,
                variable=self.vars[key],
                font=('Segoe UI', 10),
                bg=self.colors['card_bg'],
                fg=self.colors['text_secondary'],
                selectcolor=self.colors['input_bg'],
                activebackground=self.colors['card_bg'],
                activeforeground=self.colors['danger']
            )
            cb.pack(anchor='w', pady=2)
        
        # Health goals
        tk.Label(
            input_frame,
            text="🎯 Health Goals",
            font=('Segoe UI', 11, 'bold'),
            bg=self.colors['card_bg'],
            fg=self.colors['text_primary']
        ).pack(anchor='w', pady=(10, 5))
        
        goals = [
            ('lose_weight', '🔥 Lose Weight'),
            ('build_muscle', '💪 Build Muscle (High Protein)'),
            ('boost_energy', '⚡ Boost Energy'),
            ('heart_health', '❤️ Heart Health'),
            ('blood_sugar', '🩸 Control Blood Sugar'),
            ('immunity', '🛡️ Boost Immunity')
        ]
        
        goals_frame = tk.Frame(input_frame, bg=self.colors['card_bg'])
        goals_frame.pack(fill='x', pady=5)
        
        for i, (key, label) in enumerate(goals):
            self.vars[key] = tk.BooleanVar(value=False)
            cb = tk.Checkbutton(
                goals_frame,
                text=label,
                variable=self.vars[key],
                font=('Segoe UI', 10),
                bg=self.colors['card_bg'],
                fg=self.colors['text_secondary'],
                selectcolor=self.colors['input_bg'],
                activebackground=self.colors['card_bg'],
                activeforeground=self.colors['accent_purple']
            )
            cb.pack(anchor='w', pady=2)
        
        # Generate button
        btn_frame = tk.Frame(scroll_frame, bg=self.colors['card_bg'])
        btn_frame.pack(fill='x', padx=20, pady=25)
        
        generate_btn = tk.Button(
            btn_frame,
            text="🚀 Generate Recommendations & Meal Plan",
            font=('Segoe UI', 12, 'bold'),
            bg=self.colors['accent_purple'],
            fg='white',
            activebackground=self.colors['button_gradient'],
            activeforeground='white',
            cursor='hand2',
            relief='flat',
            pady=12,
            command=self.generate_all
        )
        generate_btn.pack(fill='x')
    
    def create_input_field(self, parent, label, key, unit):
        """Create a labeled input field with validation range hint and auto-fill button"""
        frame = tk.Frame(parent, bg=self.colors['card_bg'])
        frame.pack(fill='x', pady=5)
        
        # Validation ranges
        ranges = {
            'age': (1, 120),
            'weight': (20, 300),
            'height': (50, 250),
            'bp_sys': (70, 250),
            'bp_dia': (40, 150),
            'blood_sugar_level': (30, 600),
            'cholesterol': (50, 500),
            'calorie_target': (800, 6000)
        }
        
        # Label with range hint
        range_text = ""
        if key in ranges:
            min_val, max_val = ranges[key]
            range_text = f" [{min_val}-{max_val}]"
        
        tk.Label(
            frame,
            text=f"{label} ({unit}){range_text}",
            font=('Segoe UI', 10),
            bg=self.colors['card_bg'],
            fg=self.colors['text_secondary']
        ).pack(anchor='w')
        
        # Entry row with input field and auto-fill button
        entry_row = tk.Frame(frame, bg=self.colors['card_bg'])
        entry_row.pack(fill='x')
        
        # Create StringVar FIRST and set default BEFORE creating Entry
        self.vars[key] = tk.StringVar()
        
        # Default values - set BEFORE creating Entry widget
        defaults = {
            'age': '30',
            'weight': '70',
            'height': '170',
            'bp_sys': '120',
            'bp_dia': '80',
            'blood_sugar_level': '95',
            'cholesterol': '180',
            'calorie_target': '2000'
        }
        if key in defaults:
            self.vars[key].set(defaults[key])
        
        # Now create Entry with the pre-set StringVar
        entry = tk.Entry(
            entry_row,
            textvariable=self.vars[key],
            font=('Segoe UI', 11),
            bg=self.colors['input_bg'],
            fg=self.colors['text_primary'],
            insertbackground=self.colors['text_primary'],
            relief='flat',
            highlightthickness=1,
            highlightbackground=self.colors['input_border'],
            highlightcolor=self.colors['accent_purple']
        )
        entry.pack(side='left', fill='x', expand=True, ipady=8)
        
        # Store entry reference for auto-fill
        if not hasattr(self, 'entry_widgets'):
            self.entry_widgets = {}
        self.entry_widgets[key] = entry
        
        # Auto-fill button (? button) - only for health metrics that can be estimated
        estimatable_fields = ['bp_sys', 'bp_dia', 'blood_sugar_level', 'cholesterol', 'calorie_target']
        if key in estimatable_fields:
            auto_btn = tk.Button(
                entry_row,
                text="?",
                font=('Segoe UI', 9, 'bold'),
                bg=self.colors['accent_blue'],
                fg='white',
                width=3,
                cursor='hand2',
                relief='flat',
                command=lambda k=key: self.auto_fill_field(k)
            )
            auto_btn.pack(side='right', padx=(5, 0), ipady=4)
            
            # Tooltip on hover
            auto_btn.bind('<Enter>', lambda e, b=auto_btn: b.config(bg=self.colors['accent_purple']))
            auto_btn.bind('<Leave>', lambda e, b=auto_btn: b.config(bg=self.colors['accent_blue']))
    
    def auto_fill_field(self, field_key):
        """Auto-fill a field with estimated value based on similar profiles in dataset"""
        try:
            # Get current user inputs
            age = self.vars['age'].get().strip()
            weight = self.vars['weight'].get().strip()
            height = self.vars['height'].get().strip()
            
            # Need at least age, weight, height to estimate
            if not age or not weight or not height:
                messagebox.showinfo(
                    "Need More Info", 
                    "Please fill in Age, Weight, and Height first.\n\nThese are used to estimate the missing value from similar profiles."
                )
                return
            
            age = float(age)
            weight = float(weight)
            height = float(height)
            
            # Estimate based on field type
            estimated_value = self.estimate_health_metric(field_key, age, weight, height)
            
            if estimated_value is not None:
                self.vars[field_key].set(str(int(estimated_value)))
                messagebox.showinfo(
                    "Auto-Filled ✓",
                    f"Estimated value: {int(estimated_value)}\n\nBased on average for similar age/weight profiles.\nYou can adjust this if needed."
                )
            else:
                messagebox.showwarning("Estimation Failed", "Could not estimate value. Please enter manually.")
                
        except ValueError:
            messagebox.showerror("Input Error", "Please enter valid numbers for Age, Weight, and Height first.")
    
    def estimate_health_metric(self, field_key, age, weight, height):
        """Estimate a health metric based on age, weight, height using population averages"""
        # BMI for reference
        height_m = height / 100
        bmi = weight / (height_m ** 2)
        
        # Estimation formulas based on medical literature and population averages
        # These are approximations for healthy individuals
        
        if field_key == 'bp_sys':
            # Systolic BP increases with age and BMI
            # Base: 100-110 for young adults, increases ~0.5 mmHg per year after 30
            base_bp = 110
            age_factor = max(0, (age - 30) * 0.5)
            bmi_factor = max(0, (bmi - 22) * 1.5) if bmi > 22 else 0
            estimated = base_bp + age_factor + bmi_factor
            return min(140, max(90, estimated))  # Clamp to reasonable range
        
        elif field_key == 'bp_dia':
            # Diastolic BP
            base_bp = 70
            age_factor = max(0, (age - 30) * 0.3)
            bmi_factor = max(0, (bmi - 22) * 1.0) if bmi > 22 else 0
            estimated = base_bp + age_factor + bmi_factor
            return min(90, max(60, estimated))
        
        elif field_key == 'blood_sugar_level':
            # Fasting blood sugar (mg/dL)
            # Normal: 70-100, increases slightly with age and BMI
            base_sugar = 85
            age_factor = max(0, (age - 40) * 0.2)
            bmi_factor = max(0, (bmi - 25) * 1.5) if bmi > 25 else 0
            estimated = base_sugar + age_factor + bmi_factor
            return min(110, max(70, estimated))
        
        elif field_key == 'cholesterol':
            # Total cholesterol (mg/dL)
            # Increases with age, varies with BMI
            base_chol = 160
            age_factor = max(0, (age - 20) * 0.8)
            bmi_factor = max(0, (bmi - 22) * 2) if bmi > 22 else 0
            estimated = base_chol + age_factor + bmi_factor
            return min(220, max(140, estimated))
        
        elif field_key == 'calorie_target':
            # Estimate daily calorie needs using Mifflin-St Jeor equation
            # Assuming moderate activity level (1.55 multiplier)
            if hasattr(self, 'vars') and 'gender' in self.vars:
                is_male = self.vars['gender'].get().lower() == 'male'
            else:
                is_male = True  # Default assumption
            
            if is_male:
                bmr = 10 * weight + 6.25 * height - 5 * age + 5
            else:
                bmr = 10 * weight + 6.25 * height - 5 * age - 161
            
            tdee = bmr * 1.55  # Moderate activity
            return min(3500, max(1200, tdee))
        
        return None
    
    def create_results_panel(self, parent):
        """Create scrollable results panel"""
        # Canvas and scrollbar
        self.results_canvas = tk.Canvas(parent, bg=self.colors['bg_gradient_1'], highlightthickness=0)
        scrollbar = ttk.Scrollbar(parent, orient="vertical", command=self.results_canvas.yview)
        
        self.results_frame = tk.Frame(self.results_canvas, bg=self.colors['bg_gradient_1'])
        
        # Create window and store ID
        self.results_window_id = self.results_canvas.create_window((0, 0), window=self.results_frame, anchor="nw")
        self.results_canvas.configure(yscrollcommand=scrollbar.set)
        
        scrollbar.pack(side="right", fill="y")
        self.results_canvas.pack(side="left", fill="both", expand=True)
        
        # Update scroll region when content changes (with debounce to reduce jitter)
        self._scroll_update_pending = False
        def update_results_scroll(event=None):
            if not self._scroll_update_pending:
                self._scroll_update_pending = True
                self.root.after(10, do_update_scroll)
        
        def do_update_scroll():
            self._scroll_update_pending = False
            self.results_canvas.configure(scrollregion=self.results_canvas.bbox("all"))
        
        self.results_frame.bind("<Configure>", update_results_scroll)
        
        # Bind resize to adjust width
        def on_canvas_configure(event):
            self.results_canvas.itemconfig(self.results_window_id, width=event.width)
        self.results_canvas.bind("<Configure>", on_canvas_configure)
        
        # === SCROLL BINDING: Bind directly to each widget ===
        def scroll_input(event):
            self.input_canvas.yview_scroll(int(-1*(event.delta/120)), "units")
            return "break"
        
        def scroll_results(event):
            self.results_canvas.yview_scroll(int(-1*(event.delta/120)), "units")
            return "break"
        
        # Bind scroll to input panel widgets
        self.input_canvas.bind("<MouseWheel>", scroll_input)
        self.input_scroll_frame.bind("<MouseWheel>", scroll_input)
        
        # Bind scroll to results panel widgets
        self.results_canvas.bind("<MouseWheel>", scroll_results)
        self.results_frame.bind("<MouseWheel>", scroll_results)
        
        # Helper to bind scroll to all children recursively
        def bind_scroll_to_children(widget, scroll_func):
            widget.bind("<MouseWheel>", scroll_func)
            for child in widget.winfo_children():
                bind_scroll_to_children(child, scroll_func)
        
        # Store binding functions for later use when results are displayed
        self.bind_results_scroll = lambda: bind_scroll_to_children(self.results_frame, scroll_results)
        self.bind_input_scroll = lambda: bind_scroll_to_children(self.input_scroll_frame, scroll_input)
        
        # Bind input panel children
        self.root.after(100, self.bind_input_scroll)
    
    def show_welcome_message(self):
        """Show welcome message on startup"""
        welcome_frame = tk.Frame(self.results_frame, bg=self.colors['bg_gradient_1'])
        welcome_frame.pack(fill='both', expand=True, pady=50, padx=50)
        
        tk.Label(
            welcome_frame,
            text="🍽️",
            font=('Segoe UI Emoji', 72),
            bg=self.colors['bg_gradient_1']
        ).pack(pady=20)
        
        tk.Label(
            welcome_frame,
            text="Welcome to Smart Diet",
            font=('Segoe UI', 28, 'bold'),
            bg=self.colors['bg_gradient_1'],
            fg=self.colors['accent_gold']
        ).pack()
        
        tk.Label(
            welcome_frame,
            text="Food Recommender & Meal Planner",
            font=('Segoe UI', 16),
            bg=self.colors['bg_gradient_1'],
            fg=self.colors['text_secondary']
        ).pack(pady=(5, 25))
        
        features = [
            ("📊", "Personalized Recommendations", "Get foods tailored to your health profile"),
            ("🍳", "Full Day Meal Plans", "Breakfast, Snack, Lunch, and Dinner"),
            ("🍛", "Pakistani Cuisine Support", "Includes biryani, korma, paratha & more"),
            ("🎯", "Health Goal Optimization", "Weight loss, muscle building, and more")
        ]
        
        for emoji, title, desc in features:
            feature_frame = tk.Frame(welcome_frame, bg=self.colors['card_bg'])
            feature_frame.pack(fill='x', pady=8, padx=20, ipady=12)
            
            tk.Label(
                feature_frame,
                text=emoji,
                font=('Segoe UI Emoji', 24),
                bg=self.colors['card_bg']
            ).pack(side='left', padx=20)
            
            text_frame = tk.Frame(feature_frame, bg=self.colors['card_bg'])
            text_frame.pack(side='left', fill='x', expand=True)
            
            tk.Label(
                text_frame,
                text=title,
                font=('Segoe UI', 13, 'bold'),
                bg=self.colors['card_bg'],
                fg=self.colors['text_primary'],
                anchor='w'
            ).pack(anchor='w')
            
            tk.Label(
                text_frame,
                text=desc,
                font=('Segoe UI', 10),
                bg=self.colors['card_bg'],
                fg=self.colors['text_secondary'],
                anchor='w'
            ).pack(anchor='w')
        
        tk.Label(
            welcome_frame,
            text="👈 Fill in your health profile and click Generate!",
            font=('Segoe UI', 12, 'italic'),
            bg=self.colors['bg_gradient_1'],
            fg=self.colors['accent_purple']
        ).pack(pady=30)
    
    def generate_all(self):
        """Generate both food recommendations and meal plan"""
        
        # Validation ranges for all inputs
        validation_rules = {
            'age': {'min': 1, 'max': 120, 'name': 'Age'},
            'weight': {'min': 20, 'max': 300, 'name': 'Weight'},
            'height': {'min': 50, 'max': 250, 'name': 'Height'},
            'bp_sys': {'min': 70, 'max': 250, 'name': 'Systolic BP'},
            'bp_dia': {'min': 40, 'max': 150, 'name': 'Diastolic BP'},
            'blood_sugar_level': {'min': 30, 'max': 600, 'name': 'Blood Sugar'},
            'cholesterol': {'min': 50, 'max': 500, 'name': 'Cholesterol'},
            'calorie_target': {'min': 800, 'max': 6000, 'name': 'Calorie Target'}
        }
        
        # Collect and validate user data
        try:
            user_data = {
                'age': int(self.vars['age'].get()),
                'weight': float(self.vars['weight'].get()),
                'height': float(self.vars['height'].get()),
                'blood_pressure_sys': int(self.vars['bp_sys'].get()),
                'blood_pressure_dia': int(self.vars['bp_dia'].get()),
                'blood_sugar': int(self.vars['blood_sugar_level'].get()),
                'cholesterol': int(self.vars['cholesterol'].get()),
                'calorie_target': int(self.vars['calorie_target'].get())
            }
        except ValueError as e:
            messagebox.showerror("Input Error", "Please enter valid numbers for all fields.")
            return
        
        # Validate ranges
        errors = []
        field_mapping = {
            'age': 'age', 'weight': 'weight', 'height': 'height',
            'bp_sys': 'blood_pressure_sys', 'bp_dia': 'blood_pressure_dia',
            'blood_sugar_level': 'blood_sugar', 'cholesterol': 'cholesterol',
            'calorie_target': 'calorie_target'
        }
        
        for field, rules in validation_rules.items():
            data_key = field_mapping.get(field, field)
            value = user_data.get(data_key, user_data.get(field))
            if value < rules['min'] or value > rules['max']:
                errors.append(f"• {rules['name']}: {value} (valid range: {rules['min']}-{rules['max']})")
        
        # Additional validation: Systolic must be greater than Diastolic
        if user_data['blood_pressure_sys'] <= user_data['blood_pressure_dia']:
            errors.append("• Systolic BP must be greater than Diastolic BP")
        
        if errors:
            error_msg = "Please correct the following:\n\n" + "\n".join(errors)
            messagebox.showerror("Invalid Input", error_msg)
            return
        
        # Collect health conditions
        health_conditions = {
            'has_diabetes': self.vars['has_diabetes'].get(),
            'has_bp': self.vars['has_bp'].get(),
            'has_cholesterol': self.vars['has_cholesterol'].get()
        }
        
        # Collect health goals
        health_goals = {}
        for goal in ['lose_weight', 'build_muscle', 'boost_energy', 'heart_health', 'blood_sugar', 'immunity']:
            if self.vars[goal].get():
                health_goals[goal] = True
        
        # Calculate protein target for muscle building
        # Research: 1.6-2.2g protein per kg bodyweight for muscle gain
        protein_target = None
        if 'build_muscle' in health_goals:
            protein_target = user_data['weight'] * 1.8  # 1.8g per kg (middle of range)
            user_data['protein_target'] = protein_target
        
        # Get health class
        health_class = self.recommender.predict_health_class(user_data)
        self.update_health_status(health_class)
        
        # Get food recommendations
        foods = self.recommender.get_food_recommendations(
            user_data, 
            health_class, 
            num_recommendations=8,
            health_goals=health_goals if health_goals else None
        )
        
        # Get meal plan
        cuisine = self.vars['cuisine'].get()
        if cuisine == "All":
            cuisine = None
        
        # Generate enhanced meal plan with multiple foods per meal
        meal_plan = self.generate_enhanced_meal_plan(
            user_data, health_conditions, health_goals, cuisine, protein_target
        )
        
        # Display results
        self.display_results(foods, health_class, health_goals, meal_plan, user_data)
    
    def generate_enhanced_meal_plan(self, user_data, health_conditions, health_goals, cuisine, protein_target):
        """
        Generate meal plan with multiple foods per meal using SCIENTIFIC NUTRITION GUIDELINES:
        
        PROTEIN (Research-based):
        - Muscle Building: 1.6-2.2g per kg bodyweight (using 2.0g)
        - Weight Loss: 1.2-1.6g per kg (to preserve muscle in deficit)
        - General: 0.8g per kg (RDA minimum)
        
        CARBOHYDRATES:
        - Muscle Building: 4-7g per kg (for energy and glycogen)
        - Weight Loss: 2-3g per kg (reduced for calorie deficit)
        - General: 3-5g per kg
        
        FIBER (Daily targets):
        - Men: 38g/day, Women: 25g/day (using 30g average)
        - Weight loss: Higher fiber for satiety
        
        FAT:
        - 0.5-1.5g per kg bodyweight
        - Heart health: Focus on unsaturated fats
        
        SODIUM:
        - High BP: <1500mg/day
        - General: <2300mg/day
        
        GLYCEMIC INDEX:
        - Diabetes: Focus on Low GI (<55)
        - General: Prefer Low-Medium GI
        """
        df_original = pd.read_csv("pred_food.csv")
        df_original = df_original.drop_duplicates(subset=['Food Name'], keep='first')
        
        # Calculate SCIENTIFIC TARGETS based on goals
        weight = user_data['weight']
        calorie_target = user_data['calorie_target']
        
        # === PROTEIN CALCULATION (Science-based) ===
        if 'build_muscle' in health_goals:
            # Research: 1.6-2.2g/kg for muscle synthesis
            daily_protein = weight * 2.0  # Upper range for optimal gains
        elif 'lose_weight' in health_goals:
            # Research: Higher protein preserves muscle during deficit
            daily_protein = weight * 1.4
        else:
            daily_protein = weight * 0.8  # RDA minimum
        
        # === CARBOHYDRATE CALCULATION ===
        if 'build_muscle' in health_goals:
            daily_carbs = weight * 5  # 4-7g/kg for energy
        elif 'lose_weight' in health_goals:
            daily_carbs = weight * 2.5  # Lower for deficit
        else:
            daily_carbs = weight * 4
        
        # === FAT CALCULATION ===
        if 'heart_health' in health_goals:
            daily_fat = weight * 0.8  # Lower fat
        else:
            daily_fat = weight * 1.0
        
        # === FIBER TARGET ===
        daily_fiber = 30  # Average recommendation
        if 'lose_weight' in health_goals:
            daily_fiber = 35  # Higher for satiety
        
        # === SODIUM LIMIT ===
        sodium_limit = 2300  # mg/day
        if health_conditions.get('has_bp'):
            sodium_limit = 1500  # Stricter for BP
        
        # Store targets for display
        self.nutrition_targets = {
            'protein': daily_protein,
            'carbs': daily_carbs,
            'fat': daily_fat,
            'fiber': daily_fiber,
            'sodium': sodium_limit
        }
        
        # === APPLY HEALTH FILTERS (with fallback) ===
        df = df_original.copy()
        
        # Prefer but don't strictly filter for diabetes
        has_diabetes = health_conditions.get('has_diabetes') or user_data['blood_sugar'] > 126
        has_bp = health_conditions.get('has_bp') or user_data['blood_pressure_sys'] > 140
        
        # Score-based filtering instead of hard filter (FIXES THE EMPTY MEAL PLAN BUG)
        df['health_score'] = 100  # Base score
        
        if has_diabetes:
            # Prefer low GI foods but don't exclude others
            df.loc[df['Glycemic Index'] <= 55, 'health_score'] += 50
            df.loc[df['Glycemic Index'] > 70, 'health_score'] -= 30
            df.loc[df['Suitable for Diabetes'] == 1, 'health_score'] += 40
        
        if has_bp:
            # Prefer low sodium foods
            df.loc[df['Sodium Content'] <= 300, 'health_score'] += 50
            df.loc[df['Sodium Content'] > 500, 'health_score'] -= 30
            df.loc[df['Suitable for Blood Pressure'] == 1, 'health_score'] += 40
        
        if health_conditions.get('has_cholesterol'):
            # Prefer low fat, high fiber
            df.loc[df['Fat'] <= 10, 'health_score'] += 30
            df.loc[df['Fiber Content'] >= 3, 'health_score'] += 20
        
        # === MEAL DISTRIBUTION ===
        meal_distribution = {
            'Breakfast': {'cal_pct': 0.25, 'protein_pct': 0.25, 'items': 2, 'max_items': 4},
            'Snack': {'cal_pct': 0.10, 'protein_pct': 0.10, 'items': 1, 'max_items': 2},
            'Lunch': {'cal_pct': 0.35, 'protein_pct': 0.35, 'items': 3, 'max_items': 5},
            'Dinner': {'cal_pct': 0.30, 'protein_pct': 0.30, 'items': 2, 'max_items': 4}
        }
        
        # Adjust items based on goals
        if 'build_muscle' in health_goals:
            meal_distribution['Breakfast']['items'] = 3
            meal_distribution['Lunch']['items'] = 4
            meal_distribution['Dinner']['items'] = 3
            meal_distribution['Snack']['items'] = 2
        
        if 'lose_weight' in health_goals:
            # Smaller portions, more fiber
            meal_distribution['Breakfast']['items'] = 2
            meal_distribution['Snack']['items'] = 1
        
        # Cuisine keywords
        cuisine_keywords = {
            'Pakistani': ['biryani', 'nihari', 'haleem', 'karahi', 'korma', 'kebab', 'paratha', 
                         'naan', 'roti', 'dal', 'chana', 'aloo', 'palak', 'paneer', 'tikka',
                         'samosa', 'pakora', 'lassi', 'raita', 'pulao', 'keema', 'gosht',
                         'chicken', 'mutton', 'chapati', 'daal', 'curry', 'rice', 'egg'],
            'Indian': ['dal', 'curry', 'biryani', 'paneer', 'roti', 'dosa', 'idli', 'sambar',
                      'paratha', 'masala', 'tikka', 'tandoori', 'korma', 'palak', 'chana', 'rice'],
            'Mediterranean': ['hummus', 'falafel', 'salad', 'olive', 'greek', 'quinoa', 'salmon',
                             'chicken', 'vegetable', 'tomato', 'cucumber', 'yogurt', 'pita', 'fish'],
            'Western': ['chicken', 'beef', 'salad', 'steak', 'pasta', 'sandwich', 'grilled',
                       'baked', 'roasted', 'soup', 'omelette', 'eggs', 'bacon', 'fish'],
            'Asian': ['stir', 'noodle', 'soy', 'tofu', 'rice', 'miso', 'sushi', 'teriyaki', 'chicken']
        }
        
        # Meal type keywords
        meal_keywords = {
            'Breakfast': ['oats', 'cereal', 'egg', 'omelette', 'paratha', 'bread', 'milk',
                         'yogurt', 'banana', 'apple', 'smoothie', 'pancake', 'toast', 'idli',
                         'dosa', 'upma', 'poha', 'halwa', 'channay', 'cheese', 'chicken'],
            'Snack': ['fruit', 'nuts', 'almond', 'apple', 'banana', 'yogurt', 'salad',
                     'samosa', 'pakora', 'bar', 'smoothie', 'juice', 'cheese'],
            'Lunch': ['rice', 'biryani', 'curry', 'chicken', 'dal', 'roti', 'naan', 
                     'pulao', 'karahi', 'korma', 'fish', 'beef', 'mutton', 'sandwich', 'salad'],
            'Dinner': ['soup', 'salad', 'grilled', 'chicken', 'fish', 'dal', 'roti',
                      'vegetable', 'paneer', 'kebab', 'tikka', 'curry', 'rice']
        }
        
        # Ingredient exclusions
        exclusions = ['oil', 'butter', 'salt', 'sugar', 'flour', 'powder', 'sauce', 'syrup', 'vinegar']
        
        meal_plan = {}
        total_nutrition = {'Calories': 0, 'Protein': 0, 'Carbohydrates': 0, 'Fat': 0, 'Fiber': 0, 'Sodium': 0}
        used_foods = []
        
        for meal_type, targets in meal_distribution.items():
            cal_target = calorie_target * targets['cal_pct']
            protein_target_meal = daily_protein * targets['protein_pct']
            num_items = targets['items']
            max_items = targets['max_items']
            
            # Start with all foods
            meal_foods = df.copy()
            
            # Exclude pure ingredients
            for excl in exclusions:
                meal_foods = meal_foods[~meal_foods['Food Name'].str.lower().str.endswith(excl)]
            
            # Exclude already used
            meal_foods = meal_foods[~meal_foods['Food Name'].isin(used_foods)]
            
            # === SCORING SYSTEM ===
            meal_foods = meal_foods.copy()
            meal_foods['score'] = meal_foods['health_score'].copy()
            
            # Meal-appropriate bonus
            meal_kw_pattern = '|'.join(meal_keywords.get(meal_type, []))
            if meal_kw_pattern:
                meal_foods.loc[meal_foods['Food Name'].str.lower().str.contains(meal_kw_pattern, na=False), 'score'] += 30
            
            # Cuisine bonus
            if cuisine and cuisine in cuisine_keywords:
                cuisine_pattern = '|'.join(cuisine_keywords[cuisine])
                meal_foods.loc[meal_foods['Food Name'].str.lower().str.contains(cuisine_pattern, na=False), 'score'] += 25
            
            # === GOAL-SPECIFIC SCORING ===
            if 'build_muscle' in health_goals:
                # Prioritize HIGH PROTEIN foods
                meal_foods['score'] += meal_foods['Protein'] * 5
                meal_foods.loc[meal_foods['Protein'] >= 15, 'score'] += 50
                meal_foods.loc[meal_foods['Protein'] >= 20, 'score'] += 30
            
            if 'lose_weight' in health_goals:
                # Prioritize LOW CALORIE, HIGH FIBER
                meal_foods['score'] -= meal_foods['Calories'] * 0.15
                meal_foods['score'] += meal_foods['Fiber Content'] * 8
                meal_foods.loc[meal_foods['Calories'] <= 150, 'score'] += 40
            
            if 'boost_energy' in health_goals:
                # Complex carbs with moderate GI
                meal_foods.loc[(meal_foods['Carbohydrates'] >= 20) & (meal_foods['Glycemic Index'] <= 70), 'score'] += 30
            
            if 'heart_health' in health_goals:
                # Low sodium, high fiber
                meal_foods.loc[meal_foods['Sodium Content'] <= 200, 'score'] += 40
                meal_foods['score'] += meal_foods['Fiber Content'] * 5
            
            if 'blood_sugar' in health_goals or has_diabetes:
                # Low GI is critical
                meal_foods.loc[meal_foods['Glycemic Index'] <= 55, 'score'] += 60
                meal_foods.loc[meal_foods['Glycemic Index'] > 70, 'score'] -= 40
            
            if 'immunity' in health_goals:
                # Protein and fiber boost immunity
                meal_foods['score'] += meal_foods['Protein'] * 2
                meal_foods['score'] += meal_foods['Fiber Content'] * 3
            
            # Sort by score
            meal_foods = meal_foods.sort_values('score', ascending=False)
            
            # === SELECT FOODS TO MEET TARGETS ===
            selected_foods = []
            current_cal = 0
            current_protein = 0
            
            for _, food in meal_foods.iterrows():
                if len(selected_foods) >= max_items:
                    break
                if food['Food Name'] in used_foods:
                    continue
                
                # Add food
                selected_foods.append(food)
                used_foods.append(food['Food Name'])
                current_cal += food['Calories']
                current_protein += food['Protein']
                
                # Check if we've met minimum requirements
                if len(selected_foods) >= num_items:
                    # For muscle building, keep adding if protein is low
                    if 'build_muscle' in health_goals and current_protein < protein_target_meal * 0.9:
                        continue
                    # Otherwise stop if we have enough
                    if current_cal >= cal_target * 0.8:
                        break
            
            # === FALLBACK: If no foods selected, use any available ===
            if len(selected_foods) == 0:
                fallback_foods = df_original[~df_original['Food Name'].isin(used_foods)]
                if len(fallback_foods) > 0:
                    for _, food in fallback_foods.head(num_items).iterrows():
                        selected_foods.append(food)
                        used_foods.append(food['Food Name'])
            
            # Build meal entry
            meal_plan[meal_type] = []
            for food in selected_foods:
                meal_plan[meal_type].append({
                    'Food Name': food['Food Name'],
                    'Calories': food['Calories'],
                    'Protein': food['Protein'],
                    'Carbohydrates': food['Carbohydrates'],
                    'Fat': food['Fat'],
                    'Fiber': food.get('Fiber Content', 0),
                    'GI': food.get('Glycemic Index', 0),
                    'Sodium': food.get('Sodium Content', 0)
                })
                total_nutrition['Calories'] += food['Calories']
                total_nutrition['Protein'] += food['Protein']
                total_nutrition['Carbohydrates'] += food['Carbohydrates']
                total_nutrition['Fat'] += food['Fat']
                total_nutrition['Fiber'] += food.get('Fiber Content', 0)
                total_nutrition['Sodium'] += food.get('Sodium Content', 0)
        
        return {
            'meal_plan': meal_plan,
            'total_nutrition': total_nutrition,
            'target_calories': calorie_target,
            'target_protein': daily_protein,
            'target_carbs': daily_carbs,
            'target_fat': daily_fat,
            'target_fiber': daily_fiber,
            'sodium_limit': sodium_limit,
            'calorie_difference': calorie_target - total_nutrition['Calories']
        }
    
    def update_health_status(self, health_class):
        """Update the health status indicator"""
        health_info = [
            {"class": "Needs Improvement", "color": self.colors['danger'], "icon": "⚠️", "desc": "Focus on health"},
            {"class": "Average Health", "color": self.colors['warning'], "icon": "😐", "desc": "Room to improve"},
            {"class": "Good Health", "color": self.colors['success'], "icon": "✅", "desc": "Doing well"},
            {"class": "Excellent Health", "color": self.colors['accent_blue'], "icon": "🌟", "desc": "Outstanding"}
        ]
        
        info = health_info[health_class]
        
        self.health_status_frame.config(bg=info['color'])
        self.health_status_icon.config(text=info['icon'], bg=info['color'])
        self.health_status_label.config(text=f"Your Health Status: {info['class']}", bg=info['color'])
        self.health_status_desc.config(text=info['desc'], bg=info['color'])
    
    def display_results(self, foods, health_class, health_goals, meal_plan, user_data):
        """Display both recommendations and meal plan"""
        # Clear previous
        for widget in self.results_frame.winfo_children():
            widget.destroy()
        
        # === HEALTH STATUS AT TOP CENTER ===
        self.display_health_status_banner(health_class, health_goals)
        
        # === MEAL PLAN (no food recommendations section) ===
        if meal_plan:
            self.display_meal_plan(meal_plan, user_data)
        
        # Bind scroll to all new children after a short delay
        self.root.after(50, self.bind_results_scroll)
    
    def display_health_status_banner(self, health_class, health_goals):
        """Display health status prominently at top center"""
        health_info = [
            {"class": "Needs Improvement", "color": self.colors['danger'], "icon": "⚠️", "desc": "Focus on improving your health habits"},
            {"class": "Average Health", "color": self.colors['warning'], "icon": "😐", "desc": "You're doing okay, but there's room to improve"},
            {"class": "Good Health", "color": self.colors['success'], "icon": "✅", "desc": "Great job! Keep up the healthy lifestyle"},
            {"class": "Excellent Health", "color": self.colors['accent_blue'], "icon": "🌟", "desc": "Outstanding! You're in top shape"}
        ]
        
        info = health_info[health_class]
        
        # Banner frame
        banner_frame = tk.Frame(self.results_frame, bg=info['color'])
        banner_frame.pack(fill='x', padx=20, pady=(20, 10))
        
        # Center content
        center_frame = tk.Frame(banner_frame, bg=info['color'])
        center_frame.pack(pady=20)
        
        # Icon
        tk.Label(
            center_frame,
            text=info['icon'],
            font=('Segoe UI Emoji', 48),
            bg=info['color'],
            fg='white'
        ).pack()
        
        # Status text
        tk.Label(
            center_frame,
            text=f"Your Health Status: {info['class']}",
            font=('Segoe UI', 24, 'bold'),
            bg=info['color'],
            fg='white'
        ).pack(pady=(10, 5))
        
        # Description
        tk.Label(
            center_frame,
            text=info['desc'],
            font=('Segoe UI', 12),
            bg=info['color'],
            fg='white'
        ).pack()
        
        # Show selected goals if any
        if health_goals:
            goal_names = {
                'lose_weight': '🔥 Weight Loss',
                'build_muscle': '💪 Muscle Building',
                'boost_energy': '⚡ Energy Boost',
                'heart_health': '❤️ Heart Health',
                'blood_sugar': '🩸 Blood Sugar',
                'immunity': '🛡️ Immunity'
            }
            goals_text = "Goals: " + " • ".join([goal_names.get(k, k) for k in health_goals.keys()])
            tk.Label(
                center_frame,
                text=goals_text,
                font=('Segoe UI', 11, 'bold'),
                bg=info['color'],
                fg='white'
            ).pack(pady=(10, 0))
    
    def display_food_recommendations(self, foods, health_class, health_goals):
        """Display top food recommendations"""
        # Section header
        section_frame = tk.Frame(self.results_frame, bg=self.colors['bg_gradient_1'])
        section_frame.pack(fill='x', pady=10, padx=20)
        
        tk.Label(
            section_frame,
            text=f"🎯 Top {len(foods)} Recommended Foods For You",
            font=('Segoe UI', 18, 'bold'),
            bg=self.colors['bg_gradient_1'],
            fg=self.colors['accent_gold']
        ).pack(anchor='w')
        
        if health_goals:
            goal_names = {
                'lose_weight': '🔥 Weight Loss',
                'build_muscle': '💪 Muscle Building',
                'boost_energy': '⚡ Energy Boost',
                'heart_health': '❤️ Heart Health',
                'blood_sugar': '🩸 Blood Sugar Control',
                'immunity': '🛡️ Immunity'
            }
            goals_text = "Optimized for: " + ", ".join([goal_names.get(k, k) for k in health_goals.keys()])
            tk.Label(
                section_frame,
                text=goals_text,
                font=('Segoe UI', 10, 'bold'),
                bg=self.colors['bg_gradient_1'],
                fg=self.colors['accent_purple']
            ).pack(anchor='w', pady=(3, 0))
        
        # Food cards
        foods_list = foods.to_dict('records')
        
        for i in range(0, len(foods_list), 2):
            row_frame = tk.Frame(self.results_frame, bg=self.colors['bg_gradient_1'])
            row_frame.pack(fill='x', padx=20, pady=8)
            
            self.create_food_card(row_frame, foods_list[i])
            if i + 1 < len(foods_list):
                self.create_food_card(row_frame, foods_list[i + 1])
    
    def create_food_card(self, parent, food):
        """Create a food recommendation card"""
        emoji = random.choice(self.food_emojis)
        
        card = tk.Frame(parent, bg=self.colors['card_bg'])
        card.pack(side='left', fill='both', expand=True, padx=5, pady=5)
        
        inner = tk.Frame(card, bg=self.colors['card_bg'])
        inner.pack(fill='both', expand=True, padx=15, pady=15)
        
        # Header
        header = tk.Frame(inner, bg=self.colors['card_bg'])
        header.pack(fill='x', pady=(0, 10))
        
        tk.Label(
            header,
            text=emoji,
            font=('Segoe UI Emoji', 28),
            bg=self.colors['card_bg']
        ).pack(side='left', padx=(0, 10))
        
        name_frame = tk.Frame(header, bg=self.colors['card_bg'])
        name_frame.pack(side='left', fill='x', expand=True)
        
        tk.Label(
            name_frame,
            text=food['Food Name'],
            font=('Segoe UI', 12, 'bold'),
            bg=self.colors['card_bg'],
            fg=self.colors['text_primary']
        ).pack(anchor='w')
        
        tk.Label(
            name_frame,
            text=f"Health Score: {food['Health_Score']:.0f}",
            font=('Segoe UI', 9),
            bg=self.colors['card_bg'],
            fg=self.colors['accent_gold']
        ).pack(anchor='w')
        
        # Badges
        badges = tk.Frame(inner, bg=self.colors['card_bg'])
        badges.pack(fill='x', pady=(0, 8))
        
        gi = food['Glycemic Index']
        gi_color = self.colors['success'] if gi <= 55 else (self.colors['warning'] if gi <= 70 else self.colors['danger'])
        self.create_badge(badges, f"GI: {int(gi)}", gi_color)
        
        if food['Suitable for Diabetes'] == 1:
            self.create_badge(badges, "✓ Diabetes OK", self.colors['success'])
        if food['Suitable for Blood Pressure'] == 1:
            self.create_badge(badges, "✓ BP OK", self.colors['accent_blue'])
        
        # Nutrition
        nutrition = tk.Frame(inner, bg=self.colors['input_bg'])
        nutrition.pack(fill='x')
        
        nutrients = [
            ("🔥", f"{int(food['Calories'])} cal"),
            ("💪", f"{food['Protein']:.1f}g prot"),
            ("🌾", f"{food['Carbohydrates']:.1f}g carb"),
            ("🥑", f"{food['Fat']:.1f}g fat")
        ]
        
        for emoji, text in nutrients:
            tk.Label(
                nutrition,
                text=f"{emoji} {text}",
                font=('Segoe UI', 9),
                bg=self.colors['input_bg'],
                fg=self.colors['text_secondary']
            ).pack(side='left', padx=8, pady=8)
    
    def display_meal_plan(self, meal_plan_result, user_data):
        """Display the full day meal plan with multiple foods per meal"""
        # Separator
        separator = tk.Frame(self.results_frame, bg=self.colors['accent_purple'], height=2)
        separator.pack(fill='x', padx=40, pady=30)
        
        # Section header
        header_frame = tk.Frame(self.results_frame, bg=self.colors['bg_gradient_1'])
        header_frame.pack(fill='x', pady=10, padx=20)
        
        tk.Label(
            header_frame,
            text="🍽️ Your Full Day Meal Plan",
            font=('Segoe UI', 18, 'bold'),
            bg=self.colors['bg_gradient_1'],
            fg=self.colors['accent_gold']
        ).pack(anchor='w')
        
        cuisine = self.vars['cuisine'].get()
        target_protein = meal_plan_result.get('target_protein', user_data['weight'] * 0.8)
        target_carbs = meal_plan_result.get('target_carbs', user_data['weight'] * 4)
        target_fat = meal_plan_result.get('target_fat', user_data['weight'] * 1)
        target_fiber = meal_plan_result.get('target_fiber', 30)
        sodium_limit = meal_plan_result.get('sodium_limit', 2300)
        
        # Show cuisine and basic targets
        tk.Label(
            header_frame,
            text=f"🍛 Cuisine: {cuisine} | 🔥 Calories: {user_data['calorie_target']} kcal/day",
            font=('Segoe UI', 10),
            bg=self.colors['bg_gradient_1'],
            fg=self.colors['text_secondary']
        ).pack(anchor='w', pady=(3, 0))
        
        # Scientific targets box
        targets_frame = tk.Frame(header_frame, bg=self.colors['card_bg'])
        targets_frame.pack(fill='x', pady=10)
        
        tk.Label(
            targets_frame,
            text="📊 Scientific Daily Targets (Based on Your Goals & Weight)",
            font=('Segoe UI', 11, 'bold'),
            bg=self.colors['card_bg'],
            fg=self.colors['accent_gold']
        ).pack(anchor='w', padx=10, pady=(8, 5))
        
        # Show goal-specific formula
        if self.vars['build_muscle'].get():
            formula_text = f"💪 MUSCLE BUILDING: {target_protein:.0f}g protein (2.0g × {user_data['weight']:.0f}kg = optimal muscle synthesis)"
            formula_color = self.colors['success']
        elif self.vars['lose_weight'].get():
            formula_text = f"🔥 WEIGHT LOSS: {target_protein:.0f}g protein (1.4g × {user_data['weight']:.0f}kg = preserve muscle in deficit)"
            formula_color = self.colors['warning']
        else:
            formula_text = f"✅ MAINTENANCE: {target_protein:.0f}g protein (0.8g × {user_data['weight']:.0f}kg = RDA minimum)"
            formula_color = self.colors['text_secondary']
        
        tk.Label(
            targets_frame,
            text=formula_text,
            font=('Segoe UI', 9, 'bold'),
            bg=self.colors['card_bg'],
            fg=formula_color
        ).pack(anchor='w', padx=10, pady=2)
        
        # All macro targets
        targets_text = f"🌾 Carbs: {target_carbs:.0f}g | 🥑 Fat: {target_fat:.0f}g | 🌿 Fiber: {target_fiber:.0f}g | 🧂 Sodium: <{sodium_limit}mg"
        tk.Label(
            targets_frame,
            text=targets_text,
            font=('Segoe UI', 9),
            bg=self.colors['card_bg'],
            fg=self.colors['text_secondary']
        ).pack(anchor='w', padx=10, pady=(2, 8))
        
        # Extract meal plan dict from result
        meal_plan = meal_plan_result.get('meal_plan', {})
        total_nutrition = meal_plan_result.get('total_nutrition', {})
        
        # Meal colors and emojis
        meal_colors = {
            'Breakfast': self.colors['meal_breakfast'],
            'Snack': self.colors['meal_snack'],
            'Lunch': self.colors['meal_lunch'],
            'Dinner': self.colors['meal_dinner']
        }
        
        meal_emojis = {
            'Breakfast': '🌅',
            'Snack': '🍎',
            'Lunch': '☀️',
            'Dinner': '🌙'
        }
        
        for meal_type in ['Breakfast', 'Snack', 'Lunch', 'Dinner']:
            if meal_type in meal_plan:
                foods_list = meal_plan[meal_type]
                
                # Calculate meal totals
                meal_cals = sum(f.get('Calories', 0) for f in foods_list)
                meal_protein = sum(f.get('Protein', 0) for f in foods_list)
                meal_carbs = sum(f.get('Carbohydrates', 0) for f in foods_list)
                meal_fat = sum(f.get('Fat', 0) for f in foods_list)
                
                # Meal card
                meal_card = tk.Frame(self.results_frame, bg=self.colors['card_bg'])
                meal_card.pack(fill='x', padx=20, pady=8)
                
                # Meal header
                meal_header = tk.Frame(meal_card, bg=meal_colors[meal_type])
                meal_header.pack(fill='x')
                
                tk.Label(
                    meal_header,
                    text=f"{meal_emojis[meal_type]} {meal_type} ({len(foods_list)} items)",
                    font=('Segoe UI', 14, 'bold'),
                    bg=meal_colors[meal_type],
                    fg='white'
                ).pack(side='left', padx=15, pady=10)
                
                tk.Label(
                    meal_header,
                    text=f"🔥 {int(meal_cals)} kcal | 💪 {meal_protein:.1f}g protein",
                    font=('Segoe UI', 10, 'bold'),
                    bg=meal_colors[meal_type],
                    fg='white'
                ).pack(side='right', padx=15)
                
                # Food items list
                foods_frame = tk.Frame(meal_card, bg=self.colors['card_bg'])
                foods_frame.pack(fill='x', padx=15, pady=10)
                
                for food in foods_list:
                    food_item = tk.Frame(foods_frame, bg=self.colors['input_bg'])
                    food_item.pack(fill='x', pady=3)
                    
                    # Food name
                    tk.Label(
                        food_item,
                        text=f"• {food.get('Food Name', 'N/A')}",
                        font=('Segoe UI', 11, 'bold'),
                        bg=self.colors['input_bg'],
                        fg=self.colors['text_primary']
                    ).pack(side='left', padx=10, pady=6)
                    
                    # Macros inline
                    macros_text = f"{int(food.get('Calories', 0))} cal | {food.get('Protein', 0):.1f}g prot | {food.get('Carbohydrates', 0):.1f}g carb"
                    tk.Label(
                        food_item,
                        text=macros_text,
                        font=('Segoe UI', 9),
                        bg=self.colors['input_bg'],
                        fg=self.colors['text_muted']
                    ).pack(side='right', padx=10)
                
                # Meal summary
                summary_bar = tk.Frame(foods_frame, bg=self.colors['card_hover'])
                summary_bar.pack(fill='x', pady=(8, 0))
                
                tk.Label(
                    summary_bar,
                    text=f"📊 Meal Total: {int(meal_cals)} kcal | 💪 {meal_protein:.1f}g | 🌾 {meal_carbs:.1f}g | 🥑 {meal_fat:.1f}g",
                    font=('Segoe UI', 9, 'bold'),
                    bg=self.colors['card_hover'],
                    fg=self.colors['text_secondary']
                ).pack(pady=6)
        
        # Daily Total Summary
        summary_frame = tk.Frame(self.results_frame, bg=self.colors['accent_purple'])
        summary_frame.pack(fill='x', padx=20, pady=15)
        
        total_cals = total_nutrition.get('Calories', 0)
        total_protein = total_nutrition.get('Protein', 0)
        total_carbs = total_nutrition.get('Carbohydrates', 0)
        total_fat = total_nutrition.get('Fat', 0)
        total_fiber = total_nutrition.get('Fiber', 0)
        total_sodium = total_nutrition.get('Sodium', 0)
        
        tk.Label(
            summary_frame,
            text=f"📊 DAILY NUTRITION SUMMARY",
            font=('Segoe UI', 14, 'bold'),
            bg=self.colors['accent_purple'],
            fg='white'
        ).pack(pady=(10, 5))
        
        tk.Label(
            summary_frame,
            text=f"🔥 {int(total_cals)} kcal | 💪 {total_protein:.1f}g protein | 🌾 {total_carbs:.1f}g carbs | 🥑 {total_fat:.1f}g fat | 🌿 {total_fiber:.1f}g fiber",
            font=('Segoe UI', 11, 'bold'),
            bg=self.colors['accent_purple'],
            fg='white'
        ).pack(pady=3)
        
        # === TARGET COMPARISON with status indicators ===
        comparison_frame = tk.Frame(summary_frame, bg=self.colors['card_bg'])
        comparison_frame.pack(fill='x', padx=10, pady=10)
        
        tk.Label(
            comparison_frame,
            text="📈 Target vs Actual",
            font=('Segoe UI', 11, 'bold'),
            bg=self.colors['card_bg'],
            fg=self.colors['accent_gold']
        ).pack(pady=(8, 5))
        
        # Calculate status for each macro
        def get_status(actual, target, allow_over=False):
            pct = (actual / target * 100) if target > 0 else 0
            if allow_over:
                return "✅" if pct >= 90 else ("⚠️" if pct >= 70 else "🔴")
            else:
                return "✅" if 80 <= pct <= 120 else ("⚠️" if 60 <= pct <= 140 else "🔴")
        
        cal_status = get_status(total_cals, user_data['calorie_target'])
        prot_status = get_status(total_protein, target_protein, allow_over=True)
        carb_status = get_status(total_carbs, target_carbs)
        fat_status = get_status(total_fat, target_fat)
        fiber_status = get_status(total_fiber, target_fiber, allow_over=True)
        sodium_status = "✅" if total_sodium <= sodium_limit else "🔴"
        
        # Row 1: Calories and Protein (most important)
        row1 = tk.Frame(comparison_frame, bg=self.colors['card_bg'])
        row1.pack(fill='x', padx=10, pady=2)
        
        tk.Label(row1, text=f"{cal_status} Calories: {int(total_cals)}/{user_data['calorie_target']} kcal",
                font=('Segoe UI', 10), bg=self.colors['card_bg'], fg=self.colors['text_primary']).pack(side='left', padx=10)
        tk.Label(row1, text=f"{prot_status} Protein: {total_protein:.0f}/{target_protein:.0f}g",
                font=('Segoe UI', 10, 'bold'), bg=self.colors['card_bg'], fg=self.colors['success'] if prot_status == "✅" else self.colors['warning']).pack(side='left', padx=10)
        
        # Row 2: Other macros
        row2 = tk.Frame(comparison_frame, bg=self.colors['card_bg'])
        row2.pack(fill='x', padx=10, pady=2)
        
        tk.Label(row2, text=f"{carb_status} Carbs: {total_carbs:.0f}/{target_carbs:.0f}g",
                font=('Segoe UI', 9), bg=self.colors['card_bg'], fg=self.colors['text_secondary']).pack(side='left', padx=10)
        tk.Label(row2, text=f"{fat_status} Fat: {total_fat:.0f}/{target_fat:.0f}g",
                font=('Segoe UI', 9), bg=self.colors['card_bg'], fg=self.colors['text_secondary']).pack(side='left', padx=10)
        tk.Label(row2, text=f"{fiber_status} Fiber: {total_fiber:.0f}/{target_fiber:.0f}g",
                font=('Segoe UI', 9), bg=self.colors['card_bg'], fg=self.colors['text_secondary']).pack(side='left', padx=10)
        tk.Label(row2, text=f"{sodium_status} Sodium: {int(total_sodium)}/{sodium_limit}mg",
                font=('Segoe UI', 9), bg=self.colors['card_bg'], fg=self.colors['text_secondary']).pack(side='left', padx=10)
        
        # Overall assessment
        checks_passed = [cal_status, prot_status, carb_status, fat_status, fiber_status, sodium_status].count("✅")
        if checks_passed >= 5:
            overall = "🌟 EXCELLENT - Meeting most nutritional targets!"
            overall_color = self.colors['success']
        elif checks_passed >= 3:
            overall = "✅ GOOD - Room for improvement in some areas"
            overall_color = self.colors['accent_blue']
        else:
            overall = "⚠️ NEEDS ATTENTION - Consider adjusting your meal plan"
            overall_color = self.colors['warning']
        
        tk.Label(
            comparison_frame,
            text=overall,
            font=('Segoe UI', 10, 'bold'),
            bg=self.colors['card_bg'],
            fg=overall_color
        ).pack(pady=(8, 10))
    
    def create_badge(self, parent, text, color):
        """Create a colored badge"""
        tk.Label(
            parent,
            text=text,
            font=('Segoe UI', 8, 'bold'),
            bg=color,
            fg='white',
            padx=8,
            pady=3
        ).pack(side='left', padx=(0, 5))


if __name__ == "__main__":
    root = tk.Tk()
    app = SmartDietCompleteApp(root)
    root.mainloop()
