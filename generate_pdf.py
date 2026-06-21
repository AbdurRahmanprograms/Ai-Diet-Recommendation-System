
from fpdf import FPDF
import os

class PDF(FPDF):
    def header(self):
        self.set_font('Arial', 'B', 15)
        self.cell(0, 10, 'Smart Diet Recommendation System - Technical Documentation', 0, 1, 'C')
        self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, 'Page ' + str(self.page_no()) + '/{nb}', 0, 0, 'C')

    def chapter_title(self, title):
        self.set_font('Arial', 'B', 12)
        self.set_fill_color(200, 220, 255)
        self.cell(0, 6, title, 0, 1, 'L', 1)
        self.ln(4)

    def chapter_body(self, body):
        self.set_font('Arial', '', 11)
        self.multi_cell(0, 5, body)
        self.ln()

    def bullet_point(self, text):
        self.set_font('Arial', '', 11)
        self.cell(5)
        self.cell(5, 5, '-', 0, 0)
        self.multi_cell(0, 5, text)
        self.ln(2)

pdf = PDF()
pdf.alias_nb_pages()
pdf.add_page()

# Introduction
pdf.chapter_title('1. Introduction')
pdf.chapter_body(
    "The Smart Diet Recommendation System is a machine learning project designed to predict health-based diet recommendations "
    "using patient health data. The system analyzes various health metrics, lifestyle habits, and dietary intake to classify "
    "patients into different health categories and provide personalized meal plans."
)

# Data Processing & Feature Engineering
pdf.chapter_title('2. Data Processing & Feature Engineering')
pdf.chapter_body(
    "The raw data from 'Personalized_Diet_Recommendations.csv' undergoes several processing steps to create meaningful features "
    "for the machine learning models."
)

pdf.set_font('Arial', 'B', 11)
pdf.cell(0, 6, '2.1 Data Cleaning', 0, 1)
pdf.set_font('Arial', '', 11)
pdf.bullet_point("Missing numeric values are filled with the mean.")
pdf.bullet_point("Missing categorical values are filled with the mode.")
pdf.ln()

pdf.set_font('Arial', 'B', 11)
pdf.cell(0, 6, '2.2 Feature Engineering', 0, 1)
pdf.set_font('Arial', '', 11)
pdf.chapter_body("The following new features are calculated from the raw data:")

pdf.bullet_point("Calculated_BMI: Weight(kg) / (Height(m)^2)")
pdf.bullet_point("BP_Difference: Systolic BP - Diastolic BP")
pdf.bullet_point("High_BP: Binary flag (1 if Systolic > 130 or Diastolic > 80, else 0)")
pdf.bullet_point("Diet Adherence Ratios: Ratios of actual intake to recommended intake for Calories, Protein, Carbs, and Fats.")
pdf.bullet_point("Activity_Score: Daily_Steps * Exercise_Frequency")
pdf.bullet_point("Diet_Adherence: Average of the 4 diet adherence ratios (Calorie, Protein, Carb, Fat).")

# Target Variable Generation
pdf.chapter_title('3. Target Variable Generation')
pdf.chapter_body(
    "The target variable 'Smart_Diet' is not present in the raw data but is derived using a weighted health score formula. "
    "This score represents the overall health status of a patient."
)

pdf.set_font('Arial', 'B', 11)
pdf.cell(0, 6, '3.1 Health Score Formula', 0, 1)
pdf.set_font('Arial', '', 11)
pdf.chapter_body("The Health Score is a composite metric calculated as follows:")
pdf.bullet_point("Diet Adherence (Weighted x2): Measures how well the patient follows dietary recommendations.")
pdf.bullet_point("BMI Score: Penalizes deviation from the optimal BMI of 22.")
pdf.bullet_point("Activity Score: Normalized score based on steps and exercise.")
pdf.bullet_point("Blood Sugar Score: Penalizes high blood sugar levels.")

pdf.set_font('Arial', 'B', 11)
pdf.cell(0, 6, '3.2 Classification Classes', 0, 1)
pdf.set_font('Arial', '', 11)
pdf.chapter_body("The calculated Health Score is divided into 4 quartiles to create the 'Smart_Diet' classes:")
pdf.bullet_point("Class 0: Poor Health")
pdf.bullet_point("Class 1: Fair Health")
pdf.bullet_point("Class 2: Good Health")
pdf.bullet_point("Class 3: Excellent Health")

# Machine Learning Models
pdf.chapter_title('4. Machine Learning Models')
pdf.chapter_body(
    "Three different machine learning models were trained to predict the 'Smart_Diet' class based on the engineered features."
)

pdf.set_font('Arial', 'B', 11)
pdf.cell(0, 6, '4.1 Logistic Regression', 0, 1)
pdf.set_font('Arial', '', 11)
pdf.chapter_body(
    "A linear model used as a baseline. It performed the best with an accuracy of ~83.90%. "
    "It is simple, interpretable, and effective for this classification task."
)

pdf.set_font('Arial', 'B', 11)
pdf.cell(0, 6, '4.2 Random Forest', 0, 1)
pdf.set_font('Arial', '', 11)
pdf.chapter_body(
    "An ensemble learning method that constructs multiple decision trees. It achieved an accuracy of ~81.40%. "
    "It is robust against overfitting and handles non-linear relationships well."
)

pdf.set_font('Arial', 'B', 11)
pdf.cell(0, 6, '4.3 XGBoost', 0, 1)
pdf.set_font('Arial', '', 11)
pdf.chapter_body(
    "A gradient boosting framework known for its speed and performance. It achieved an accuracy of ~82%. "
    "It builds trees sequentially to correct the errors of previous trees."
)

# Meal Classifier
pdf.chapter_title('5. Meal Classifier System')
pdf.chapter_body(
    "A separate module 'meal_classifier.py' is responsible for classifying food items into meal types (Breakfast, Lunch, Dinner, Snack)."
)
pdf.bullet_point("Approach: Uses a combination of Rule-Based Classification (keywords) and Machine Learning.")
pdf.bullet_point("Features: Food Name, Calories, Carbs, Protein, Fat.")
pdf.bullet_point("Goal: To organize food items for generating personalized meal plans.")

# Conclusion
pdf.chapter_title('6. Conclusion')
pdf.chapter_body(
    "The Smart Diet Recommendation System successfully leverages machine learning to assess patient health and provide "
    "dietary insights. The feature engineering process captures key health indicators, and the trained models demonstrate "
    "good predictive performance."
)

output_path = "Smart_Diet_Technical_Documentation.pdf"
pdf.output(output_path)
print(f"PDF generated successfully: {output_path}")
