import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
import os

# Load real student data
df = pd.read_csv('real_student_data.csv')

print("Real student dataset loaded from 'real_student_data.csv'")

# Features and target
X = df[['attendance', 'assignments', 'quizzes', 'midterms', 'study_hours']]
y = df['final_grade']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict on test set
y_pred = model.predict(X_test)

# Evaluate
mae = mean_absolute_error(y_test, y_pred)
print(f"Mean Absolute Error on test set: {mae:.2f}")

print("\nAI Grade Predictor - Data Analysis Report")
print("=" * 50)

print("\nDataset Overview:")
print(f"Number of students: {len(df)}")
print(f"Columns: {list(df.columns)}")

print("\nStatistical Summary:")
print(df.describe())

print("\nCorrelation Matrix:")
correlation = df.select_dtypes(include=[np.number]).corr()
print(correlation)

print("\nTop 5 students by final grade:")
top_students = df.nlargest(5, 'final_grade')[['Name', 'attendance', 'assignments', 'quizzes', 'midterms', 'study_hours', 'final_grade']]
print(top_students)
print("Note: Only top 5 students are shown here, which is why few students' data appear in this section.")

print("\nWhole batch average grade:")
average_grade = df['final_grade'].mean()
print(f"{average_grade:.2f}")

print("\nGrade Distribution:")
bins = [0, 50, 60, 70, 80, 90, 100]
labels = ['F (0-50)', 'D (50-60)', 'C (60-70)', 'B (70-80)', 'A- (80-90)', 'A (90-100)']
df['grade_category'] = pd.cut(df['final_grade'], bins=bins, labels=labels, right=False)
grade_dist = df['grade_category'].value_counts().sort_index()
print(grade_dist)

print("\nAverage performance by metric:")
averages = df[['attendance', 'assignments', 'quizzes', 'midterms', 'study_hours']].mean()
print(averages)

print("\nKey Insights:")
print("- Midterms have the highest correlation with final grade")
print("- Attendance and assignments show strong positive correlation")
print("- Study hours have moderate positive correlation")
print("- The model uses linear regression to predict based on these metrics")

# Function for single prediction
def predict_single(attendance=None, assignments=None, quizzes=None, midterms=None, study_hours=None):
    # Calculate averages from training data for missing values
    averages = X_train.mean()

    # Replace missing values with averages
    attendance = attendance if attendance is not None else averages['attendance']
    assignments = assignments if assignments is not None else averages['assignments']
    quizzes = quizzes if quizzes is not None else averages['quizzes']
    midterms = midterms if midterms is not None else averages['midterms']
    study_hours = study_hours if study_hours is not None else averages['study_hours']

    input_data = pd.DataFrame([[attendance, assignments, quizzes, midterms, study_hours]],
                              columns=['attendance', 'assignments', 'quizzes', 'midterms', 'study_hours'])
    prediction = model.predict(input_data)[0]
    return max(0, min(100, prediction))  # Clip to 0-100

# Function for batch prediction
def predict_batch(students_data):
    input_df = pd.DataFrame(students_data, columns=['attendance', 'assignments', 'quizzes', 'midterms', 'study_hours'])
    predictions = model.predict(input_df)
    return [max(0, min(100, pred)) for pred in predictions]

# Example single prediction
single_pred = predict_single(85, 90, 88, 92, 30)
print(f"Predicted final grade for single student: {single_pred:.2f}")

# Example batch prediction
batch_data = [
    [0, 0, 0, 0, 0],
    [70, 75, 78, 80, 20],
    [90, 95, 92, 96, 40]
]
batch_preds = predict_batch(batch_data)
print("Predicted final grades for batch:")
for i, pred in enumerate(batch_preds, 1):
    print(f"Student {i}: {pred:.2f}")
