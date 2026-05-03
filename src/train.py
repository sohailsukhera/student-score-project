import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load data
df = pd.read_csv(r'C:\Users\Dell\OneDrive\Desktop\student-score-project\data\student_data.csv')

# Features and target
X = df[['study_hours', 'attendance', 'sleep_hours']]
y = df['score']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Test prediction
y_pred = model.predict(X_test)

print("Predictions:", y_pred)
print("Actual:", y_test.values)

# Custom prediction
sample = [[6, 85, 8]]
predicted_score = model.predict(sample)

print("Predicted Score for sample:", predicted_score[0])