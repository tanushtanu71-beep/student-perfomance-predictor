import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# -------------------------------
# STEP 1: CREATE DATASET (1000 Students)
# -------------------------------
np.random.seed(42)

data_size = 1000

data = pd.DataFrame({
    "study_hours": np.random.uniform(1, 10, data_size),
    "attendance": np.random.uniform(50, 100, data_size),
    "sleep_hours": np.random.uniform(4, 9, data_size),
    "previous_score": np.random.uniform(40, 95, data_size)
})

# Target variable (score)
data["final_score"] = (
    0.4 * data["study_hours"] * 10 +
    0.3 * data["attendance"] +
    0.2 * data["previous_score"] +
    0.1 * data["sleep_hours"] * 10 +
    np.random.normal(0, 5, data_size)
)

# -------------------------------
# STEP 2: DATA VISUALIZATION
# -------------------------------

# Scatter Plot
plt.scatter(data["study_hours"], data["final_score"])
plt.xlabel("Study Hours")
plt.ylabel("Final Score")
plt.title("Study Hours vs Score")
plt.show()

# Histogram
plt.hist(data["final_score"], bins=20)
plt.title("Distribution of Scores")
plt.xlabel("Score")
plt.ylabel("Frequency")
plt.show()

# Boxplot
plt.boxplot(data["final_score"])
plt.title("Boxplot of Scores")
plt.show()

# Bar Graph (Average score by study hours range)
data["study_range"] = pd.cut(data["study_hours"], bins=5)
grouped = data.groupby("study_range")["final_score"].mean()

grouped.plot(kind='bar')
plt.title("Average Score by Study Hours Range")
plt.xlabel("Study Range")
plt.ylabel("Average Score")
plt.show()

# -------------------------------
# STEP 3: MODEL TRAINING
# -------------------------------

X = data[["study_hours", "attendance", "sleep_hours", "previous_score"]]
y = data["final_score"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LinearRegression()
model.fit(X_train, y_train)

# -------------------------------
# STEP 4: MODEL EVALUATION
# -------------------------------

y_pred = model.predict(X_test)
print("Model Accuracy (R2 Score):", r2_score(y_test, y_pred))

# -------------------------------
# STEP 5: PREDICTION SYSTEM
# -------------------------------

print("\n--- Student Score Prediction ---")
study_hours = float(input("Enter study hours: "))
attendance = float(input("Enter attendance (%): "))
sleep_hours = float(input("Enter sleep hours: "))
previous_score = float(input("Enter previous score: "))

prediction = model.predict([[study_hours, attendance, sleep_hours, previous_score]])

print(f"Predicted Final Score: {prediction[0]:.2f}")

import joblib
joblib.dump(model,"student_model.pkl")
print("Model saved successfully!")