from flask import Flask, request, render_template
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("student_model.pkl")

@app.route('/')
def home():
    return "Student Performance Predictor Running!"

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    values = np.array([[data['study_hours'], data['attendance'], data['sleep_hours'], data['previous_score']]])
    prediction = model.predict(values)
    return {"predicted_score": float(prediction[0])}

if __name__ == "__main__":
    app.run(debug=True)