
import numpy as np
import joblib

from sklearn.metrics import accuracy_score

# Load dataset
data = np.load("dataset/mnist.npz")

X_test = (data["X"][60000:] / 255.0).astype(np.float32)
y_test = data["y"][60000:]

# Load both trained models
logistic_model = joblib.load(
    "models/digit_recognition_model.pkl"
)

random_forest_model = joblib.load(
    "models/random_forest_digit_model.pkl"
)

# Predictions
logistic_predictions = logistic_model.predict(X_test)
rf_predictions = random_forest_model.predict(X_test)

# Calculate accuracy
logistic_accuracy = accuracy_score(
    y_test, logistic_predictions
)

rf_accuracy = accuracy_score(
    y_test, rf_predictions
)

print("MODEL COMPARISON")
print("----------------")

print(f"Logistic Regression: {logistic_accuracy * 100:.2f}%")
print(f"Random Forest: {rf_accuracy * 100:.2f}%")

if rf_accuracy > logistic_accuracy:
    print("\nBest Model: Random Forest")
else:
    print("\nBest Model: Logistic Regression")
