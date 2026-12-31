
import numpy as np
import joblib
import os

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
data = np.load("dataset/mnist.npz")

X = data["X"]
y = data["y"]

# Split training and testing data
X_train = (X[:60000] / 255.0).astype(np.float32)
y_train = y[:60000]

X_test = (X[60000:] / 255.0).astype(np.float32)
y_test = y[60000:]

# Create Random Forest model
print("Creating Random Forest model...")

model = RandomForestClassifier(
    n_estimators=50,
    random_state=42,
    n_jobs=-1
)

# Train model
print("Training started...")

model.fit(X_train, y_train)

print("Training completed!")

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\nRANDOM FOREST MODEL EVALUATION")
print("------------------------------")
print("Accuracy:", accuracy * 100, "%")

print("\nCLASSIFICATION REPORT")
print(classification_report(y_test, y_pred))

# Save model
os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/random_forest_digit_model.pkl"
)

print("\nRandom Forest model saved successfully!")
