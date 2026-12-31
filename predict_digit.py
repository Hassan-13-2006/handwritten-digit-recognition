
import numpy as np
import joblib
import matplotlib.pyplot as plt

# Load trained Random Forest model
model = joblib.load(
    "models/random_forest_digit_model.pkl"
)

# Load MNIST dataset
data = np.load("dataset/mnist.npz")

X_test = data["X"][60000:]
y_test = data["y"][60000:]

# Select 10 sample images
images = X_test[:10]
actual_labels = y_test[:10]

# Predict digits
predictions = model.predict(
    images.astype(np.float32) / 255.0
)

# Display predictions
plt.figure(figsize=(12, 5))

for i in range(10):
    plt.subplot(2, 5, i + 1)

    plt.imshow(
        images[i].reshape(28, 28),
        cmap="gray"
    )

    plt.title(
        f"Actual: {actual_labels[i]}\nPredicted: {predictions[i]}"
    )

    plt.axis("off")

plt.tight_layout()
plt.show()

print("Individual digit predictions completed!")
