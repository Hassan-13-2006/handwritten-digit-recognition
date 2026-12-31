import numpy as np

data = np.load("dataset/mnist.npz")

X = data["X"]
y = data["y"]

print("IMAGE INFORMATION")
print("-----------------")

print("Total images:", X.shape[0])
print("Pixels per image:", X.shape[1])
print("Image dimensions: 28 x 28")
print("Minimum pixel value:", X.min())
print("Maximum pixel value:", X.max())

print("\nFIRST IMAGE")
print("-----------")

print("Actual digit:", y[0])
print("Pixel values:")
print(X[0].reshape(28, 28))