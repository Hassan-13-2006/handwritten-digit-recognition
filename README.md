# Handwritten Digit Recognition

A Machine Learning project that recognizes handwritten digits (0–9) using the MNIST dataset. The project compares Logistic Regression and Random Forest models and provides an interactive Streamlit web application where users can upload handwritten digit images and get predictions.

## Live Demo

Try the application here:

https://handwritten-digit-recognition-tkj39gvmoq9jo3f9mtxmzb.streamlit.app/

## Screenshots

### Homepage
![Homepage](screenshots/homepage.png)

### Image Upload and Preprocessing
![Image Processing](screenshots/prediction.png)

### Prediction Results
![Prediction Results](screenshots/results.png)

## Project Overview

- **Dataset:** MNIST
- **Total images:** 70,000
- **Training images:** 60,000
- **Testing images:** 10,000
- **Image size:** 28 × 28 pixels
- **Classes:** Digits 0–9

## Machine Learning Models

Two machine learning algorithms were trained and evaluated:

| Model | Accuracy |
|---|---:|
| Logistic Regression | 92.13% |
| Random Forest | 96.68% |

**Best Model:** Random Forest

## Features

- Upload an image of a handwritten digit.
- Preprocess the uploaded image.
- Predict the handwritten digit.
- Display prediction confidence.
- Show the top 3 predictions.
- Compare two machine learning models.

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- Streamlit
- Pillow
- Matplotlib
- Joblib

## Project Structure

```text
handwritten-digit-recognition/
│
├── dataset/
│   └── mnist.npz
│
├── models/
│   ├── digit_recognition_model.pkl
│   └── random_forest_digit_model.pkl
│
├── app.py
├── train_model.py
├── compare_models.py
├── explore_data.py
├── predict_digit.py
├── requirements.txt
└── .gitignore
```

## How to Run the Project

1. Clone the repository:

```bash
git clone https://github.com/Hassan-13-2006/handwritten-digit-recognition.git
```

2. Open the project folder:

```bash
cd handwritten-digit-recognition
```

3. Create a virtual environment:

```bash
python -m venv venv
```

4. Activate the environment on Windows:

```bash
venv\Scripts\activate
```

5. Install dependencies:

```bash
pip install -r requirements.txt
```

6. Run the Streamlit application:

```bash
streamlit run app.py
```

## Model Evaluation

The Random Forest model achieved 96.68% accuracy on the MNIST test dataset containing 10,000 images.

Real-world handwritten image predictions may vary depending on handwriting style, image quality and preprocessing.

## Author

**Khan Mohd Hassan Mohd Saeed**

GitHub: [Hassan-13-2006](https://github.com/Hassan-13-2006)