
import streamlit as st
import numpy as np
import joblib

from PIL import Image, ImageOps
from PIL import ImageChops

# Page configuration
st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="🔢",
    layout="centered"
)

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load(
        "models/random_forest_digit_model.pkl"
    )

model = load_model()

# Image preprocessing function


def preprocess_image(image):

    # Convert to grayscale
    image = image.convert("L")
    img_array = np.array(image)

    # Estimate background brightness
    border = np.concatenate([
        img_array[0, :],
        img_array[-1, :],
        img_array[:, 0],
        img_array[:, -1]
    ])

    background = np.median(border)

    # Detect dark ink on light paper
    if background > 127:
        mask = img_array < (background - 35)
    else:
        mask = img_array > (background + 35)

    # Convert digit to white pixels
    digit = Image.fromarray(
        (mask * 255).astype(np.uint8)
    )

    bbox = digit.getbbox()

    if bbox is None:
        return None

    digit = digit.crop(bbox)

    # Resize while maintaining proportions
    digit.thumbnail(
        (20, 20),
        Image.Resampling.LANCZOS
    )

    # Place digit on 28 x 28 canvas
    canvas = Image.new("L", (28, 28), 0)

    x = (28 - digit.width) // 2
    y = (28 - digit.height) // 2

    canvas.paste(digit, (x, y))

    # Calculate centre of mass
    pixels = np.array(canvas, dtype=np.float32)

    total = pixels.sum()

    if total == 0:
        return None

    rows, cols = np.indices(pixels.shape)

    center_x = (cols * pixels).sum() / total
    center_y = (rows * pixels).sum() / total

    # Shift digit towards the centre
    shift_x = int(round(13.5 - center_x))
    shift_y = int(round(13.5 - center_y))

    final_image = Image.new("L", (28, 28), 0)

    final_image.paste(
        canvas,
        (shift_x, shift_y)
    )

    return final_image

# Application interface
st.title("🔢 Handwritten Digit Recognition")

st.write(
    "Upload an image of a handwritten digit "
    "and let Machine Learning recognise it."
)

st.divider()

st.subheader("Upload Your Handwritten Digit")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Uploaded Digit",
        width=250
    )

    processed_image = preprocess_image(image)

    if processed_image is None:
        st.error("No digit detected. Try another image.")

    else:
        st.subheader("Processed Image")

        st.image(
            processed_image,
            width=200
        )

        # Convert image into model input
        image_array = np.array(
            processed_image
        ).reshape(1, 784)

        image_array = image_array.astype(
            np.float32
        ) / 255.0

        # Predict digit
        prediction = model.predict(image_array)[0]

        probabilities = model.predict_proba(
            image_array
        )[0]

        confidence = np.max(probabilities) * 100
        # Get top 3 predictions
        top_3 = np.argsort(probabilities)[-3:][::-1]
        st.subheader("Top 3 Predictions")
        for digit in top_3:
            st.write(
                f"Digit {digit}: {probabilities[digit] * 100:.2f}%"
            )

        st.success(
            f"Predicted Digit: {prediction}"
        )

        st.write(
            f"Model confidence: {confidence:.2f}%"
        )
