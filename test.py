import streamlit as st
import numpy as np
import pickle
from PIL import Image
import tensorflow as tf
import os

from tensorflow.keras.applications.resnet50 import preprocess_input

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Fashion Image Classifier",
    page_icon="👕",
    layout="wide"
)

st.title("👕 Fashion Image Classification (KNN)")
st.markdown("Upload a fashion image to predict its category.")
st.divider()

# ---------------- LOAD MODELS ----------------
@st.cache_resource
def load_models():
    base_path = os.path.dirname(os.path.abspath(__file__))

    knn = pickle.load(open(os.path.join(base_path, "knn_model.pkl"), "rb"))
    feature_model = tf.keras.models.load_model(
        os.path.join(base_path, "category_model.h5")
    )
    label_encoder = pickle.load(
        open(os.path.join(base_path, "categories.pkl"), "rb")
    )

    return knn, feature_model, label_encoder


knn_model, feature_model, label_encoder = load_models()

# ---------------- IMAGE PREPROCESSING ----------------
def preprocess_image(image):
    image = image.resize((224, 224))
    image = np.array(image)

    # Remove alpha channel if present
    if image.shape[-1] == 4:
        image = image[:, :, :3]

    image = np.expand_dims(image, axis=0)
    image = preprocess_input(image)

    return image


# ---------------- FEATURE EXTRACTION ----------------
def extract_features(image):
    features = feature_model.predict(image, verbose=0)
    features = features.flatten()
    return features.reshape(1, -1)


# ---------------- FILE UPLOAD ----------------
uploaded_file = st.file_uploader(
    "📤 Upload Image",
    type=["jpg", "png", "jpeg"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)

    col1, col2 = st.columns(2)

    with col1:
        st.image(image, caption="Uploaded Image", use_container_width=True)

    with col2:
        with st.spinner("Extracting features & predicting..."):
            processed_image = preprocess_image(image)
            features = extract_features(processed_image)

            prediction = knn_model.predict(features)
            predicted_label = label_encoder.inverse_transform(prediction)[0]

        st.success(f"🎯 Predicted Category: **{predicted_label}**")

st.divider()
st.caption("Built with ResNet50 Feature Extraction + KNN Classifier")