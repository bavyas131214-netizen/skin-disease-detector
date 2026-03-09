import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image

model = tf.keras.models.load_model("skin_model.h5")

st.title("AI Skin Lesion Detection System")

st.write("Upload a skin image for AI-based analysis.")

uploaded_file = st.file_uploader("Choose an image", type=["jpg","png","jpeg"])

if uploaded_file is not None:

    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    img = np.array(image)
    img = cv2.resize(img,(224,224))
    img = img/255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)

    class_names = ["Normal","Suspicious"]

    result = class_names[np.argmax(prediction)]

    st.subheader("Prediction:")
    st.success(result)

    if result == "Suspicious":
        st.warning("Consult a dermatologist for medical advice.")