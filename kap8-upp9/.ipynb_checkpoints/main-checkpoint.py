import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.applications.resnet50 import (
    ResNet50,
    decode_predictions,
    preprocess_input,
)
from tensorflow.keras.preprocessing import image

st.set_page_config(page_title="Bildklassificering", layout="wide")


@st.cache_resource
def load_model():
    return ResNet50(weights="imagenet")


def preprocess_image(img):
    img = img.resize((224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    return img_array


def predict_image(model, img):
    processed_img = preprocess_image(img)
    predictions = model.predict(processed_img, verbose=0)
    decoded_predictions = decode_predictions(predictions, top=5)[0]
    return decoded_predictions


def main():
    st.title("Bildklassificering")

    model = load_model()

    uploaded_file = st.file_uploader(
        "Valj en bild",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_file is not None:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Bild")
            img = Image.open(uploaded_file)
            st.image(img, use_container_width=True)

        with col2:
            st.subheader("Prediktion")
            predictions = predict_image(model, img)

            for i, (imagenet_id, label, score) in enumerate(predictions, 1):
                label_clean = label.replace("_", " ").title()
                percentage = score * 100
                st.markdown(f"**{i}. {label_clean}**")
                st.progress(float(score))
                st.caption(f"{percentage:.2f}%")


if __name__ == "__main__":
    main()
