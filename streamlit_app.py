"""Cloud deployment entry point (Streamlit Community Cloud)."""
import streamlit as st
import tensorflow as tf
from PIL import Image

import core


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(core.model_path())


st.title("Road Surface Condition Recognition")
upload = st.file_uploader("Road image", type=["jpg", "jpeg", "png", "bmp"])
if upload:
    try:
        image = Image.open(upload)
    except OSError:
        st.error("The file is not a readable image.")
    else:
        st.image(image, width=350)
        
