import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image

# Load trained model
model = load_model('waste_classification_model.h5')

# Define class labels (update if needed to match your folder names)
class_labels = ['Hazardous', 'Organic', 'Plastic', 'Recyclable']

# Set up Streamlit interface
st.title("♻️ Waste Classification App")
st.write("Upload a waste image and the model will classify it into one of the following categories:")
st.markdown("- **Hazardous**\n- **Organic**\n- **Plastic**\n- **Recyclable**")

# Upload image
uploaded_file = st.file_uploader("📷 Upload an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display uploaded image
    img = Image.open(uploaded_file)
    st.image(img, caption='Uploaded Image', use_container_width=True)

    # Preprocess image
    img = img.resize((128, 128))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0

    # Predict
    prediction = model.predict(img_array)
    predicted_class = class_labels[np.argmax(prediction)]
    confidence = np.max(prediction) * 100

    # Show result
    st.success(f"Predicted Category: **{predicted_class}** ({confidence:.2f}% confidence)")
