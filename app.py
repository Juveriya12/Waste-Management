from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image
import numpy as np
import io

app = FastAPI()

# CORS for local dev (Streamlit to call FastAPI)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

model = load_model("waste_classification_model.h5")
class_labels = ['Hazardous', 'Organic', 'Plastic', 'Recyclable']

def preprocess(file: UploadFile):
    img_bytes = file.file.read()
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    img = img.resize((128, 128))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0
    return img_array

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    try:
        img_array = preprocess(file)
        prediction = model.predict(img_array)
        predicted_class = class_labels[np.argmax(prediction)]
        confidence = float(np.max(prediction)) * 100
        return JSONResponse(content={
            "predicted_class": predicted_class,
            "confidence": f"{confidence:.2f}%"
        })
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)
