from fastapi import FastAPI, UploadFile, File
from PIL import Image
from src.config import MODEL_PATH
import io
import numpy as np
import tensorflow as tf

app = FastAPI()

model = tf.keras.models.load_model(MODEL_PATH)

class_names = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake"
]

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    image = Image.open(io.BytesIO(await file.read())).convert("RGB")
    image = image.resize((64,64))

    image = np.array(image)
    image = np.expand_dims(image, axis=0)

    prediction = model.predict(image, verbose=0)

    index = np.argmax(prediction)

    confidence = float(prediction[0][index])

    return {
        "prediction": class_names[index],
        "confidence": confidence,
        "probabilities": prediction[0].tolist()
    }