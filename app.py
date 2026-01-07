from fastapi import FastAPI
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

from schemas import TextInput   # import from schemas.py

# ------------------------
# Config
# ------------------------
MODEL_PATH = "models/lstm_attention_sentiment.keras" # import from models
TOKENIZER_PATH = "models/tokenizer.pkl"
MAX_LEN = 200

# ------------------------
# Load model & tokenizer
# ------------------------
model = load_model(MODEL_PATH)

with open(TOKENIZER_PATH, "rb") as f:
    tokenizer = pickle.load(f)

# ------------------------
# FastAPI app
# ------------------------
app = FastAPI(title="Sentiment Analysis API")

# ------------------------
# Routes
# ------------------------
@app.get("/")
def home():
    return {"message": "Sentiment Analysis API is running 🚀"}

@app.post("/predict")
def predict_sentiment(data: TextInput):
    sequence = tokenizer.texts_to_sequences([data.text])
    padded = pad_sequences(sequence, maxlen=MAX_LEN)

    prediction = model.predict(padded)[0][0]
    sentiment = "Positive" if prediction >= 0.5 else "Negative"

    return {
        "sentiment": sentiment,
        "confidence": float(prediction)
    }
