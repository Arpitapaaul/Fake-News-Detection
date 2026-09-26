import os
import pickle

import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


MODEL_PATH = "models/lstm/lstm_model.keras"
TOKENIZER_PATH = "models/lstm/tokenizer.pkl"
LABEL_ENCODER_PATH = "models/lstm/label_encoder.pkl"

MAX_LENGTH = 300


def load_lstm_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"LSTM model not found: {MODEL_PATH}"
        )

    if not os.path.exists(TOKENIZER_PATH):
        raise FileNotFoundError(
            f"Tokenizer not found: {TOKENIZER_PATH}"
        )

    model = load_model(MODEL_PATH)

    with open(TOKENIZER_PATH, "rb") as file:
        tokenizer = pickle.load(file)

    label_encoder = None

    if os.path.exists(LABEL_ENCODER_PATH):

        with open(LABEL_ENCODER_PATH, "rb") as file:
            label_encoder = pickle.load(file)

    return model, tokenizer, label_encoder


def predict_lstm(text):

    model, tokenizer, label_encoder = load_lstm_model()

    sequence = tokenizer.texts_to_sequences([text])

    padded_sequence = pad_sequences(
        sequence,
        maxlen=MAX_LENGTH,
        padding="post",
        truncating="post"
    )

    probability = float(
        model.predict(padded_sequence, verbose=0)[0][0]
    )

    # Determine label
    if label_encoder is not None:

        if probability >= 0.5:
            predicted_value = 1
        else:
            predicted_value = 0

        prediction = label_encoder.inverse_transform(
            [predicted_value]
        )[0]

    else:

        prediction = "FAKE" if probability >= 0.5 else "REAL"

    confidence = (
        probability
        if probability >= 0.5
        else 1 - probability
    )

    return {
        "prediction": str(prediction),
        "confidence": confidence
    }