import os
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)


MODEL_PATH = "models/bert"


def load_bert_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"BERT model not found: {MODEL_PATH}"
        )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_PATH
    )

    model.eval()

    return tokenizer, model


def predict_bert(text):

    tokenizer, model = load_bert_model()

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128,
    )

    with torch.no_grad():

        outputs = model(**inputs)

    probabilities = torch.softmax(
        outputs.logits,
        dim=1
    )

    predicted_class = torch.argmax(
        probabilities,
        dim=1
    ).item()

    confidence = probabilities[
        0,
        predicted_class
    ].item()

    # Label mapping:
    # 0 = FAKE
    # 1 = REAL
    prediction = (
        "FAKE"
        if predicted_class == 0
        else "REAL"
    )

    return {
        "prediction": prediction,
        "confidence": confidence
    }