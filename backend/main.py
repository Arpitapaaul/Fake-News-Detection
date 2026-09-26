from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import sys
import os
import traceback


# =========================================================
# PROJECT ROOT
# =========================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# =========================================================
# IMPORTS
# =========================================================

from src.preprocessing.preprocess import clean_text
from src.prediction.predict_lstm import predict_lstm
from src.prediction.predict_bert import predict_bert


# =========================================================
# FASTAPI APP
# =========================================================

app = FastAPI(
    title="Fake News Detection API",
    description="LSTM + BERT based Fake News Detection System",
    version="1.0.0"
)


# =========================================================
# CORS
# =========================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================================================
# REQUEST MODEL
# =========================================================

class NewsRequest(BaseModel):
    text: str
    model: str = "both"


# =========================================================
# HOME ROUTE
# =========================================================

@app.get("/")
def home():

    return {
        "message": "Fake News Detection API is running!",
        "models": ["LSTM", "BERT"],
        "status": "ready"
    }


# =========================================================
# PREDICTION ROUTE
# =========================================================

@app.post("/predict")
def predict_news(request: NewsRequest):

    try:

        print("\n========================================")
        print("NEW PREDICTION REQUEST")
        print("========================================")

        # -------------------------------------------------
        # Validate input
        # -------------------------------------------------

        if not request.text.strip():

            raise HTTPException(
                status_code=400,
                detail="News text cannot be empty."
            )

        print("Original text:")
        print(request.text)

        # -------------------------------------------------
        # Clean text
        # -------------------------------------------------

        cleaned_text = clean_text(request.text)

        print("\nCleaned text:")
        print(cleaned_text)

        # -------------------------------------------------
        # LSTM Prediction
        # -------------------------------------------------

        print("\nRunning LSTM prediction...")

        lstm_result = predict_lstm(cleaned_text)

        print("LSTM result:")
        print(lstm_result)



        # -------------------------------------------------
        # BERT Prediction
        # -------------------------------------------------

        print("\nRunning BERT prediction...")
        bert_result = predict_bert(request.text)

        print("BERT result:")
        print(bert_result)

        # -------------------------------------------------
        # Final response
        # -------------------------------------------------

        response = {
            "success": True,

            "original_text": request.text,

            "cleaned_text": cleaned_text,

            "model": request.model,

            "lstm_prediction": lstm_result["prediction"],

            "lstm_confidence": float(
                lstm_result["confidence"]
            ),

            "bert_prediction": bert_result["prediction"],

            "bert_confidence": float(
                bert_result["confidence"]
            )
        }

        print("\nFinal response:")
        print(response)

        print("========================================\n")

        return response

    # =====================================================
    # HTTP ERROR
    # =====================================================

    except HTTPException:
        raise

    # =====================================================
    # UNEXPECTED ERROR
    # =====================================================

    except Exception as e:

        print("\n")
        print("========================================")
        print("PREDICTION ERROR")
        print("========================================")

        traceback.print_exc()

        print("========================================")
        print("ERROR MESSAGE:", str(e))
        print("========================================\n")

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )