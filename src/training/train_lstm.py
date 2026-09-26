import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout


# ==============================
# Configuration
# ==============================

DATA_PATH = "data/fake_news_dataset.csv"
MODEL_DIR = "models/lstm"

MAX_WORDS = 20000
MAX_LENGTH = 300
EMBEDDING_DIM = 128


# ==============================
# Load Dataset
# ==============================

def load_dataset():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Please place the CSV file inside the data folder."
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = ["text", "label"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Required column '{column}' is missing from the dataset."
            )

    df = df.dropna(subset=["text", "label"])

    return df


# ==============================
# Train LSTM
# ==============================

def train_lstm():

    print("Loading dataset...")

    df = load_dataset()

    print(f"Total samples: {len(df)}")

    texts = df["text"].astype(str).to_numpy()
    labels = df["label"].to_numpy()

    # Encode labels
    label_encoder = LabelEncoder()
    labels = label_encoder.fit_transform(labels)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )

    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")

    # Tokenization
    tokenizer = Tokenizer(
        num_words=MAX_WORDS,
        oov_token="<OOV>"
    )

    tokenizer.fit_on_texts(X_train)

    X_train_seq = tokenizer.texts_to_sequences(X_train)
    X_test_seq = tokenizer.texts_to_sequences(X_test)

    # Padding
    X_train_pad = pad_sequences(
        X_train_seq,
        maxlen=MAX_LENGTH,
        padding="post",
        truncating="post"
    )

    X_test_pad = pad_sequences(
        X_test_seq,
        maxlen=MAX_LENGTH,
        padding="post",
        truncating="post"
    )

    # Model
    model = Sequential([
        Embedding(
            input_dim=MAX_WORDS,
            output_dim=EMBEDDING_DIM,
            input_length=MAX_LENGTH
        ),

        LSTM(128, return_sequences=False),

        Dropout(0.5),

        Dense(64, activation="relu"),

        Dropout(0.3),

        Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()

    # Training
    model.fit(
        X_train_pad,
        y_train,
        validation_split=0.1,
        epochs=5,
        batch_size=32
    )

    # Evaluation
    loss, accuracy = model.evaluate(
        X_test_pad,
        y_test,
        verbose=1
    )

    print(f"Test Accuracy: {accuracy:.4f}")

    # Create model directory
    os.makedirs(MODEL_DIR, exist_ok=True)

    # Save model
    model.save(
        os.path.join(MODEL_DIR, "lstm_model.keras")
    )

    # Save tokenizer
    import pickle

    with open(
        os.path.join(MODEL_DIR, "tokenizer.pkl"),
        "wb"
    ) as file:

        pickle.dump(tokenizer, file)

    # Save label encoder
    with open(
        os.path.join(MODEL_DIR, "label_encoder.pkl"),
        "wb"
    ) as file:

        pickle.dump(label_encoder, file)

    print("\nLSTM model saved successfully!")


# ==============================
# Main
# ==============================

if __name__ == "__main__":
    train_lstm()