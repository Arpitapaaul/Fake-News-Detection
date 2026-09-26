import os
import json
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from torch.utils.data import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)


# ============================================================
# Configuration
# ============================================================

DATA_PATH = "data/fake_news_dataset.csv"
MODEL_DIR = "models/bert"

BASE_MODEL = "bert-base-uncased"

# Reduced for CPU training
MAX_LENGTH = 128

# Balanced subset
SAMPLES_PER_CLASS = 5000

# CPU-friendly training
EPOCHS = 1
BATCH_SIZE = 8
LEARNING_RATE = 2e-5


# ============================================================
# Dataset Class
# ============================================================

class NewsDataset(Dataset):

    def __init__(self, texts, labels, tokenizer):

        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):

        encoding = self.tokenizer(
            self.texts[index],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )

        item = {
            key: value.squeeze(0)
            for key, value in encoding.items()
        }

        item["labels"] = torch.tensor(
            self.labels[index],
            dtype=torch.long
        )

        return item


# ============================================================
# Load Dataset
# ============================================================

def load_dataset():

    if not os.path.exists(DATA_PATH):

        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Please place the dataset inside the data folder."
        )

    print("\nLoading dataset...")

    df = pd.read_csv(DATA_PATH)

    required_columns = [
        "text",
        "label"
    ]

    for column in required_columns:

        if column not in df.columns:

            raise ValueError(
                f"Required column '{column}' is missing."
            )

    # Remove missing values
    df = df.dropna(
        subset=[
            "text",
            "label"
        ]
    )

    # Remove empty text
    df["text"] = df["text"].astype(str)

    df = df[
        df["text"].str.strip() != ""
    ]

    print(f"Original dataset size: {len(df)}")

    # --------------------------------------------------------
    # Balanced subset
    # --------------------------------------------------------

    fake_df = df[
        df["label"] == "FAKE"
    ]

    real_df = df[
        df["label"] == "REAL"
    ]

    print(f"Available FAKE articles: {len(fake_df)}")
    print(f"Available REAL articles: {len(real_df)}")

    if len(fake_df) < SAMPLES_PER_CLASS:

        raise ValueError(
            f"Not enough FAKE samples. "
            f"Required: {SAMPLES_PER_CLASS}, "
            f"Available: {len(fake_df)}"
        )

    if len(real_df) < SAMPLES_PER_CLASS:

        raise ValueError(
            f"Not enough REAL samples. "
            f"Required: {SAMPLES_PER_CLASS}, "
            f"Available: {len(real_df)}"
        )

    fake_df = fake_df.sample(
        n=SAMPLES_PER_CLASS,
        random_state=42
    )

    real_df = real_df.sample(
        n=SAMPLES_PER_CLASS,
        random_state=42
    )

    # Combine
    df = pd.concat(
        [
            fake_df,
            real_df
        ],
        ignore_index=True
    )

    # Shuffle
    df = df.sample(
        frac=1,
        random_state=42
    ).reset_index(drop=True)

    print(
        f"\nBERT dataset size: {len(df)}"
    )

    print("\nClass distribution:")

    print(
        df["label"].value_counts()
    )

    return df


# ============================================================
# Evaluation Metrics
# ============================================================

def compute_metrics(eval_prediction):

    predictions, labels = eval_prediction

    predictions = predictions.argmax(
        axis=1
    )

    accuracy = accuracy_score(
        labels,
        predictions
    )

    precision = precision_score(
        labels,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        labels,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        labels,
        predictions,
        zero_division=0
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


# ============================================================
# Train BERT
# ============================================================

def train_bert():

    print("\n========================================")
    print("BERT FAKE NEWS DETECTION TRAINING")
    print("========================================")

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    df = load_dataset()

    # --------------------------------------------------------
    # Prepare text and labels
    # --------------------------------------------------------

    texts = df[
        "text"
    ].astype(str).to_numpy()

    labels = df[
        "label"
    ].to_numpy()

    # --------------------------------------------------------
    # Encode labels
    # --------------------------------------------------------

    label_encoder = LabelEncoder()

    labels = label_encoder.fit_transform(
        labels
    )

    print("\nLabel mapping:")

    for index, label in enumerate(
        label_encoder.classes_
    ):

        print(
            f"{index} = {label}"
        )

    # --------------------------------------------------------
    # Train-test split
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )

    print("\nDataset split:")
    print(
        f"Training samples: {len(X_train)}"
    )

    print(
        f"Testing samples: {len(X_test)}"
    )

    # --------------------------------------------------------
    # Tokenizer
    # --------------------------------------------------------

    print("\nLoading BERT tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL
    )

    # --------------------------------------------------------
    # Dataset objects
    # --------------------------------------------------------

    train_dataset = NewsDataset(
        X_train,
        y_train,
        tokenizer
    )

    test_dataset = NewsDataset(
        X_test,
        y_test,
        tokenizer
    )

    # --------------------------------------------------------
    # Load BERT model
    # --------------------------------------------------------

    print("\nLoading BERT model...")

    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=2
    )

    # Explicit label mapping
    model.config.id2label = {
        index: label
        for index, label in enumerate(
            label_encoder.classes_
        )
    }

    model.config.label2id = {
        label: index
        for index, label in enumerate(
            label_encoder.classes_
        )
    }

    # --------------------------------------------------------
    # Training configuration
    # --------------------------------------------------------

    training_args = TrainingArguments(

        output_dir=MODEL_DIR,

        num_train_epochs=EPOCHS,

        per_device_train_batch_size=BATCH_SIZE,

        per_device_eval_batch_size=BATCH_SIZE,

        learning_rate=LEARNING_RATE,

        weight_decay=0.01,

        eval_strategy="epoch",

        save_strategy="epoch",

        load_best_model_at_end=True,

        metric_for_best_model="f1",

        greater_is_better=True,

        logging_steps=100,

        report_to="none",

        fp16=False,

        dataloader_num_workers=0,

        save_total_limit=1,
    )

    # --------------------------------------------------------
    # Trainer
    # --------------------------------------------------------

    trainer = Trainer(

        model=model,

        args=training_args,

        train_dataset=train_dataset,

        eval_dataset=test_dataset,

        compute_metrics=compute_metrics,
    )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    print("\n========================================")
    print("Starting BERT training...")
    print("========================================")

    trainer.train()

    # --------------------------------------------------------
    # Evaluation
    # --------------------------------------------------------

    print("\n========================================")
    print("Evaluating BERT...")
    print("========================================")

    results = trainer.evaluate()

    print("\nBERT Evaluation Results:")

    for key, value in results.items():

        if isinstance(value, float):

            print(
                f"{key}: {value:.4f}"
            )

        else:

            print(
                f"{key}: {value}"
            )

    # --------------------------------------------------------
    # Detailed predictions
    # --------------------------------------------------------

    print("\nGenerating predictions...")

    prediction_output = trainer.predict(
        test_dataset
    )

    predicted_labels = prediction_output.predictions.argmax(
        axis=1
    )

    # --------------------------------------------------------
    # Final metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        predicted_labels
    )

    precision = precision_score(
        y_test,
        predicted_labels,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predicted_labels,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predicted_labels,
        zero_division=0
    )

    cm = confusion_matrix(
        y_test,
        predicted_labels
    )

    print("\n========================================")
    print("FINAL BERT METRICS")
    print("========================================")

    print(
        f"Accuracy  : {accuracy:.4f}"
    )

    print(
        f"Precision : {precision:.4f}"
    )

    print(
        f"Recall    : {recall:.4f}"
    )

    print(
        f"F1 Score  : {f1:.4f}"
    )

    print("\nConfusion Matrix:")

    print(cm)

    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------

    os.makedirs(
        MODEL_DIR,
        exist_ok=True
    )

    print("\nSaving BERT model...")

    trainer.save_model(
        MODEL_DIR
    )

    tokenizer.save_pretrained(
        MODEL_DIR
    )

    # --------------------------------------------------------
    # Save label encoder
    # --------------------------------------------------------

    label_encoder_path = os.path.join(
        MODEL_DIR,
        "label_encoder.json"
    )

    label_mapping = {
        "classes": label_encoder.classes_.tolist()
    }

    with open(
        label_encoder_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            label_mapping,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # Save metrics
    # --------------------------------------------------------

    metrics_path = os.path.join(
        MODEL_DIR,
        "metrics.json"
    )

    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix": cm.tolist(),
        "training_samples": len(X_train),
        "testing_samples": len(X_test),
        "max_length": MAX_LENGTH,
        "epochs": EPOCHS,
        "base_model": BASE_MODEL,
    }

    with open(
        metrics_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    print("\n========================================")
    print("BERT MODEL SAVED SUCCESSFULLY!")
    print("========================================")

    print(
        f"Model folder: {MODEL_DIR}"
    )

    print(
        f"Metrics file: {metrics_path}"
    )

    print(
        f"Label mapping: {label_encoder_path}"
    )


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    train_bert()