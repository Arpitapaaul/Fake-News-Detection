import re
import nltk
from nltk.corpus import stopwords

# Download stopwords (first time only)
nltk.download("stopwords")

STOP_WORDS = set(stopwords.words("english"))


def clean_text(text):
    """
    Clean news text for LSTM/BERT preprocessing.
    """

    # Convert to string
    text = str(text)

    # Lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)

    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # Remove special characters and numbers
    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    # Remove stopwords
    words = text.split()
    words = [word for word in words if word not in STOP_WORDS]

    return " ".join(words)