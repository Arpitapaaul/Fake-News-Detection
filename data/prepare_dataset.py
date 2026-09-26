import pandas as pd


# ==============================
# Load Fake and Real News
# ==============================

fake_df = pd.read_csv("data/Fake.csv")
true_df = pd.read_csv("data/True.csv")


# ==============================
# Create Labels
# ==============================

fake_df["label"] = "FAKE"
true_df["label"] = "REAL"


# ==============================
# Combine Title + Text
# ==============================

fake_df["text"] = (
    fake_df["title"].fillna("") + " " +
    fake_df["text"].fillna("")
)

true_df["text"] = (
    true_df["title"].fillna("") + " " +
    true_df["text"].fillna("")
)


# ==============================
# Keep Required Columns
# ==============================

fake_df = fake_df[["text", "label"]]
true_df = true_df[["text", "label"]]


# ==============================
# Combine Both Datasets
# ==============================

df = pd.concat(
    [fake_df, true_df],
    ignore_index=True
)


# ==============================
# Remove Empty Text
# ==============================

df = df.dropna(subset=["text"])
df = df[df["text"].str.strip() != ""]


# ==============================
# Shuffle Dataset
# ==============================

df = df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)


# ==============================
# Save Final Dataset
# ==============================

output_path = "data/fake_news_dataset.csv"

df.to_csv(
    output_path,
    index=False
)


# ==============================
# Information
# ==============================

print("\n===================================")
print("DATASET CREATED SUCCESSFULLY")
print("===================================")

print("Total samples:", len(df))

print("\nLabel distribution:")
print(df["label"].value_counts())

print("\nColumns:")
print(df.columns.tolist())

print("\nSaved at:")
print(output_path)

print("===================================")