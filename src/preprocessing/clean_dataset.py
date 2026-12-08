
import pandas as pd
import unicodedata
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parents[2]

RAW_FILE = BASE_DIR / "data/raw/samanantar_en_te_sample.csv"
OUTPUT_DIR = BASE_DIR / "data/processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading dataset...")

df = pd.read_csv(RAW_FILE)

print("Original rows:", len(df))

# Keep only required columns
df = df[["english", "telugu"]].copy()

# Remove missing values
df = df.dropna()

# Normalize Unicode and remove extra spaces
def clean_text(text):
    text = unicodedata.normalize("NFC", str(text))
    return " ".join(text.split())

df["english"] = df["english"].apply(clean_text)
df["telugu"] = df["telugu"].apply(clean_text)

# Remove empty sentences
df = df[
    (df["english"] != "") &
    (df["telugu"] != "")
]

# Remove duplicate translation pairs
df = df.drop_duplicates(
    subset=["english", "telugu"]
)

print("Rows after cleaning:", len(df))

# Shuffle reproducibly
df = df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# Split: 80% train, 10% validation, 10% test
total = len(df)

train_end = int(total * 0.80)
validation_end = int(total * 0.90)

train_df = df.iloc[:train_end]
validation_df = df.iloc[train_end:validation_end]
test_df = df.iloc[validation_end:]

# Save datasets
train_df.to_csv(
    OUTPUT_DIR / "train.csv",
    index=False,
    encoding="utf-8"
)

validation_df.to_csv(
    OUTPUT_DIR / "validation.csv",
    index=False,
    encoding="utf-8"
)

test_df.to_csv(
    OUTPUT_DIR / "test.csv",
    index=False,
    encoding="utf-8"
)

print("\nPreprocessing completed!")
print("Training rows:", len(train_df))
print("Validation rows:", len(validation_df))
print("Testing rows:", len(test_df))
print("Saved inside:", OUTPUT_DIR)
