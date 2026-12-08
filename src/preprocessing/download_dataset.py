
from datasets import load_dataset
from pathlib import Path
import csv

# Save dataset inside data/raw
BASE_DIR = Path(__file__).resolve().parents[2]
OUTPUT_PATH = BASE_DIR / "data" / "raw" / "samanantar_en_te_sample.csv"

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

print("Connecting to AI4Bharat Samanantar...")

dataset = load_dataset(
    "ai4bharat/samanantar",
    "te",
    split="train",
    streaming=True
)

count = 0
limit = 10000

with open(OUTPUT_PATH, "w", encoding="utf-8", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["idx", "english", "telugu", "data_source"]
    )
    writer.writeheader()

    for row in dataset:
        english = (row.get("src") or "").strip()
        telugu = (row.get("tgt") or "").strip()

        if not english or not telugu:
            continue

        writer.writerow({
            "idx": row.get("idx", count),
            "english": english,
            "telugu": telugu,
            "data_source": row.get("data_source", "")
        })

        count += 1

        if count % 1000 == 0:
            print(f"Downloaded {count} sentence pairs")

        if count >= limit:
            break

print("\nDataset download completed!")
print("Total sentence pairs:", count)
print("Saved at:", OUTPUT_PATH)
