import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import pandas as pd
import sacrebleu

from src.model.loader import load_en_to_te_model
from src.model.translator import translate_english_to_telugu

print("Loading test dataset...")

df = pd.read_csv("data/processed/test.csv")

# Use a small sample first to test evaluation
# Evaluate the complete test dataset

print("Test sentences:", len(df))

print("\nLoading IndicTrans2 model...")
tokenizer, model, processor, device = load_en_to_te_model()

predictions = []
references = []

print("\nTranslating test sentences...")

for index, row in df.iterrows():
    english = str(row["english"])
    actual_telugu = str(row["telugu"])

    predicted_telugu = translate_english_to_telugu(
        english, tokenizer, model, processor, device
    )

    predictions.append(predicted_telugu)
    references.append(actual_telugu)

    if (len(predictions)) % 10 == 0:
        print(f"Processed {len(predictions)} sentences")

print("\nCalculating evaluation scores...")

bleu = sacrebleu.corpus_bleu(
    predictions, [references]
)

chrf = sacrebleu.corpus_chrf(
    predictions, [references]
)

print("\n===== MODEL EVALUATION RESULTS =====")
print("BLEU Score:", round(bleu.score, 2))
print("chrF Score:", round(chrf.score, 2))
print("Evaluation completed!")
