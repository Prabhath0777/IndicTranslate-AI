
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import sacrebleu

from src.model.loader import get_device
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from IndicTransToolkit import IndicProcessor

from src.model.translator import translate_english_to_telugu

MODEL_NAME = "ai4bharat/indictrans2-indic-en-dist-200M"

print("Loading test dataset...")

df = pd.read_csv("data/processed/test.csv")

print("Test sentences:", len(df))

print("\nLoading Telugu-English model...")

device = get_device()

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True
)

model = AutoModelForSeq2SeqLM.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True
).to(device)

model.eval()

processor = IndicProcessor(inference=True)

predictions = []
references = []

print("\nTranslating test sentences...")

for index, row in df.iterrows():

    telugu = str(row["telugu"])
    actual_english = str(row["english"])

    batch = processor.preprocess_batch(
        [telugu],
        src_lang="tel_Telu",
        tgt_lang="eng_Latn"
    )

    inputs = tokenizer(
        batch,
        truncation=True,
        padding="longest",
        return_tensors="pt"
    ).to(device)

    import torch

    with torch.no_grad():

        output = model.generate(
            **inputs,
            max_length=256,
            num_beams=5
        )

    decoded = tokenizer.batch_decode(
        output,
        skip_special_tokens=True
    )

    result = processor.postprocess_batch(
        decoded,
        lang="eng_Latn"
    )[0]

    predictions.append(result)
    references.append(actual_english)

    if len(predictions) % 100 == 0:
        print(f"Processed {len(predictions)} sentences")

print("\nCalculating evaluation scores...")

bleu = sacrebleu.corpus_bleu(
    predictions,
    [references]
)

chrf = sacrebleu.corpus_chrf(
    predictions,
    [references]
)

print("\n===== TELUGU TO ENGLISH RESULTS =====")
print("BLEU Score:", round(bleu.score, 2))
print("chrF Score:", round(chrf.score, 2))
print("Evaluation completed!")
