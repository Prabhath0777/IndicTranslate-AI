
import json
from pathlib import Path
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parents[2]

RESULTS_DIR = BASE_DIR / "experiments"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

results = {
    "model": "IndicTrans2",
    "evaluation_type": "Pretrained model baseline",
    "fine_tuned": False,
    "test_sentences_per_direction": 1000,
    "evaluated_at": datetime.now().isoformat(timespec="seconds"),
    "results": {
        "English to Telugu": {
            "bleu_score": 10.09,
            "chrf_score": 42.11
        },
        "Telugu to English": {
            "bleu_score": 22.93,
            "chrf_score": 49.34
        }
    }
}

output_file = RESULTS_DIR / "evaluation_results.json"

with open(output_file, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4, ensure_ascii=False)

print("Both evaluation results saved successfully!")
print("Saved at:", output_file)
