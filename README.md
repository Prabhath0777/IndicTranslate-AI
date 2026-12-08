# Deep Learning Based English–Telugu Machine Translation

## Project Overview

This project is a deep learning-based machine translation system that translates text between English and Telugu in both directions using AI4Bharat's IndicTrans2 multilingual Transformer models.

The application provides an interactive web interface built with Streamlit, where users can enter text, select a translation direction, and view the translated output.

## Key Features

- English to Telugu translation
- Telugu to English translation
- Pretrained IndicTrans2 Transformer models
- Interactive Streamlit dashboard
- Translation history stored using SQLite
- Dataset exploration
- Model evaluation using BLEU and chrF scores
- CSV export of translation history

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- IndicTransToolkit
- Streamlit
- Pandas
- Plotly
- SQLite
- SacreBLEU

## Dataset

The project uses a 10,000-sentence-pair sample from the AI4Bharat Samanantar English–Telugu parallel corpus.

Dataset preprocessing includes:
- Removing missing and empty sentence pairs
- Unicode NFC normalization
- Removing duplicate sentence pairs
- Shuffling the dataset using a fixed random seed
- Splitting the dataset into training, validation, and testing sets

### Dataset Split

| Dataset | Sentence Pairs |
|---|---:|
| Training | 8,000 |
| Validation | 1,000 |
| Testing | 1,000 |
| Total | 10,000 |

## Model Architecture

The project uses pretrained IndicTrans2 multilingual Transformer models:

- English to Telugu: `ai4bharat/indictrans2-en-indic-dist-200M`
- Telugu to English: `ai4bharat/indictrans2-indic-en-dist-200M`

The models are loaded using Hugging Face Transformers and perform translation using sequence-to-sequence generation.

**Note:** The current implementation uses pretrained models. Fine-tuning on the downloaded dataset has not yet been performed.

## Model Evaluation

The pretrained models were evaluated using 1,000 test sentence pairs for each translation direction.

| Translation Direction | BLEU | chrF |
|---|---:|---:|
| English to Telugu | 10.09 | 42.11 |
| Telugu to English | 22.93 | 49.34 |

These scores represent the current baseline evaluation on the selected test sample.

## Project Structure

```text
IndicTranslate-AI/
│
├── app.py
│
├── src/
│   ├── model/
│   │   ├── loader.py
│   │   └── translator.py
│   │
│   ├── preprocessing/
│   │   ├── download_dataset.py
│   │   └── clean_dataset.py
│   │
│   ├── evaluation/
│   │   ├── evaluate_model.py
│   │   ├── evaluate_te_en.py
│   │   └── save_results.py
│   │
│   └── database/
│       └── history.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── experiments/
│   └── evaluation_results.json
│
├── pages/
├── assets/
├── models/
├── README.md
