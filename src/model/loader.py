
import os
import torch
import streamlit as st

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from IndicTransToolkit import IndicProcessor


MODEL_NAME = "ai4bharat/indictrans2-en-indic-dist-200M"


def get_hf_token():

    token = os.getenv("HF_TOKEN")

    if not token:
        try:
            token = st.secrets.get("HF_TOKEN")
        except Exception:
            token = None
            print("Hugging Face token loaded:", bool(token))

    return token


def get_device():

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def load_en_to_te_model():

    device = get_device()
    hf_token = get_hf_token()

    print("Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        token=hf_token
    )

    print("Loading translation model...")

    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        token=hf_token
    )

    model = model.to(device)
    model.eval()

    processor = IndicProcessor(inference=True)

    print("IndicTrans2 loaded successfully!")
    print("Device:", device)

    return tokenizer, model, processor, device