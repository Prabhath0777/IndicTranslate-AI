
import torch


def translate_english_to_telugu(
    text,
    tokenizer,
    model,
    processor,
    device
):
    # Check whether input is empty
    if not text or not text.strip():
        return "Please enter some English text."

    # Language codes
    src_lang = "eng_Latn"
    tgt_lang = "tel_Telu"

    # Preprocess English text
    batch = processor.preprocess_batch(
        [text.strip()],
        src_lang=src_lang,
        tgt_lang=tgt_lang
    )

    # Convert text into tokens
    inputs = tokenizer(
        batch,
        truncation=True,
        padding="longest",
        return_tensors="pt",
        return_attention_mask=True
    ).to(device)

    # Generate Telugu translation
    with torch.no_grad():
        generated_tokens = model.generate(
            **inputs,
            use_cache=True,
            min_length=0,
            max_length=256,
            num_beams=5,
            num_return_sequences=1
        )

    # Convert tokens into readable text
    translated_text = tokenizer.batch_decode(
        generated_tokens,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True
    )

    # Postprocess Telugu translation
    result = processor.postprocess_batch(
        translated_text,
        lang=tgt_lang
    )

    return result[0]
