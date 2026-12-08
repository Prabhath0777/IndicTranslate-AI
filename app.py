
import json
import html
from pathlib import Path

import pandas as pd
import streamlit as st
import torch

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from IndicTransToolkit import IndicProcessor

from src.model.loader import load_en_to_te_model
from src.model.translator import translate_english_to_telugu

from src.database.history import (
    initialize_database,
    save_translation,
    get_total_translations,
    get_today_translations,
    get_translation_history,
)


# =========================================================
# 1. CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULTS_FILE = BASE_DIR / "experiments" / "evaluation_results.json"

TE_EN_MODEL = "ai4bharat/indictrans2-indic-en-dist-200M"

st.set_page_config(
    page_title="IndicTranslate AI",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded"
)

initialize_database()


# =========================================================
# 2. PROFESSIONAL DASHBOARD THEME
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap');

:root {
    --background: #080d1b;
    --surface: #101a2e;
    --border: #263754;
    --text: #f4f7ff;
    --muted: #91a2c0;
    --blue: #5594ff;
    --purple: #9570ff;
}

.stApp {
    background:
        radial-gradient(ellipse at 10% 0%, rgba(49, 103, 213, 0.16), transparent 35%),
        radial-gradient(ellipse at 90% 5%, rgba(127, 76, 220, 0.13), transparent 32%),
        var(--background);
    color: var(--text);
    font-family: 'DM Sans', sans-serif;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.main .block-container {
    max-width: 1500px;
    padding-top: 1.8rem;
    padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d172c 0%, #0a1121 100%);
    border-right: 1px solid #263754;
}

[data-testid="stSidebar"] .block-container {
    padding-top: 2rem;
}

[data-testid="stSidebar"] * {
    color: #e8efff;
}

h1, h2, h3, h4 {
    color: #f4f7ff !important;
    font-family: 'Space Grotesk', sans-serif !important;
}

p {
    color: #a9b8d2;
}

hr {
    border-color: #263754;
}

.brand {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 23px;
    font-weight: 800;
    letter-spacing: -0.8px;
    color: #ffffff;
}

.brand span {
    color: #78a7ff;
}

.brand-caption {
    font-size: 11px;
    color: #8294b4;
    margin-top: 5px;
    letter-spacing: 1px;
}

.topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 14px 20px;
    margin-bottom: 24px;
    border: 1px solid #273956;
    border-radius: 14px;
    background: rgba(17, 29, 50, 0.76);
}

.topbar-left {
    font-size: 13px;
    color: #a8b9d8;
}

.topbar-right {
    font-size: 12px;
    color: #8eaaff;
    font-weight: 700;
}

.hero {
    position: relative;
    overflow: hidden;
    padding: 34px;
    border-radius: 22px;
    border: 1px solid #344c78;
    background:
        radial-gradient(circle at 90% 10%, rgba(142, 104, 255, 0.28), transparent 34%),
        linear-gradient(120deg, #142b51 0%, #1b2450 52%, #29204d 100%);
    margin-bottom: 26px;
}

.hero-tag {
    color: #9abaff;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2.5px;
    margin-bottom: 13px;
}

.hero-title {
    color: #ffffff;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 35px;
    line-height: 1.2;
    font-weight: 700;
    margin-bottom: 10px;
}

.hero-description {
    color: #c0cce5;
    font-size: 14px;
    max-width: 700px;
    line-height: 1.7;
}

.hero-chip {
    display: inline-block;
    margin-top: 20px;
    padding: 7px 12px;
    border-radius: 30px;
    border: 1px solid rgba(151, 185, 255, 0.35);
    background: rgba(115, 154, 255, 0.12);
    color: #c6d8ff;
    font-size: 11px;
}

.stat-card {
    padding: 20px;
    min-height: 135px;
    border: 1px solid #2a3c5b;
    border-radius: 17px;
    background: linear-gradient(145deg, #15233d, #10192d);
    transition: 0.2s ease;
}

.stat-card:hover {
    border-color: #5578bb;
    transform: translateY(-2px);
}

.stat-icon {
    font-size: 19px;
    margin-bottom: 12px;
}

.stat-label {
    font-size: 12px;
    color: #9aabc9;
    margin-bottom: 8px;
}

.stat-value {
    font-family: 'Space Grotesk', sans-serif;
    color: #ffffff;
    font-size: 27px;
    font-weight: 700;
}

.stat-caption {
    font-size: 10px;
    color: #8294b4;
    margin-top: 6px;
}

.section-heading {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 20px;
    color: #f2f6ff;
    font-weight: 700;
    margin-top: 10px;
    margin-bottom: 5px;
}

.section-subtitle {
    color: #899bb9;
    font-size: 12px;
    margin-bottom: 17px;
}

.glass-card {
    padding: 21px;
    background: linear-gradient(145deg, #14213a, #10192b);
    border: 1px solid #2a3b59;
    border-radius: 17px;
    min-height: 120px;
    margin-bottom: 12px;
}

.glass-title {
    color: #eaf0ff;
    font-weight: 700;
    font-size: 14px;
    margin-bottom: 10px;
}

.glass-description {
    color: #96a7c5;
    font-size: 12px;
    line-height: 1.7;
}

.translation-panel {
    padding: 18px;
    border-radius: 17px;
    border: 1px solid #2b3e60;
    background: linear-gradient(145deg, #14213a, #10192d);
    margin-bottom: 10px;
}

.panel-heading {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 15px;
    font-weight: 700;
    color: #e9f0ff;
    margin-bottom: 5px;
}

.panel-caption {
    font-size: 11px;
    color: #899bb9;
    margin-bottom: 12px;
}

div[data-testid="stTextArea"] textarea {
    background: #0a1427 !important;
    color: #f4f7ff !important;
    border: 1px solid #34496e !important;
    border-radius: 12px !important;
    font-size: 14px !important;
    line-height: 1.7 !important;
}

div[data-testid="stTextArea"] textarea:focus {
    border-color: #6497ff !important;
    box-shadow: 0 0 0 1px #6497ff !important;
}

div[data-testid="stSelectbox"] > div > div {
    background: #111d33;
    border: 1px solid #354a70;
    border-radius: 10px;
    color: white;
}

.stButton > button {
    background: linear-gradient(100deg, #367cf3, #7956e9);
    color: white;
    border: 1px solid transparent;
    border-radius: 11px;
    min-height: 43px;
    font-weight: 700;
    transition: 0.2s ease;
}

.stButton > button:hover {
    border-color: #9abaff;
    color: white;
    box-shadow: 0 5px 20px rgba(65, 113, 245, 0.22);
}

.stDownloadButton > button {
    background: #172642;
    color: #c9dcff;
    border: 1px solid #3a527c;
    border-radius: 10px;
}

[data-testid="stMetric"] {
    background: #14213a;
    border: 1px solid #2b3d5d;
    padding: 15px;
    border-radius: 13px;
}

[data-testid="stMetricValue"] {
    color: #ffffff;
}

[data-testid="stDataFrame"] {
    border: 1px solid #2b3d5d;
    border-radius: 12px;
}

[data-testid="stAlert"] {
    border-radius: 12px;
}

.small-note {
    font-size: 11px;
    color: #8294b4;
}

.footer {
    text-align: center;
    color: #7183a4;
    font-size: 11px;
    padding-top: 20px;
    padding-bottom: 5px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. MODEL FUNCTIONS
# =========================================================

@st.cache_resource(show_spinner=False)
def get_en_te_model():
    return load_en_to_te_model()


@st.cache_resource(show_spinner=False)
def get_te_en_model():

    device = (
        torch.device("mps")
        if torch.backends.mps.is_available()
        else torch.device("cpu")
    )

    tokenizer = AutoTokenizer.from_pretrained(
        TE_EN_MODEL,
        trust_remote_code=True
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        TE_EN_MODEL,
        trust_remote_code=True
    ).to(device)

    model.eval()

    processor = IndicProcessor(inference=True)

    return tokenizer, model, processor, device


def translate_telugu_to_english(
    text,
    tokenizer,
    model,
    processor,
    device
):

    if not text or not text.strip():
        return "Please enter some Telugu text."

    batch = processor.preprocess_batch(
        [text.strip()],
        src_lang="tel_Telu",
        tgt_lang="eng_Latn"
    )

    inputs = tokenizer(
        batch,
        truncation=True,
        padding="longest",
        return_tensors="pt",
        return_attention_mask=True
    ).to(device)

    with torch.no_grad():

        generated_tokens = model.generate(
            **inputs,
            use_cache=True,
            min_length=0,
            max_length=256,
            num_beams=5,
            num_return_sequences=1
        )

    translated = tokenizer.batch_decode(
        generated_tokens,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True
    )

    result = processor.postprocess_batch(
        translated,
        lang="eng_Latn"
    )

    return result[0]


# =========================================================
# 4. DATA AND EVALUATION HELPERS
# =========================================================

def load_evaluation_results():

    if not RESULTS_FILE.exists():
        return None

    try:
        with open(RESULTS_FILE, "r", encoding="utf-8") as file:
            return json.load(file)

    except (OSError, json.JSONDecodeError):
        return None


evaluation_results = load_evaluation_results()


def get_direction_results(direction):

    if not evaluation_results:
        return None

    return evaluation_results.get("results", {}).get(direction)


def get_dataset_counts():

    names = {
        "Training": "train.csv",
        "Validation": "validation.csv",
        "Testing": "test.csv"
    }

    counts = {}

    for label, filename in names.items():

        path = PROCESSED_DIR / filename

        if path.exists():

            try:
                with open(path, "r", encoding="utf-8") as file:
                    counts[label] = max(
                        sum(1 for _ in file) - 1,
                        0
                    )

            except OSError:
                counts[label] = 0

        else:
            counts[label] = 0

    return counts


# =========================================================
# 5. REUSABLE UI COMPONENTS
# =========================================================

def show_hero(tag, title, description):

    st.markdown(f"""
    <div class="hero">
        <div class="hero-tag">{tag}</div>
        <div class="hero-title">{title}</div>
        <div class="hero-description">{description}</div>
        <div class="hero-chip">✦ AI Powered &nbsp; • &nbsp; IndicTrans2 &nbsp; • &nbsp; English ↔ Telugu</div>
    </div>
    """, unsafe_allow_html=True)


def show_metric(icon, label, value, caption):

    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-icon">{icon}</div>
        <div class="stat-label">{label}</div>
        <div class="stat-value">{html.escape(str(value))}</div>
        <div class="stat-caption">{html.escape(str(caption))}</div>
    </div>
    """, unsafe_allow_html=True)


def show_info_card(title, description):

    safe_title = html.escape(str(title))
    safe_description = html.escape(str(description))

    st.markdown(f"""
    <div class="glass-card">
        <div class="glass-title">{safe_title}</div>
        <div class="glass-description">{safe_description}</div>
    </div>
    """, unsafe_allow_html=True)


def section_title(title, subtitle=""):

    st.markdown(
        f'<div class="section-heading">{html.escape(str(title))}</div>',
        unsafe_allow_html=True
    )

    if subtitle:
        st.markdown(
            f'<div class="section-subtitle">{html.escape(str(subtitle))}</div>',
            unsafe_allow_html=True
        )


def show_footer():

    st.markdown("""
    <div class="footer">
        INDIC TRANSLATE AI &nbsp; • &nbsp; DEEP LEARNING PROJECT
        <br>
        Powered by AI4Bharat IndicTrans2
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 6. TRANSLATION WORKSPACE
# =========================================================

def translation_workspace():

    section_title(
        "Translation Workspace",
        "Enter your text, select the language direction and generate your translation."
    )

    direction = st.selectbox(
        "Translation direction",
        [
            "English → Telugu",
            "Telugu → English"
        ],
        key="professional_direction"
    )

    if direction == "English → Telugu":

        source_label = "English Input"
        target_label = "Telugu Output"
        placeholder = "Type or paste your English text here..."
        source_language = "English"
        target_language = "Telugu"

    else:

        source_label = "Telugu Input"
        target_label = "English Output"
        placeholder = "మీ తెలుగు వాక్యాన్ని ఇక్కడ నమోదు చేయండి..."
        source_language = "Telugu"
        target_language = "English"

    left, right = st.columns(2, gap="large")

    with left:

        st.markdown("""
        <div class="translation-panel">
            <div class="panel-heading">✎ &nbsp; Source Text</div>
            <div class="panel-caption">INPUT LANGUAGE</div>
        </div>
        """, unsafe_allow_html=True)

        source_text = st.text_area(
            source_label,
            placeholder=placeholder,
            height=210,
            label_visibility="collapsed",
            key="professional_source"
        )

    with right:

        st.markdown(f"""
        <div class="translation-panel">
            <div class="panel-heading">✦ &nbsp; Translated Text</div>
            <div class="panel-caption">{target_label.upper()}</div>
        </div>
        """, unsafe_allow_html=True)

        if "professional_output" not in st.session_state:
            st.session_state.professional_output = ""

        st.text_area(
            target_label,
            value=st.session_state.professional_output,
            height=210,
            disabled=True,
            label_visibility="collapsed",
            key="professional_output_display"
        )

    if st.button(
        "✦  Translate Now",
        use_container_width=True,
        key="professional_translate_button"
    ):

        if not source_text.strip():

            st.warning("Please enter text before translating.")

        else:

            try:

                with st.spinner(
                    "IndicTrans2 is processing your translation..."
                ):

                    if direction == "English → Telugu":

                        tokenizer, model, processor, device = (
                            get_en_te_model()
                        )

                        result = translate_english_to_telugu(
                            source_text,
                            tokenizer,
                            model,
                            processor,
                            device
                        )

                    else:

                        tokenizer, model, processor, device = (
                            get_te_en_model()
                        )

                        result = translate_telugu_to_english(
                            source_text,
                            tokenizer,
                            model,
                            processor,
                            device
                        )

                    st.session_state.professional_output = result

                    save_translation(
                        source_text,
                        result,
                        source_language,
                        target_language
                    )

                st.success("Translation completed successfully!")
                st.rerun()

            except Exception as error:

                st.error(f"Translation error: {error}")

    if st.session_state.professional_output:

        st.caption("Latest translation result")

        st.code(
            st.session_state.professional_output,
            language=None
        )


# =========================================================
# 7. SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("""
    <div class="brand">Indic<span>Translate</span></div>
    <div class="brand-caption">INTELLIGENT LANGUAGE TECHNOLOGY</div>
    """, unsafe_allow_html=True)

    st.write("")
    st.divider()

    st.markdown(
        "<div style='font-size:10px;color:#8195b9;letter-spacing:2px;font-weight:700;'>WORKSPACE</div>",
        unsafe_allow_html=True
    )

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Translation Studio",
            "Translation History",
            "Dataset Explorer",
            "Model Evaluation",
            "About Project"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown(
        "<div style='font-size:10px;color:#8195b9;letter-spacing:2px;font-weight:700;'>MODEL STATUS</div>",
        unsafe_allow_html=True
    )

    st.markdown("**IndicTrans2**")
    st.caption("Multilingual Transformer")

    st.markdown("**Language Pair**")
    st.caption("English ↔ Telugu")

    st.markdown("**Inference Device**")

    device_name = (
        "Apple Metal (MPS)"
        if torch.backends.mps.is_available()
        else "CPU"
    )

    st.caption(device_name)

    st.divider()
    st.caption("Deep Learning Project • 2026")


# =========================================================
# 8. TOP BAR
# =========================================================

st.markdown(f"""
<div class="topbar">
    <div class="topbar-left">
        Workspace &nbsp; / &nbsp; {html.escape(page)}
    </div>
    <div class="topbar-right">
        ● &nbsp; INDIC TRANSLATE AI
    </div>
</div>
""", unsafe_allow_html=True)


# =========================================================
# 9. OVERVIEW
# =========================================================

if page == "Overview":

    show_hero(
        "INTELLIGENT LANGUAGE TRANSLATION PLATFORM",
        "Break Language Barriers.",
        "A bidirectional English–Telugu translation platform built with AI4Bharat IndicTrans2 and multilingual Transformer technology."
    )

    total = get_total_translations()
    today = get_today_translations()

    dataset_counts = get_dataset_counts()
    total_samples = sum(dataset_counts.values())

    en_te_results = get_direction_results("English to Telugu")
    te_en_results = get_direction_results("Telugu to English")

    a, b, c, d = st.columns(4, gap="medium")

    with a:
        show_metric(
            "🌐",
            "Total Translations",
            f"{total:,}",
            "All-time translation records"
        )

    with b:
        show_metric(
            "⚡",
            "Today's Activity",
            f"{today:,}",
            "Translations completed today"
        )

    with c:
        show_metric(
            "📚",
            "Dataset Samples",
            f"{total_samples:,}",
            "Prepared sentence pairs"
        )

    with d:
        show_metric(
            "📊",
            "English → Telugu BLEU",
            en_te_results["bleu_score"] if en_te_results else "N/A",
            "Pretrained baseline"
        )

    st.write("")
    st.divider()

    section_title(
        "Model Evaluation Snapshot",
        "Saved baseline scores for both translation directions."
    )

    left, right = st.columns(2)

    with left:

        show_info_card(
            "English → Telugu",
            (
                f"BLEU: {en_te_results['bleu_score']} | "
                f"chrF: {en_te_results['chrf_score']}"
                if en_te_results else "Evaluation results unavailable."
            )
        )

    with right:

        show_info_card(
            "Telugu → English",
            (
                f"BLEU: {te_en_results['bleu_score']} | "
                f"chrF: {te_en_results['chrf_score']}"
                if te_en_results else "Evaluation results unavailable."
            )
        )

    st.divider()

    translation_workspace()

    st.divider()

    section_title(
        "Platform Overview",
        "Explore the core modules of the translation system."
    )

    a, b, c = st.columns(3, gap="medium")

    with a:
        show_info_card(
            "🌐 Translation Engine",
            "Bidirectional English and Telugu translation using pretrained IndicTrans2 checkpoints."
        )

    with b:
        show_info_card(
            "📚 Dataset Management",
            "Training, validation and testing data prepared from an AI4Bharat Samanantar sample."
        )

    with c:
        show_info_card(
            "📊 Model Evaluation",
            "BLEU and chrF metrics to measure translation quality against reference translations."
        )

    st.divider()

    section_title(
        "Recent Translation Activity",
        "Your latest translation records."
    )

    history = get_translation_history()

    if history:

        recent = pd.DataFrame(
            history[:5],
            columns=[
                "ID",
                "Source Text",
                "Translated Text",
                "Source Language",
                "Target Language",
                "Date"
            ]
        )

        st.dataframe(
            recent,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "Your recent translation activity will appear here."
        )

    show_footer()


# =========================================================
# 10. TRANSLATION STUDIO
# =========================================================

elif page == "Translation Studio":

    show_hero(
        "TRANSLATION WORKSPACE",
        "Translation Studio",
        "Translate sentences between English and Telugu using IndicTrans2."
    )

    translation_workspace()

    show_footer()


# =========================================================
# 11. TRANSLATION HISTORY
# =========================================================

elif page == "Translation History":

    show_hero(
        "ACTIVITY MANAGEMENT",
        "Translation History",
        "Search, review and export your previously completed translations."
    )

    history = get_translation_history()

    if history:

        df = pd.DataFrame(
            history,
            columns=[
                "ID",
                "Source Text",
                "Translated Text",
                "Source Language",
                "Target Language",
                "Date"
            ]
        )

        search = st.text_input(
            "Search your translations",
            placeholder="Enter a word or sentence..."
        )

        if search:

            matches = (
                df["Source Text"].astype(str).str.contains(
                    search, case=False, na=False
                )
                |
                df["Translated Text"].astype(str).str.contains(
                    search, case=False, na=False
                )
            )

            df = df[matches]

        section_title(
            "Translation Records",
            f"{len(df)} matching records"
        )

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "⬇  Export Translation History",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="indictranslate_history.csv",
            mime="text/csv"
        )

    else:

        show_info_card(
            "No records available",
            "Your completed translations will be automatically saved here."
        )

    show_footer()


# =========================================================
# 12. DATASET EXPLORER
# =========================================================

elif page == "Dataset Explorer":

    show_hero(
        "DATA MANAGEMENT",
        "Dataset Explorer",
        "Explore the prepared English–Telugu parallel dataset used in this project."
    )

    counts = get_dataset_counts()

    a, b, c = st.columns(3)

    with a:
        show_metric(
            "🧠",
            "Training Samples",
            f"{counts['Training']:,}",
            "80% of the dataset"
        )

    with b:
        show_metric(
            "🔍",
            "Validation Samples",
            f"{counts['Validation']:,}",
            "10% of the dataset"
        )

    with c:
        show_metric(
            "🧪",
            "Testing Samples",
            f"{counts['Testing']:,}",
            "10% of the dataset"
        )

    st.divider()

    section_title(
        "Dataset Distribution",
        "Actual row counts from your processed CSV files."
    )

    chart_df = pd.DataFrame({
        "Split": list(counts.keys()),
        "Sentence Pairs": list(counts.values())
    })

    if sum(counts.values()) > 0:

        st.bar_chart(
            chart_df,
            x="Split",
            y="Sentence Pairs"
        )

    else:

        st.warning("Processed dataset files were not found.")

    st.divider()

    section_title(
        "Dataset Preview",
        "Select a split to inspect its sentence pairs."
    )

    choice = st.selectbox(
        "Dataset split",
        ["Training", "Validation", "Testing"]
    )

    file_names = {
        "Training": "train.csv",
        "Validation": "validation.csv",
        "Testing": "test.csv"
    }

    selected_file = PROCESSED_DIR / file_names[choice]

    if selected_file.exists():

        try:

            preview = pd.read_csv(selected_file)

            st.dataframe(
                preview.head(20),
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "⬇  Download Dataset",
                data=selected_file.read_bytes(),
                file_name=file_names[choice],
                mime="text/csv"
            )

        except Exception as error:

            st.error(f"Unable to load dataset: {error}")

    else:

        st.warning("Selected dataset file is unavailable.")

    show_footer()


# =========================================================
# 13. MODEL EVALUATION
# =========================================================

elif page == "Model Evaluation":

    show_hero(
        "PERFORMANCE ANALYTICS",
        "Model Evaluation",
        "Measure translation quality using standard machine translation evaluation metrics."
    )

    en_te_results = get_direction_results("English to Telugu")
    te_en_results = get_direction_results("Telugu to English")

    if en_te_results and te_en_results:

        st.success("Both translation direction results loaded successfully.")

        section_title(
            "IndicTrans2 Baseline Performance",
            "Pretrained model evaluation using 1,000 test sentence pairs per direction."
        )

        st.markdown("### English → Telugu")

        a, b = st.columns(2)

        with a:
            show_metric(
                "📊",
                "BLEU Score",
                en_te_results["bleu_score"],
                "Word n-gram metric"
            )

        with b:
            show_metric(
                "🔤",
                "chrF Score",
                en_te_results["chrf_score"],
                "Character n-gram metric"
            )

        st.write("")

        st.markdown("### Telugu → English")

        c, d = st.columns(2)

        with c:
            show_metric(
                "📊",
                "BLEU Score",
                te_en_results["bleu_score"],
                "Word n-gram metric"
            )

        with d:
            show_metric(
                "🔤",
                "chrF Score",
                te_en_results["chrf_score"],
                "Character n-gram metric"
            )

        st.divider()

        section_title(
            "Metric Comparison",
            "Compare BLEU and chrF scores across both translation directions."
        )

        metric_df = pd.DataFrame({
            "Metric": ["BLEU", "chrF"],
            "English → Telugu": [
                en_te_results["bleu_score"],
                en_te_results["chrf_score"]
            ],
            "Telugu → English": [
                te_en_results["bleu_score"],
                te_en_results["chrf_score"]
            ]
        })

        st.bar_chart(
            metric_df,
            x="Metric",
            y=["English → Telugu", "Telugu → English"]
        )

        st.divider()

        section_title(
            "Experiment Details",
            "Information about the evaluation setup."
        )

        metadata_left, metadata_right = st.columns(2)

        with metadata_left:

            show_info_card(
                "Model",
                evaluation_results.get("model", "IndicTrans2")
            )

            show_info_card(
                "Evaluation Type",
                evaluation_results.get(
                    "evaluation_type",
                    "Pretrained model baseline"
                )
            )

        with metadata_right:

            show_info_card(
                "Fine-tuning Status",
                (
                    "Fine-tuned"
                    if evaluation_results.get("fine_tuned", False)
                    else "Pretrained model; not fine-tuned"
                )
            )

            show_info_card(
                "Test Sentences",
                (
                    f"{evaluation_results.get('test_sentences_per_direction', 1000):,} "
                    "per translation direction"
                )
            )

        st.info(
            "These scores represent the pretrained IndicTrans2 baseline evaluated against the project's test references. The model has not been fine-tuned on this project's dataset. Scores are specific to this test sample and evaluation setup."
        )

        if evaluation_results.get("evaluated_at"):

            st.caption(
                "Evaluation date: "
                + str(evaluation_results["evaluated_at"])
            )

    else:

        st.warning(
            "Both evaluation directions could not be loaded. Check experiments/evaluation_results.json and make sure it contains the results for both directions."
        )

    st.divider()

    section_title(
        "Understanding the Metrics",
        "The evaluation methods used in this project."
    )

    a, b = st.columns(2)

    with a:

        show_info_card(
            "BLEU",
            "BLEU measures modified word n-gram precision with a brevity penalty when comparing generated translations with reference translations."
        )

    with b:

        show_info_card(
            "chrF",
            "chrF measures character n-gram precision and recall. It is useful for morphologically rich languages such as Telugu."
        )

    show_footer()


# =========================================================
# 14. ABOUT PROJECT
# =========================================================

elif page == "About Project":

    show_hero(
        "PROJECT DOCUMENTATION",
        "About IndicTranslate AI",
        "Deep Learning Based Low-Resource Language Translation."
    )

    section_title("Project Overview")

    show_info_card(
        "Project Description",
        "IndicTranslate AI is a bidirectional English–Telugu translation platform built using AI4Bharat IndicTrans2, a multilingual Transformer-based translation model."
    )

    st.divider()

    section_title(
        "Technology Stack",
        "Frameworks and libraries used in implementation."
    )

    technologies = [
        "Python",
        "PyTorch",
        "Hugging Face Transformers",
        "IndicTransToolkit",
        "IndicTrans2",
        "Streamlit",
        "Pandas",
        "SacreBLEU",
        "SQLite"
    ]

    columns = st.columns(3)

    for index, technology in enumerate(technologies):

        with columns[index % 3]:

            show_info_card(
                "⚙  " + technology,
                "Project development technology"
            )

    st.divider()

    section_title(
        "System Architecture",
        "High-level architecture of the translation platform."
    )

    st.code("""
                   USER
                    |
                    v
             STREAMLIT DASHBOARD
                    |
                    v
             LANGUAGE SELECTION
                    |
           +--------+--------+
           |                 |
           v                 v
      ENGLISH TO          TELUGU TO
       TELUGU              ENGLISH
           |                 |
           v                 v
      INDIC-TRANS2        INDIC-TRANS2
       EN-INDIC            INDIC-EN
           |                 |
           +--------+--------+
                    |
                    v
             TRANSLATED OUTPUT
                    |
                    v
             SQLITE HISTORY

    DATASET: AI4BHARAT SAMANANTAR
    EVALUATION: BLEU AND chrF
    """, language="text")

    st.divider()

    section_title("Dataset and Model")

    show_info_card(
        "Dataset",
        "AI4Bharat Samanantar English–Telugu parallel corpus. This implementation uses a 10,000-pair sample split into 8,000 training, 1,000 validation and 1,000 testing pairs."
    )

    show_info_card(
        "Model",
        "AI4Bharat IndicTrans2 distilled multilingual Transformer checkpoints for English-to-Indic and Indic-to-English translation."
    )

    show_footer()
