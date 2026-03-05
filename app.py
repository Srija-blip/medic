"""
Medical Symptom Extractor — Streamlit Web App
"""

import streamlit as st
from extractor import configure_api, extract_symptoms

# Configure API key from .env on startup
try:
    configure_api()
    _api_ready = True
except ValueError as e:
    _api_ready = False
    _api_error = str(e)

SAMPLE_INPUTS = {
    "Select a sample...": "",
    "General Illness": (
        "I've been feeling really tired for the past two weeks. I have a constant headache "
        "that won't go away, and my throat has been sore for about three days. I also noticed "
        "some mild fever in the evenings, around 99-100°F. My body aches all over, especially "
        "my back and legs. I've lost my appetite and feel nauseous after eating."
    ),
    "Respiratory Complaints": (
        "I've had a persistent dry cough for about 10 days now. It gets worse at night and "
        "sometimes I wake up short of breath. There's a tightness in my chest, especially when "
        "I try to take deep breaths. I also have a runny nose and keep sneezing. Yesterday I "
        "noticed some wheezing sounds when I breathe."
    ),
    "Gastrointestinal Issues": (
        "My stomach has been bothering me for the last week. I get sharp cramps after eating, "
        "especially on the right side. I've had diarrhea almost every day, sometimes 4-5 times. "
        "I feel bloated constantly and there's a burning sensation in my upper abdomen. I also "
        "threw up twice yesterday and noticed some blood in my stool this morning."
    ),
    "Neurological Symptoms": (
        "I've been having terrible migraines for the past month, about 3-4 times a week. "
        "The pain is usually on the left side and I see flashing lights before it starts. "
        "My hands have been tingling and sometimes go numb, especially at night. I've also "
        "been feeling dizzy when I stand up quickly and my vision gets blurry occasionally."
    ),
}

# --- Page Config ---
st.set_page_config(
    page_title="Medical Symptom Extractor",
    page_icon="🩺",
    layout="wide",
)

st.title("🩺 Medical Symptom Extractor")
st.markdown(
    "Extract structured symptoms from free-text patient descriptions using **Google Gemini AI**."
)

# --- Sidebar ---
with st.sidebar:
    st.header("⚙️ Configuration")
    if _api_ready:
        st.success("Gemini API key loaded from .env")
    else:
        st.error(_api_error)
    st.markdown("---")
    st.caption(
        "⚠️ **Disclaimer:** This tool is for educational/informational purposes only. "
        "It does NOT provide medical advice or diagnosis."
    )

# --- Main Area ---
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📝 Patient Description")

    sample = st.selectbox("Load a sample input:", list(SAMPLE_INPUTS.keys()))
    prefill = SAMPLE_INPUTS[sample]

    patient_text = st.text_area(
        "Enter the patient's description of their condition:",
        value=prefill,
        height=300,
        placeholder="e.g., I've been having headaches for the past week, along with nausea and blurred vision...",
    )

    analyze_btn = st.button("🔍 Extract Symptoms", type="primary", use_container_width=True)

with col2:
    st.subheader("📋 Extracted Symptoms")

    if analyze_btn:
        if not _api_ready:
            st.error("Gemini API key not configured. Add GEMINI_API_KEY to your .env file.")
        elif not patient_text.strip():
            st.warning("Please enter a patient description.")
        else:
            with st.spinner("Analyzing patient description with Gemini 2.5 Flash..."):
                try:
                    result = extract_symptoms(patient_text)
                    st.markdown(result)
                except Exception as exc:
                    st.error(f"Error during analysis: {exc}")
    else:
        st.info("Enter a patient description and click **Extract Symptoms** to begin.")
