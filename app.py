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

st.set_page_config(
    page_title="Medical Symptom Extractor",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@500;700;800&family=IBM+Plex+Mono:wght@500&display=swap');

:root {
    --bg-0: #091018;
    --bg-1: #0f1a26;
    --bg-2: #142231;
    --ink-1: #e6f1ff;
    --ink-2: #9bb0c6;
    --brand: #38bdf8;
    --brand-2: #2dd4bf;
    --line: #223447;
}

[data-testid="stSidebar"],
[data-testid="collapsedControl"] {
    display: none;
}

.stApp {
    background:
        radial-gradient(1200px 500px at 100% -10%, rgba(56, 189, 248, 0.16) 0%, transparent 65%),
        radial-gradient(1000px 450px at -10% -10%, rgba(45, 212, 191, 0.14) 0%, transparent 62%),
        var(--bg-0);
}

section.main > div {
    padding-top: 1.2rem;
}

html, body, [class*="css"] {
    font-family: "Manrope", "Segoe UI", sans-serif;
    color: var(--ink-1);
}

.hero {
    background: linear-gradient(135deg, rgba(15, 26, 38, 0.95) 0%, rgba(20, 34, 49, 0.96) 100%);
    border: 1px solid var(--line);
    border-radius: 18px;
    padding: 1.2rem;
    box-shadow: 0 16px 34px rgba(2, 8, 23, 0.42);
}

.hero h1 {
    margin: 0;
    color: var(--ink-1);
    font-size: 2rem;
    line-height: 1.2;
    font-weight: 800;
    letter-spacing: -0.02em;
}

.hero p {
    margin: 0.5rem 0 0 0;
    color: var(--ink-2);
    font-size: 1rem;
}

.panel {
    background: var(--bg-1);
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 1rem;
    box-shadow: 0 10px 24px rgba(2, 8, 23, 0.28);
}

.panel h3 {
    margin: 0 0 0.7rem 0;
    color: var(--ink-1);
    font-size: 1.05rem;
}

.foot-note {
    color: var(--ink-2);
    font-size: 0.86rem;
}

.meta {
    margin-top: 0.7rem;
    color: var(--ink-2);
    font-family: "IBM Plex Mono", monospace;
    font-size: 0.8rem;
}

div[data-testid="stTextArea"] textarea {
    background: var(--bg-2);
    color: var(--ink-1);
    border: 1px solid var(--line);
}

div[data-testid="stSelectbox"] > div {
    background: var(--bg-2);
    border: 1px solid var(--line);
}

.stButton > button {
    border-radius: 10px;
    border: 1px solid var(--line);
}

@media (max-width: 900px) {
    .hero h1 {
        font-size: 1.55rem;
    }
}
</style>
""",
    unsafe_allow_html=True,
)

if "patient_text" not in st.session_state:
    st.session_state.patient_text = ""
if "result" not in st.session_state:
    st.session_state.result = ""

st.markdown(
    """
<div class="hero">
    <h1>Medic AI</h1>
</div>
""",
    unsafe_allow_html=True,
)

st.write("")
left_col, right_col = st.columns([1.05, 1.0], gap="large")

with left_col:
    st.markdown('<div class="panel"><h3>Patient Intake</h3></div>', unsafe_allow_html=True)
    with st.form("extract_form", clear_on_submit=False):
        sample = st.selectbox("Load sample case", list(SAMPLE_INPUTS.keys()))
        if sample != "Select a sample...":
            st.session_state.patient_text = SAMPLE_INPUTS[sample]

        st.text_area(
            "Patient description",
            key="patient_text",
            height=320,
            placeholder=(
                "Describe symptoms, severity, and duration. "
                "Example: Persistent headache for 6 days with nausea and mild blurred vision."
            ),
        )

        analyze_btn = st.form_submit_button("Extract Symptoms", type="primary", use_container_width=True)


with right_col:
    st.markdown('<div class="panel"><h3>Diagnostic Summary</h3></div>', unsafe_allow_html=True)

    if analyze_btn:
        if not _api_ready:
            st.error("API key not configured. Add GEMINI_API_KEY to your environment.")
        elif not st.session_state.patient_text.strip():
            st.warning("Please enter a patient description before extraction.")
        else:
            with st.spinner("Analyzing patient description..."):
                try:
                    result = extract_symptoms(st.session_state.patient_text)
                    st.session_state.result = result or ""
                except Exception as exc:
                    st.session_state.result = ""
                    st.error(f"Error during analysis: {exc}")

    if st.session_state.result:
        st.markdown(st.session_state.result)
    else:
        st.info("Results will appear here after you run an extraction.")
