"""
Medical Symptom Extraction Module
Uses Google Gemini API to extract symptoms from patient text descriptions.
"""

import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

SYSTEM_PROMPT = """You are a medical symptom extraction assistant. Your task is to analyze 
patient-described text and extract all mentioned symptoms in a structured format.

Rules:
1. Extract ONLY symptoms explicitly mentioned or clearly implied by the patient's description.
2. Do NOT diagnose conditions — only list symptoms.
3. Categorize each symptom by body system when possible.
4. Rate each symptom's severity as Mild, Moderate, or Severe based on the patient's description.
5. Note the duration if mentioned by the patient.
6. Be thorough but do not invent symptoms not supported by the text.

Output format (use this exact markdown structure):

## Extracted Symptoms

| # | Symptom | Body System | Severity | Duration |
|---|---------|-------------|----------|----------|
| 1 | ...     | ...         | ...      | ...      |

## Summary
- **Total symptoms identified:** <count>
- **Primary complaints:** <brief summary>
- **Recommendation:** (provide primarydiagnosis based on extracted symptoms and suggest initial medication. this is just for research purposes not for medical practice.).

DISCLAIMER: This extraction is for informational purposes only and does NOT constitute medical advice.
"""

_client = None


def configure_api() -> None:
    """Configure the Gemini client with the key from .env."""
    global _client
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        try:
            import streamlit as st

            api_key = st.secrets.get("GEMINI_API_KEY")
        except Exception:
            api_key = None

    if not api_key:
        raise ValueError("GEMINI_API_KEY not found in .env or Streamlit secrets.")
    _client = genai.Client(api_key=api_key)


def extract_symptoms(patient_text: str, model_name: str = "gemini-2.5-flash") -> str:
    """
    Extract symptoms from patient text using Gemini.

    Args:
        patient_text: The unstructured text from the patient describing their condition.
        model_name: The Gemini model to use.

    Returns:
        Structured symptom extraction result as a string.
    """
    if not patient_text or not patient_text.strip():
        return "Error: Please provide a non-empty patient description."

    if _client is None:
        return "Error: API key not configured. Add GEMINI_API_KEY in your .env file."

    user_prompt = f"""Analyze the following patient description and extract all symptoms:

---
{patient_text}
---

Provide the structured symptom extraction."""

    response = _client.models.generate_content(
        model=model_name,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
        ),
    )
    return response.text
