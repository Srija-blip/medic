"""Fine-tuned LLM symptom extractor."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List

import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer

try:
    import torch
except Exception:  # pragma: no cover - runtime environment dependent
    torch = None

try:
    from peft import PeftConfig, PeftModel
except Exception:  # pragma: no cover - runtime environment dependent
    PeftConfig = None
    PeftModel = None

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
except Exception:  # pragma: no cover - runtime environment dependent
    AutoModelForCausalLM = None
    AutoTokenizer = None

ADAPTER_PATH = Path(__file__).parent / "models" / "llm_adapter"
LEGACY_MODEL_PATH = Path(__file__).parent / "models" / "symptom_model.joblib"

SYMPTOM_METADATA: Dict[str, Dict[str, str]] = {
    "fatigue": {"body_system": "General"},
    "headache": {"body_system": "Neurological"},
    "sore throat": {"body_system": "ENT"},
    "fever": {"body_system": "General"},
    "body aches": {"body_system": "Musculoskeletal"},
    "loss of appetite": {"body_system": "Gastrointestinal"},
    "nausea": {"body_system": "Gastrointestinal"},
    "dry cough": {"body_system": "Respiratory"},
    "shortness of breath": {"body_system": "Respiratory"},
    "chest tightness": {"body_system": "Respiratory"},
    "runny nose": {"body_system": "ENT"},
    "sneezing": {"body_system": "ENT"},
    "wheezing": {"body_system": "Respiratory"},
    "abdominal cramps": {"body_system": "Gastrointestinal"},
    "diarrhea": {"body_system": "Gastrointestinal"},
    "bloating": {"body_system": "Gastrointestinal"},
    "burning sensation": {"body_system": "Gastrointestinal"},
    "vomiting": {"body_system": "Gastrointestinal"},
    "blood in stool": {"body_system": "Gastrointestinal"},
    "migraine": {"body_system": "Neurological"},
    "visual aura": {"body_system": "Neurological"},
    "tingling": {"body_system": "Neurological"},
    "numbness": {"body_system": "Neurological"},
    "dizziness": {"body_system": "Neurological"},
    "blurry vision": {"body_system": "Ophthalmic"},
}

SYMPTOM_PATTERNS: Dict[str, str] = {
    "fatigue": r"fatigue|tired|exhausted",
    "headache": r"headache|head pain",
    "sore throat": r"sore throat|throat pain",
    "fever": r"fever|temperature|chills",
    "body aches": r"body ache|muscle ache|aches all over",
    "loss of appetite": r"loss of appetite|no appetite|reduced appetite",
    "nausea": r"nausea|nauseous",
    "dry cough": r"dry cough|persistent cough|cough",
    "shortness of breath": r"shortness of breath|breathless|cannot breathe",
    "chest tightness": r"chest tightness|tightness in my chest",
    "runny nose": r"runny nose",
    "sneezing": r"sneezing|sneeze",
    "wheezing": r"wheezing|wheeze",
    "abdominal cramps": r"abdominal cramp|stomach cramp|sharp cramps",
    "diarrhea": r"diarrhea|loose stool",
    "bloating": r"bloated|bloating",
    "burning sensation": r"burning sensation|burning pain",
    "vomiting": r"vomit|threw up|throwing up",
    "blood in stool": r"blood in stool|bloody stool",
    "migraine": r"migraine|terrible headache",
    "visual aura": r"flashing lights|aura",
    "tingling": r"tingling|pins and needles",
    "numbness": r"numb|numbness",
    "dizziness": r"dizzy|dizziness|lightheaded",
    "blurry vision": r"blurry vision|blurred vision",
}

DIAGNOSIS_MEDICATION_MAP = {
    "Upper Respiratory Infection": "Hydration and rest; discuss options like acetaminophen with a clinician.",
    "Acute Gastroenteritis": "Oral rehydration and bland diet; discuss antiemetic/antidiarrheal options with a clinician.",
    "Migraine Syndrome": "Rest in dark room; discuss NSAID/triptan options with a clinician.",
    "Viral Syndrome": "Fluids, rest, and fever control; speak to a clinician before medication use.",
}

_tokenizer = None
_model = None
_legacy_symptom_pipeline: Pipeline | None = None
_legacy_diagnosis_pipeline: Pipeline | None = None
_legacy_mlb: MultiLabelBinarizer | None = None


def load_finetuned_model(adapter_path: Path = ADAPTER_PATH) -> None:
    """Load LoRA fine-tuned adapter and base model for inference."""
    global _tokenizer, _model

    if torch is None or PeftConfig is None or PeftModel is None or AutoModelForCausalLM is None or AutoTokenizer is None:
        raise ImportError(
            "Fine-tuned LLM dependencies are missing. Install torch, transformers, and peft."
        )

    if not adapter_path.exists():
        raise FileNotFoundError(
            "Fine-tuned adapter not found. Run 'python train_model.py' first."
        )

    config = PeftConfig.from_pretrained(adapter_path)
    base_model = AutoModelForCausalLM.from_pretrained(
        config.base_model_name_or_path,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )
    _model = PeftModel.from_pretrained(base_model, adapter_path)
    _model.eval()

    _tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    if _tokenizer.pad_token is None:
        _tokenizer.pad_token = _tokenizer.eos_token


def _ensure_trained() -> None:
    if _model is None or _tokenizer is None:
        load_finetuned_model()


def _load_legacy_model(model_path: Path = LEGACY_MODEL_PATH) -> None:
    """Load legacy sklearn artifact for fallback inference."""
    global _legacy_symptom_pipeline, _legacy_diagnosis_pipeline, _legacy_mlb

    if not model_path.exists():
        raise FileNotFoundError(
            "No LLM adapter or legacy model found. Run 'python train_model.py' first."
        )

    artifact = joblib.load(model_path)
    _legacy_symptom_pipeline = artifact.get("symptom_pipeline")
    _legacy_diagnosis_pipeline = artifact.get("diagnosis_pipeline")
    _legacy_mlb = artifact.get("mlb")

    if _legacy_symptom_pipeline is None or _legacy_diagnosis_pipeline is None or _legacy_mlb is None:
        raise ValueError("Legacy model artifact is invalid. Re-run training.")


def _sentence_for_symptom(text: str, symptom: str) -> str:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    pattern = SYMPTOM_PATTERNS.get(symptom, re.escape(symptom))
    for sent in sentences:
        if re.search(pattern, sent, flags=re.IGNORECASE):
            return sent
    return text


def _infer_severity(text: str, symptom: str) -> str:
    sentence = _sentence_for_symptom(text, symptom).lower()
    if re.search(r"severe|terrible|intense|sharp|worst|unbearable", sentence):
        return "Severe"
    if re.search(r"moderate|persistent|constant|worse|frequent", sentence):
        return "Moderate"
    if re.search(r"mild|slight|occasional", sentence):
        return "Mild"
    return "Moderate"


def _extract_duration(text: str, symptom: str) -> str:
    sentence = _sentence_for_symptom(text, symptom)
    patterns = [
        r"for\s+the\s+past\s+\d+\s+(day|days|week|weeks|month|months)",
        r"for\s+about\s+\d+\s+(day|days|week|weeks|month|months)",
        r"for\s+\d+\s+(day|days|week|weeks|month|months)",
        r"since\s+yesterday",
        r"today",
        r"last\s+\w+",
    ]
    for pattern in patterns:
        match = re.search(pattern, sentence, flags=re.IGNORECASE)
        if match:
            return match.group(0)
    return "Not specified"


def _rule_detected_symptoms(text: str) -> List[str]:
    hits: List[str] = []
    for symptom, pattern in SYMPTOM_PATTERNS.items():
        if re.search(pattern, text, flags=re.IGNORECASE):
            hits.append(symptom)
    return hits


def _build_prompt(patient_text: str) -> str:
    return (
        "You are a medical symptom extraction assistant. "
        "Extract symptoms in the required markdown format.\n\n"
        f"Patient description:\n{patient_text}\n\n"
        "Response:\n"
    )


def _generate_from_llm(patient_text: str) -> str:
    assert _model is not None
    assert _tokenizer is not None

    prompt = _build_prompt(patient_text)
    inputs = _tokenizer(prompt, return_tensors="pt")
    if torch is not None and torch.cuda.is_available():
        inputs = {k: v.cuda() for k, v in inputs.items()}
        _model.cuda()

    assert torch is not None
    with torch.no_grad():
        generated = _model.generate(
            **inputs,
            max_new_tokens=512,
            temperature=0.1,
            do_sample=False,
            pad_token_id=_tokenizer.eos_token_id,
            eos_token_id=_tokenizer.eos_token_id,
        )

    prompt_len = inputs["input_ids"].shape[-1]
    new_tokens = generated[0][prompt_len:]
    result = _tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return result


def _legacy_predicted_symptoms(text: str) -> List[str]:
    assert _legacy_symptom_pipeline is not None
    assert _legacy_mlb is not None

    probabilities = _legacy_symptom_pipeline.predict_proba([text])[0]
    predicted = [
        label for label, prob in zip(_legacy_mlb.classes_, probabilities) if prob >= 0.35
    ]

    if not predicted:
        top_idx = probabilities.argsort()[-4:][::-1]
        predicted = [str(_legacy_mlb.classes_[i]) for i in top_idx if probabilities[i] >= 0.2]

    return sorted(set(predicted))


def _legacy_predict_diagnosis(text: str) -> str:
    assert _legacy_diagnosis_pipeline is not None
    return str(_legacy_diagnosis_pipeline.predict([text])[0])


def _format_markdown_result(text: str, symptoms: List[str], diagnosis: str) -> str:
    if not symptoms:
        return (
            "## Extracted Symptoms\n\n"
            "No symptoms could be reliably identified. Please provide more detail."
        )

    rows: List[str] = []
    for idx, symptom in enumerate(symptoms, start=1):
        body_system = SYMPTOM_METADATA.get(symptom, {}).get("body_system", "General")
        severity = _infer_severity(text, symptom)
        duration = _extract_duration(text, symptom)
        rows.append(
            f"| {idx} | {symptom.title()} | {body_system} | {severity} | {duration} |"
        )

    primary = ", ".join(symptoms[:3]) if symptoms else "Not available"
    recommendation = DIAGNOSIS_MEDICATION_MAP.get(
        diagnosis,
        "Supportive care and clinician evaluation are recommended.",
    )

    return (
        "## Extracted Symptoms\n\n"
        "| # | Symptom | Body System | Severity | Duration |\n"
        "|---|---------|-------------|----------|----------|\n"
        f"{'\n'.join(rows)}\n\n"
        "## Summary\n"
        f"- **Total symptoms identified:** {len(symptoms)}\n"
        f"- **Primary complaints:** {primary}\n"
        f"- **Recommendation:** Potential primary diagnosis is **{diagnosis}**. "
        f"{recommendation}\n\n"
        "DISCLAIMER: This extraction is for informational purposes only and does NOT constitute medical advice."
    )


def extract_symptoms(patient_text: str) -> str:
    """Extract symptoms from patient text using a fine-tuned LLM."""
    if not patient_text or not patient_text.strip():
        return "Error: Please provide a non-empty patient description."

    try:
        _ensure_trained()
        llm_output = _generate_from_llm(patient_text)

        # Keep a deterministic fallback in case the model output is malformed.
        if "## Extracted Symptoms" in llm_output and "## Summary" in llm_output:
            return llm_output
    except (FileNotFoundError, ImportError):
        # If LLM adapter is missing, use legacy saved sklearn model if present.
        _load_legacy_model()
        legacy_hits = _legacy_predicted_symptoms(patient_text)
        rule_hits = _rule_detected_symptoms(patient_text)
        combined_hits = sorted(set(legacy_hits + rule_hits))
        diagnosis = _legacy_predict_diagnosis(patient_text)
        return _format_markdown_result(patient_text, combined_hits, diagnosis)

    fallback_symptoms = sorted(set(_rule_detected_symptoms(patient_text)))
    fallback_diagnosis = "Viral Syndrome"
    return _format_markdown_result(patient_text, fallback_symptoms, fallback_diagnosis)
