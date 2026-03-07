"""Fine-tune a pretrained LLM (LoRA) for symptom extraction."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    default_data_collator,
)

DATASET_PATH = Path(__file__).parent / "data" / "training_dataset.csv"
MODEL_DIR = Path(__file__).parent / "models"
ADAPTER_DIR = MODEL_DIR / "llm_adapter"

DEFAULT_BASE_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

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

DIAGNOSIS_MEDICATION_MAP = {
    "Upper Respiratory Infection": "Hydration and rest; discuss options like acetaminophen with a clinician.",
    "Acute Gastroenteritis": "Oral rehydration and bland diet; discuss antiemetic/antidiarrheal options with a clinician.",
    "Migraine Syndrome": "Rest in dark room; discuss NSAID/triptan options with a clinician.",
    "Viral Syndrome": "Fluids, rest, and fever control; speak to a clinician before medication use.",
}


def load_dataset(path: Path = DATASET_PATH) -> Tuple[List[str], List[List[str]], List[str]]:
    if not path.exists():
        raise FileNotFoundError(f"Training dataset not found at {path}")

    texts: List[str] = []
    symptom_sets: List[List[str]] = []
    diagnoses: List[str] = []

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            text = (row.get("text") or "").strip()
            symptoms = [s.strip().lower() for s in (row.get("symptoms") or "").split("|") if s.strip()]
            diagnosis = (row.get("diagnosis") or "Viral Syndrome").strip()
            if text and symptoms:
                texts.append(text)
                symptom_sets.append(symptoms)
                diagnoses.append(diagnosis)

    if not texts:
        raise ValueError("Training dataset is empty or invalid.")

    return texts, symptom_sets, diagnoses


def _extract_duration(text: str) -> str:
    patterns = [
        r"for\s+the\s+past\s+\d+\s+(day|days|week|weeks|month|months)",
        r"for\s+about\s+\d+\s+(day|days|week|weeks|month|months)",
        r"for\s+\d+\s+(day|days|week|weeks|month|months)",
        r"for\s+one\s+(day|week|month)",
        r"for\s+two\s+(days|weeks|months)",
        r"since\s+yesterday",
        r"today",
        r"last\s+\w+",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(0)
    return "Not specified"


def _infer_severity(text: str) -> str:
    text_lower = text.lower()
    if re.search(r"severe|terrible|intense|sharp|worst|unbearable", text_lower):
        return "Severe"
    if re.search(r"moderate|persistent|constant|worse|frequent", text_lower):
        return "Moderate"
    if re.search(r"mild|slight|occasional", text_lower):
        return "Mild"
    return "Moderate"


def _format_target(text: str, symptoms: List[str], diagnosis: str) -> str:
    rows: List[str] = []
    duration = _extract_duration(text)
    severity = _infer_severity(text)

    for idx, symptom in enumerate(symptoms, start=1):
        body_system = SYMPTOM_METADATA.get(symptom, {}).get("body_system", "General")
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


def _build_prompt(patient_text: str) -> str:
    return (
        "You are a medical symptom extraction assistant. "
        "Extract symptoms in the required markdown format.\n\n"
        f"Patient description:\n{patient_text}\n\n"
        "Response:\n"
    )


def _build_training_records(texts: List[str], symptom_sets: List[List[str]], diagnoses: List[str]) -> List[Dict[str, str]]:
    records: List[Dict[str, str]] = []
    for text, symptoms, diagnosis in zip(texts, symptom_sets, diagnoses):
        records.append(
            {
                "prompt": _build_prompt(text),
                "target": _format_target(text, symptoms, diagnosis),
            }
        )
    return records


def _resolve_lora_target_modules(model: AutoModelForCausalLM) -> List[str]:
    """Pick LoRA target modules that exist for the selected architecture."""
    candidate_patterns = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "query_key_value",
        "c_attn",
        "c_proj",
    ]

    found: List[str] = []
    for name, _ in model.named_modules():
        leaf = name.split(".")[-1]
        for pattern in candidate_patterns:
            if leaf == pattern and pattern not in found:
                found.append(pattern)

    if found:
        return found

    # Last-resort fallback for unusual architectures.
    return ["c_attn", "c_proj"]


def fine_tune_and_save(
    dataset_path: Path = DATASET_PATH,
    adapter_dir: Path = ADAPTER_DIR,
    base_model: str = DEFAULT_BASE_MODEL,
    epochs: int = 1,
    learning_rate: float = 2e-4,
    batch_size: int = 1,
    grad_accum: int = 8,
    max_length: int = 768,
) -> Dict[str, object]:
    texts, symptom_sets, diagnoses = load_dataset(dataset_path)
    records = _build_training_records(texts, symptom_sets, diagnoses)

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )

    target_modules = _resolve_lora_target_modules(model)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_config)

    dataset = Dataset.from_list(records)

    def tokenize_row(row: Dict[str, str]) -> Dict[str, List[int]]:
        prompt_ids = tokenizer(
            row["prompt"],
            add_special_tokens=False,
            truncation=True,
            max_length=max_length,
        )["input_ids"]
        full_text = row["prompt"] + row["target"] + tokenizer.eos_token
        full_ids = tokenizer(
            full_text,
            add_special_tokens=False,
            truncation=True,
            max_length=max_length,
        )["input_ids"]

        prompt_len = min(len(prompt_ids), len(full_ids))
        labels = [-100] * prompt_len + full_ids[prompt_len:]

        return {
            "input_ids": full_ids,
            "attention_mask": [1] * len(full_ids),
            "labels": labels,
        }

    tokenized = dataset.map(tokenize_row, remove_columns=dataset.column_names)

    adapter_dir.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(adapter_dir / "checkpoints"),
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=learning_rate,
        num_train_epochs=epochs,
        logging_steps=20,
        save_strategy="epoch",
        report_to="none",
        fp16=torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized,
        data_collator=default_data_collator,
    )
    trainer.train()

    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    metadata = {
        "base_model": base_model,
        "dataset_rows": len(texts),
        "epochs": epochs,
        "learning_rate": learning_rate,
    }
    (adapter_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune a pretrained LLM on symptom dataset.")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL, help="Hugging Face model id to fine-tune.")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=768)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    artifact = fine_tune_and_save(
        base_model=args.base_model,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_length=args.max_length,
    )
    print(
        f"Fine-tuning complete. Saved adapter to '{ADAPTER_DIR}'. "
        f"Rows: {artifact['dataset_rows']}. Base model: {artifact['base_model']}."
    )