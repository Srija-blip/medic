"""Generate a synthetic training dataset with 1000+ labeled rows."""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Dict, List

OUT_PATH = Path(__file__).parent / "data" / "training_dataset.csv"
RANDOM_SEED = 42
TARGET_ROWS = 1200

SCENARIOS: List[Dict[str, object]] = [
    {
        "diagnosis": "Upper Respiratory Infection",
        "symptoms": ["dry cough", "shortness of breath", "chest tightness", "runny nose", "sneezing", "wheezing"],
        "templates": [
            "I have had {symptoms} {duration} and it gets {severity} at night.",
            "{duration_cap}, I am dealing with {symptoms}.",
            "Patient reports {symptoms}; breathing feels worse in the evening {duration}.",
        ],
    },
    {
        "diagnosis": "Acute Gastroenteritis",
        "symptoms": ["abdominal cramps", "diarrhea", "bloating", "burning sensation", "vomiting", "blood in stool", "nausea", "loss of appetite"],
        "templates": [
            "I have had {symptoms} {duration} after meals and symptoms are {severity}.",
            "{duration_cap}, stomach problems include {symptoms}.",
            "Patient describes {symptoms} with GI discomfort {duration}.",
        ],
    },
    {
        "diagnosis": "Migraine Syndrome",
        "symptoms": ["migraine", "visual aura", "tingling", "numbness", "dizziness", "blurry vision", "headache", "nausea"],
        "templates": [
            "I experience {symptoms} {duration}, with episodes becoming {severity}.",
            "{duration_cap}, I have neurological complaints: {symptoms}.",
            "Patient states {symptoms}, especially during attacks {duration}.",
        ],
    },
    {
        "diagnosis": "Viral Syndrome",
        "symptoms": ["fatigue", "headache", "sore throat", "fever", "body aches", "loss of appetite", "nausea"],
        "templates": [
            "I have been feeling {symptoms} {duration} with overall {severity} discomfort.",
            "{duration_cap}, symptoms include {symptoms} and general weakness.",
            "Patient has {symptoms}; the illness feels {severity} {duration}.",
        ],
    },
]

DURATIONS = [
    "for 2 days",
    "for 3 days",
    "for 5 days",
    "for one week",
    "for two weeks",
    "for about 10 days",
    "since yesterday",
    "for the past month",
]

SEVERITIES = ["mild", "moderate", "severe", "persistent"]


def _join_symptoms(symptoms: List[str]) -> str:
    if len(symptoms) == 1:
        return symptoms[0]
    if len(symptoms) == 2:
        return f"{symptoms[0]} and {symptoms[1]}"
    return ", ".join(symptoms[:-1]) + f", and {symptoms[-1]}"


def build_rows(target_rows: int = TARGET_ROWS) -> List[Dict[str, str]]:
    random.seed(RANDOM_SEED)
    rows: List[Dict[str, str]] = []

    while len(rows) < target_rows:
        scenario = random.choice(SCENARIOS)
        symptom_pool = list(scenario["symptoms"])
        sample_size = random.randint(3, min(6, len(symptom_pool)))
        sample = sorted(random.sample(symptom_pool, sample_size))

        duration = random.choice(DURATIONS)
        severity = random.choice(SEVERITIES)
        template = random.choice(scenario["templates"])

        text = template.format(
            symptoms=_join_symptoms(sample),
            duration=duration,
            duration_cap=duration[0].upper() + duration[1:],
            severity=severity,
        )

        rows.append(
            {
                "text": text,
                "symptoms": "|".join(sample),
                "diagnosis": str(scenario["diagnosis"]),
            }
        )

    return rows


def write_dataset(rows: List[Dict[str, str]], out_path: Path = OUT_PATH) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "symptoms", "diagnosis"])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    generated_rows = build_rows(TARGET_ROWS)
    write_dataset(generated_rows)
    print(f"Generated {len(generated_rows)} rows at '{OUT_PATH}'.")
