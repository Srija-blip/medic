"""Evaluate symptom and diagnosis models on a holdout split."""

from __future__ import annotations

import argparse
from typing import Dict, List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer

from train_model import DATASET_PATH, load_dataset


def _predict_with_threshold(
    pipeline: Pipeline,
    mlb: MultiLabelBinarizer,
    texts: List[str],
    threshold: float,
) -> np.ndarray:
    probabilities = pipeline.predict_proba(texts)
    binary = (probabilities >= threshold).astype(int)

    # Ensure at least one label per sample so metrics are meaningful.
    for idx in range(binary.shape[0]):
        if binary[idx].sum() == 0:
            top_label_idx = int(np.argmax(probabilities[idx]))
            binary[idx, top_label_idx] = 1

    return binary


def evaluate(test_size: float = 0.2, random_state: int = 42, threshold: float = 0.35) -> Dict[str, float]:
    texts, symptom_sets, diagnoses = load_dataset(DATASET_PATH)

    X_train, X_test, y_sym_train, y_sym_test, y_diag_train, y_diag_test = train_test_split(
        texts,
        symptom_sets,
        diagnoses,
        test_size=test_size,
        random_state=random_state,
        stratify=diagnoses,
    )

    mlb = MultiLabelBinarizer()
    y_train_bin = mlb.fit_transform(y_sym_train)
    y_test_bin = mlb.transform(y_sym_test)

    symptom_pipeline = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, lowercase=True)),
            ("clf", OneVsRestClassifier(LogisticRegression(max_iter=2000))),
        ]
    )
    symptom_pipeline.fit(X_train, y_train_bin)

    y_pred_bin = _predict_with_threshold(symptom_pipeline, mlb, X_test, threshold)

    diagnosis_pipeline = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, lowercase=True)),
            ("clf", LogisticRegression(max_iter=2000)),
        ]
    )
    diagnosis_pipeline.fit(X_train, y_diag_train)
    y_diag_pred = diagnosis_pipeline.predict(X_test)

    metrics = {
        "symptom_precision_micro": precision_score(y_test_bin, y_pred_bin, average="micro", zero_division=0),
        "symptom_recall_micro": recall_score(y_test_bin, y_pred_bin, average="micro", zero_division=0),
        "symptom_f1_micro": f1_score(y_test_bin, y_pred_bin, average="micro", zero_division=0),
        "symptom_precision_macro": precision_score(y_test_bin, y_pred_bin, average="macro", zero_division=0),
        "symptom_recall_macro": recall_score(y_test_bin, y_pred_bin, average="macro", zero_division=0),
        "symptom_f1_macro": f1_score(y_test_bin, y_pred_bin, average="macro", zero_division=0),
        "symptom_subset_accuracy": accuracy_score(y_test_bin, y_pred_bin),
        "symptom_hamming_loss": hamming_loss(y_test_bin, y_pred_bin),
        "diagnosis_accuracy": accuracy_score(y_diag_test, y_diag_pred),
    }

    print("=== Holdout Evaluation ===")
    print(f"Rows: {len(texts)}")
    print(f"Train/Test: {len(X_train)}/{len(X_test)}")
    print(f"Threshold: {threshold}")
    print()

    print("Symptom Extraction Metrics")
    print(f"- Micro Precision: {metrics['symptom_precision_micro']:.4f}")
    print(f"- Micro Recall:    {metrics['symptom_recall_micro']:.4f}")
    print(f"- Micro F1:        {metrics['symptom_f1_micro']:.4f}")
    print(f"- Macro Precision: {metrics['symptom_precision_macro']:.4f}")
    print(f"- Macro Recall:    {metrics['symptom_recall_macro']:.4f}")
    print(f"- Macro F1:        {metrics['symptom_f1_macro']:.4f}")
    print(f"- Subset Accuracy: {metrics['symptom_subset_accuracy']:.4f}")
    print(f"- Hamming Loss:    {metrics['symptom_hamming_loss']:.4f}")
    print()

    print("Diagnosis Metrics")
    print(f"- Accuracy:        {metrics['diagnosis_accuracy']:.4f}")
    print()

    print("Diagnosis Classification Report")
    print(classification_report(y_diag_test, y_diag_pred, zero_division=0))

    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate model quality on a holdout split.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Fraction used for holdout test set (default: 0.2).")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed for split reproducibility.")
    parser.add_argument("--threshold", type=float, default=0.35, help="Probability threshold for symptom labels.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(test_size=args.test_size, random_state=args.random_state, threshold=args.threshold)
