"""Run symptom extraction from the terminal using the fine-tuned LLM adapter."""

from __future__ import annotations

import argparse
from pathlib import Path

from extractor import extract_symptoms

DEFAULT_SAMPLE = (
    "I have had a persistent dry cough for one week with chest tightness, "
    "shortness of breath, and occasional wheezing."
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run medical symptom extraction from the command line."
    )
    parser.add_argument(
        "--text",
        type=str,
        default="",
        help="Patient description text to analyze.",
    )
    parser.add_argument(
        "--input-file",
        type=str,
        default="",
        help="Path to a text file containing patient description.",
    )
    parser.add_argument(
        "--use-sample",
        action="store_true",
        help="Use built-in sample text when no input is provided.",
    )
    return parser.parse_args()


def _resolve_text(args: argparse.Namespace) -> str:
    if args.text.strip():
        return args.text.strip()

    if args.input_file.strip():
        path = Path(args.input_file)
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")
        return path.read_text(encoding="utf-8").strip()

    if args.use_sample:
        return DEFAULT_SAMPLE

    raise ValueError("Provide --text, --input-file, or --use-sample.")


def main() -> None:
    args = _parse_args()
    patient_text = _resolve_text(args)
    result = extract_symptoms(patient_text)
    print(result)


if __name__ == "__main__":
    main()
