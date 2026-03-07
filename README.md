# Medical Symptom Extractor

Extract structured symptoms from free-text patient descriptions using a fine-tuned LLM adapter trained on a CSV dataset.

## Features

- Streamlit web app with sample patient inputs
- LoRA fine-tuning on an existing pretrained LLM
- Local inference from saved adapter (no external API key required)
- Structured output with body system, severity, and duration

## Local Setup

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Generate a large training dataset (1200 rows by default):

```bash
python generate_dataset.py
```

3. Train and save the model artifact:

```bash
python train_model.py
```

Optional training parameters:

```bash
python train_model.py --base-model sshleifer/tiny-gpt2 --epochs 1 --learning-rate 2e-4
```

4. Run the app:

```bash
streamlit run app.py
```

Inference loads from `models/llm_adapter/`.

## CLI Inference

Run inference from terminal without Streamlit:

```bash
python inference_llm.py --use-sample
```

Or pass custom text:

```bash
python inference_llm.py --text "I have fever and headache for 3 days with nausea."
```

## Dataset Format

The training file is `data/training_dataset.csv` with these columns:

- `text`: patient narrative
- `symptoms`: pipe-separated labels, for example `fatigue|headache|fever`
- `diagnosis`: coarse training label used for recommendation text

You can expand this file with your own labeled cases, then restart the app to retrain.

## Training Workflow

- `generate_dataset.py`: creates synthetic labeled data (>= 1000 rows).
- `train_model.py`: fine-tunes a pretrained LLM with LoRA and saves adapter files in `models/llm_adapter/`.
- `extractor.py`: loads the fine-tuned adapter for generation.

## Evaluation

Run classical holdout evaluation (baseline script) with precision/recall/F1 and diagnosis accuracy:

```bash
python evaluate.py
```

Optional flags:

- `--test-size 0.2`
- `--random-state 42`
- `--threshold 0.35`

## Project Structure

```
medical-symptom-extractor/
├── app.py
├── extractor.py
├── inference_llm.py
├── evaluate.py
├── generate_dataset.py
├── train_model.py
├── requirements.txt
├── data/
│   └── training_dataset.csv
├── models/
│   └── llm_adapter/
└── README.md
```

## Disclaimer

For educational and informational purposes only. This tool does not provide medical advice, diagnosis, or treatment.
