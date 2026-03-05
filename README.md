# Medical Symptom Extractor

Extract structured symptoms from free-text patient descriptions using Google Gemini (default: `gemini-2.5-flash`).

## Features

- Streamlit web app with sample patient inputs
- Symptom extraction with body system, severity, and duration
- Uses environment variable (`GEMINI_API_KEY`) from `.env`

## Local Setup

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Create your local env file from template:

```bash
copy .env.example .env
```

3. Open `.env` and set:

```env
GEMINI_API_KEY=your_real_api_key
```

4. Run:

```bash
streamlit run app.py
```

## GitHub Push Checklist

1. Initialize git (if not already):

```bash
git init
git add .
git commit -m "Initial commit"
```

2. Ensure secrets are not committed:

- `.env` is ignored by `.gitignore`
- Use `.env.example` for sharing config format

3. If `.env` was ever staged/tracked, untrack it once:

```bash
git rm --cached .env
git commit -m "Stop tracking .env"
```

4. Push to GitHub:

```bash
git branch -M main
git remote add origin <your-repo-url>
git push -u origin main
```

## Deployment

### Streamlit Community Cloud (recommended)

1. Push this repo to GitHub.
2. In Streamlit Community Cloud, create a new app from your repo.
3. Set the entry file to `app.py`.
4. Add secret in app settings:

```toml
GEMINI_API_KEY="your_real_api_key"
```

5. Deploy.

### Render (alternative)

- Build command:

```bash
pip install -r requirements.txt
```

- Start command:

```bash
streamlit run app.py --server.port $PORT --server.address 0.0.0.0
```

- Add env var in Render dashboard: `GEMINI_API_KEY`

## Project Structure

```
medical-symptom-extractor/
├── app.py
├── extractor.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Disclaimer

For educational and informational purposes only. This tool does not provide medical advice, diagnosis, or treatment.
