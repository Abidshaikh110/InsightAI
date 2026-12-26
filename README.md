# InsightAI: AI Data Analyst

A Streamlit app for exploring CSV files and asking questions about them in plain English. A Groq-hosted model answers by calling a limited set of pandas tools. The app does not run Python code written by the model.

## Features

- CSV upload (up to 200 MB)
- Data overview and quality checks
- Interactive Plotly charts
- Natural-language questions answered through tool calling: dataset overview, aggregation, value counts and row filtering

## Tech stack

Python, Streamlit, pandas, Plotly, Groq API

## Setup

You need Python 3.10+ and a Groq API key.

```bash
git clone https://github.com/Abidshaikh110/InsightAI.git
cd InsightAI
python -m venv .venv
# Windows PowerShell:  .\.venv\Scripts\Activate.ps1
# macOS / Linux:       source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file in the project folder:

```
GROQ_API_KEY=your_key_here
# Optional
GROQ_MODEL=openai/gpt-oss-120b
```

Then run:

```bash
streamlit run app.py
```

Try it with the included `sample_sales.csv`.

## Privacy

Your CSV is processed by the app, but analysis results (which can include rows from your data) are sent to Groq. Do not upload sensitive data.

## Tests

```bash
python -m pytest -q
```

## Author

Abid Ali · [@Abidshaikh110](https://github.com/Abidshaikh110)
