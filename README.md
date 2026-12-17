# InsightAI — AI Data Analyst Agent

A Streamlit application for exploring CSV datasets and asking questions in natural language. It uses the OpenAI Responses API and a limited set of allowlisted pandas tools. The app does not execute model-generated Python code.

## Requirements
- Python 3.10+
- An OpenAI API key with API access
- Internet access for model requests

## Run locally
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Enter your API key in the sidebar, upload a CSV, and ask a question. You may alternatively set `OPENAI_API_KEY` and `OPENAI_MODEL` as environment variables.

## Included analysis tools
- Dataset overview, missing values, and numeric summaries
- Full-data count, sum, mean, median, minimum, maximum, and distinct count
- Grouped aggregations and most frequent values
- Filtered row searches with supported comparisons

Filtered output is limited to 100 rows; grouped results are limited to 100 groups. The CSV is processed locally, while selected analysis results are sent to the model to formulate an answer. Avoid uploading sensitive data unless you are comfortable sending those results to the API provider.

## Sample data
`sample_sales.csv` is included for a quick test.
