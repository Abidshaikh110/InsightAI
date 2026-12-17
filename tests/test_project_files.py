
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_required_project_files_exist():
    for filename in ("app.py", "README.md", "requirements.txt", "sample_sales.csv"):
        assert (ROOT / filename).is_file()


def test_model_default_is_not_placeholder():
    source = (ROOT / "app.py").read_text(encoding="utf-8")

    assert "gpt-6-luna" not in source
    assert "GROQ_MODEL" in source
    assert "openai/gpt-oss-120b" in source
    assert "OPENAI_API_KEY" not in source


def test_tool_call_limit_counts_calls():
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "tool_calls_used += 1" in source
    assert "for _ in range(MAX_TOOL_CALLS)" not in source
