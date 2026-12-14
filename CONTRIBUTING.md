# Contributing to SynthForge

Thank you for your interest in contributing to SynthForge!

## Development Setup

```bash
git clone https://github.com/waybe123/SynthForge.git
cd SynthForge
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -e ".[all,dev]"
```

## Quality Checks

Before opening a pull request, run:

```bash
ruff check src tests
pytest --cov=synthforge --cov-report=term-missing
```

All code and documentation must be in English, include type hints, avoid pickle-based serialization, and uphold strict train/test leakage separation.
