# RAGcruiter

AI-powered recruitment assistant built with Python 3.11 and FastAPI.

## Architecture

- **Runtime**: Python 3.11 + FastAPI
- **LLM Providers**: Hosted open-weight model APIs only — Groq (primary) with OpenRouter (fallback)
- **No Local Inference**: No Ollama or local LLM inference

## Project Structure

```text
backend/
  api/          # API route handlers
  core/         # Configuration and shared utilities
  models/       # Pydantic schemas and domain models
  services/     # Business logic and external integrations
  ingestion/    # Resume & JD parsing pipelines
  rag/          # Retrieval-Augmented Generation components
  matching/     # Candidate-to-job matching logic
  interview/    # Interview question generation & evaluation
  database/     # Persistence layer
tests/          # Pytest test suite
uploads/        # Local upload storage (ignored by Git)
  resumes/
  job_descriptions/
```

## Setup

1. Create and activate a Python 3.11 virtual environment (optional if using system Python 3.11):

   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Configure environment variables:

   ```bash
   cp .env.example .env
   ```

   Fill in `GROQ_API_KEY` and `OPENROUTER_API_KEY` in `.env` (never commit `.env`).

## Running the Server

```bash
uvicorn backend.main:app --reload
```

- Root endpoint: `http://127.0.0.1:8000/`
- Health check: `http://127.0.0.1:8000/health`
- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

## Running Tests

```bash
pytest
```
