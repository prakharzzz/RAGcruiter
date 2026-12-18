# RAGcruiter

AI-powered recruitment assistant built with Python 3.11 and FastAPI.

## Architecture

- **Runtime**: Python 3.11 + FastAPI
- **API Versioning**: Versioned routes mounted under `/api/v1` via `backend/api/v1/router.py`
- **Service Layer**: Route handlers delegate to `backend/services/` to keep HTTP handlers thin
- **Error Handling**: Centralized exception handlers in `backend/core/exceptions.py` returning a consistent JSON envelope without leaking internal details
- **Logging**: Structured logging in `backend/core/logging.py` with configurable `LOG_LEVEL` and automatic redaction of secrets and candidate emails
- **Configuration**: Pydantic Settings in `backend/core/config.py` with FastAPI dependency injection (`get_settings`) for easy test overrides
- **LLM Providers**: Hosted open-weight model APIs only — Groq (primary) with OpenRouter (fallback)
- **No Local Inference**: No Ollama or local LLM inference

## Project Structure

```text
backend/
  api/
    v1/
      endpoints/
        health.py   # Versioned health check route
      router.py     # Aggregates v1 endpoint routers
  core/
    config.py       # Pydantic Settings & environment configuration
    exceptions.py   # Centralized exception types & HTTP error handlers
    logging.py      # Structured logging & secret/PII redaction filter
  models/
    common.py       # Shared response & error schemas
  services/
    health_service.py # Health & metadata service helpers
  ingestion/        # Resume & JD parsing pipelines
  rag/              # Retrieval-Augmented Generation components
  matching/         # Candidate-to-job matching logic
  interview/        # Interview question generation & evaluation
  database/         # Persistence layer
  main.py           # FastAPI app factory (`create_app`) & entrypoint
tests/              # Pytest test suite
uploads/            # Local upload storage (ignored by Git)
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

### API Routes

| Method | Path             | Description                        |
| ------ | ---------------- | ---------------------------------- |
| `GET`  | `/`              | Service metadata & docs link       |
| `GET`  | `/health`        | Root health check (preserved)      |
| `GET`  | `/api/v1/health` | Versioned v1 health check          |
| `GET`  | `/docs`          | Swagger UI documentation           |
| `GET`  | `/redoc`         | ReDoc documentation                |

### Standard Error Response

All HTTP, validation, and unhandled errors return a consistent JSON structure:

```json
{
  "success": false,
  "error": {
    "code": "not_found",
    "message": "Not Found",
    "status_code": 404,
    "details": null
  }
}
```

## Running Tests

```bash
pytest -v
```
