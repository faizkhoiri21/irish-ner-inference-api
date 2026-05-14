# Irish NER Inference API

A FastAPI-based microservice for Named Entity Recognition (NER) using the [khoirif/xlm-roberta-base-indonesian-ner](https://huggingface.co/khoirif/xlm-roberta-base-indonesian-ner) model from Hugging Face. The service provides endpoints for health checks and NER predictions, with robust input validation, structured responses, and modular code organization.

## Stack

- **Python 3.12**
- **FastAPI** for the web API
- **Transformers** (Hugging Face) for model loading and inference
- **Pandas** for result formatting and postprocessing
- **Uvicorn** as the ASGI server
- **Docker** and **Docker Compose** for containerization (CPU & GPU support)
- **uv** for fast dependency management (optional)

## Model

- **Model:** `khoirif/xlm-roberta-base-indonesian-ner`
- **Task:** Named Entity Recognition (NER) for Irish language text
- **Source:** [Hugging Face Model Card](https://huggingface.co/khoirif/xlm-roberta-base-indonesian-ner)

## Project Structure

| File | Purpose |
| ---- | ------- |
| `app.py` | Main FastAPI app. Handles request routing, model loading, and integrates inference and postprocessing. |
| `constant.py` | Contains reusable message strings for API responses. |
| `inference.py` | Provides chunking and inference helpers to efficiently run NER on long texts. |
| `postprocessors.py` | Cleans and deduplicates model outputs, ensuring high-quality NER results for downstream use. |
| `models.py` | Pydantic models for request/response schemas. |
| `locustfile.py` | Load testing configuration using Locust to benchmark API performance, concurrency handling, latency, and throughput under simulated user traffic. |
| `requirements.txt` | Python dependencies (CPU or GPU, Hugging Face, FastAPI, etc.). |
| `Dockerfile`, `Dockerfile.Gpu` | Docker build files for CPU and GPU environments. |
| `docker-compose.yml`, `docker-compose.gpu.yml` | Docker Compose files for orchestrating the service (CPU/GPU). |
| `.env` | Environment variable configuration. |

## Setup

```bash
uv venv --python 3.12.0
source .venv/bin/activate
uv pip install -r requirements.txt
```

> **Tip:** Set `USE_DUMMY_PIPELINE=1` before starting the app if you only need to validate the API surface without loading the Hugging Face model.

## Running the API

**Locally:**
```bash
python -m uvicorn app:app --host 0.0.0.0 --port 8000
```

**With Docker Compose (CPU):**
```bash
docker compose up --build --no-cache
```

## Example Requests

Health check:
```bash
curl -s http://localhost:8000/health
```

Prediction:
```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Gubernur Jawa Barat meresmikan proyek senilai Rp 10 miliar."}'
```

## Environment Variables

| Name | Default | Description |
| ---- | ------- | ----------- |
| `USE_DUMMY_PIPELINE` | `0` | When set to `1`, loads a lightweight stub pipeline instead of the Hugging Face model (for fast tests or offline development). |
| `MODEL_ID` | `khoirif/xlm-roberta-base-indonesian-ner` | Hugging Face model ID to use for NER. |
| `MODEL_DIR` | `saved_model` | Local directory to cache/download the model. |

## Response Schema

All endpoints respond with the following envelope:

```json
{
  "entities": [
    {
      "label": "ORG",
      "text": "Teastas",
      "score": 0.98,
      "start": 0,
      "end": 7
    }
  ],
  "count": 1
}
```

The `data` field is `null` for responses that do not include a payload (e.g., validation errors).

---