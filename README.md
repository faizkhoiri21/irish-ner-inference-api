# Irish NER Inference API

FastAPI service that exposes a simple health check and a Named Entity Recognition (NER) prediction endpoint backed by the `tlabdev/ner-irish-roberta-base` model from Hugging Face.

## Features

- Predict endpoint with input validation, structured responses, and logging.
- Health endpoint for quick diagnostics.
- Consistent JSON envelopes: `code`, `message`, `errors`, and optional `data` payloads.
- Configurable dummy pipeline (`USE_DUMMY_PIPELINE=1`) for local testing without downloading the full model.

## Setup

```bash
uv venv --python 3.12.0
source .venv/bin/activate
uv pip install -r requirements.txt
```

> **Tip:** Set `USE_DUMMY_PIPELINE=1` before starting the app if you only need to validate the API surface without loading the Hugging Face model.

## Run the API

```bash
python -m uvicorn app:app --host 0.0.0.0 --port 8011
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
| `USE_DUMMY_PIPELINE` | `0` | When set to `1`, loads a lightweight stub pipeline instead of the Hugging Face model (helps during fast tests or offline development). |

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
