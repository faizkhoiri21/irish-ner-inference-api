"""FastAPI service exposing an Irish NER inference endpoint."""

import os
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
import logging

MODEL_ID = "tlabdev/ner-irish-roberta-base"

USE_DUMMY_PIPELINE = os.getenv("USE_DUMMY_PIPELINE", "0") == "1"

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ner-inference-api")

# Simple data models
class PredictRequest(BaseModel):
    text: str

class PredictResultRequest(BaseModel):
    entities: list
    count: int

app = FastAPI()

# Model/pipe state placeholder
ner_pipe = None

@app.on_event("startup")
def load_pipeline():
    global ner_pipe
    if USE_DUMMY_PIPELINE:
        logger.info("Using dummy pipeline for NER.")
        def dummy(text):
            if not text:
                return []
            length = min(len(text), 12)
            return [{
                "entity_group": "MISC",
                "word": text[:length],
                "score": 0.99,
                "start": 0,
                "end": length,
            }]
        ner_pipe = dummy
        logger.info("Dummy pipeline loaded.")
    else:
        logger.info(f"Loading model: {MODEL_ID}")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        model = AutoModelForTokenClassification.from_pretrained(MODEL_ID)
        ner_pipe = pipeline(
            "token-classification",
            model=model,
            tokenizer=tokenizer,
            aggregation_strategy="simple",
        )
        logger.info("Model loaded successfully.")

@app.get("/")
def root():
    return "oke"

@app.get("/health")
def health():
    global ner_pipe
    loaded = ner_pipe is not None
    return {"model_loaded": loaded}

@app.post("/predict", response_model=PredictResultRequest)
def predict(request: PredictRequest):
    # Simple input validation
    if not isinstance(request.text, str) or not request.text.strip():
        return {"entities": [], "count": 0}
    try:
        raw_entities = ner_pipe(request.text)
    except Exception:
        return {"entities": [], "count": 0}
    entities = []
    for item in raw_entities:
        entities.append({
            "label": (item.get("entity_group") or item.get("entity") or "UNKNOWN"),
            "text": (item.get("word") or item.get("token") or ""),
            "score": float(item.get("score") or 0),
            "start": int(item.get("start") or 0),
            "end": int(item.get("end") or 0),
        })
    return {"entities": entities, "count": len(entities)}

