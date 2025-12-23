"""FastAPI service exposing an Irish NER inference endpoint."""

import os
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
from optimum.onnxruntime import ORTModelForTokenClassification
import logging
from typing import List, Optional, Any, Dict, Union
from fastapi.responses import JSONResponse
from fastapi.encoders import jsonable_encoder
from constant import (
    MESSAGE_SUCCESS,
    MESSAGE_ERROR,
    MESSAGE_INVALID_REQUEST,
)
from contextlib import asynccontextmanager
from dotenv import load_dotenv
from models import (
    PredictRequest,
    PredictResultRequest,
    EntityResult,
    PredictData,
    ErrorDetail,
    SuccessResponse,
    ValidationErrorResponse,
    GenericErrorResponse,
)
import asyncio
from inference import infer_auto_df
from postprocessors import postprocess_global_df

# ---- GET ENV VARIABLES
load_dotenv()
MODEL_ID = os.getenv("MODEL_ID", "tlabdev/ner-irish-roberta-base")
MODEL_DIR = os.getenv("MODEL_DIR", "./saved_model") 
USE_DUMMY_PIPELINE = os.getenv("USE_DUMMY_PIPELINE", "false").lower() == "true"

TOKENIZER_MODEL_DIR = os.path.join(MODEL_DIR, "tokenizer")
NER_MODEL_DIR = os.path.join(MODEL_DIR, "ner_model")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("uvicorn.error")

# Logging environment variables at startup
logger.info(f"MODEL_ID: {MODEL_ID}")
logger.info(f"MODEL_DIR: {MODEL_DIR}")
logger.info(f"USE_DUMMY_PIPELINE: {USE_DUMMY_PIPELINE}")

# ---- FASTAPI APP INITIALIZATION
ner_pipe = None
tokenizer = None
token_threshold = 510  # Max tokens for model input

def load_pipeline():
    global ner_pipe
    global tokenizer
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
        # Ensure model directory exists
        logger.info(f"Preparing model directory: {MODEL_DIR}")
        os.makedirs(MODEL_DIR, exist_ok=True)

        # Download model if not present
        try:
            tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_MODEL_DIR, local_files_only=True)
            model = ORTModelForTokenClassification.from_pretrained(
                NER_MODEL_DIR,
                local_files_only=True,
                provider="CUDAExecutionProvider")
            logger.info("Loaded model from local directory.")
        except Exception:
            logger.info("Model not found locally. Downloading from hub ...")
            tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
            model = ORTModelForTokenClassification.from_pretrained(
                MODEL_ID,
                provider="CUDAExecutionProvider")

            # Save locally, to be used next time
            tokenizer.save_pretrained(TOKENIZER_MODEL_DIR)
            model.save_pretrained(NER_MODEL_DIR)
            logger.info("Model downloaded and saved locally.")

        ner_pipe = pipeline(
            "token-classification",
            model=model,
            tokenizer=tokenizer,
            aggregation_strategy="simple",
        )
        logger.info("Model loaded successfully.")

@asynccontextmanager
async def lifespan(app: FastAPI):
    load_pipeline()
    yield

app = FastAPI(lifespan=lifespan)


# ---- API ENDPPOINTS
@app.get("/", response_model=SuccessResponse)
def root():
    return SuccessResponse(code=200, message=MESSAGE_SUCCESS, data=None)

@app.get("/health", response_model=SuccessResponse)
def health():
    global ner_pipe
    loaded = ner_pipe is not None
    return SuccessResponse(
        code=200,
        message=MESSAGE_SUCCESS,
        data={"model_loaded": loaded}
    )

@app.post(
    "/predict",
    responses={
        200: {"model": SuccessResponse},
        422: {"model": ValidationErrorResponse},
        400: {"model": GenericErrorResponse},
        500: {"model": GenericErrorResponse},
    }
)
async def predict(request: PredictRequest):
    # Input validation as business logic (not Pydantic validation error)
    if not isinstance(request.text, str) or not request.text.strip():
        return ValidationErrorResponse(
            code=400,
            message=MESSAGE_INVALID_REQUEST,
            errors=[ErrorDetail(field="text", message="Input text must be a non-empty string")]
        )
    try:
        # Run Inference
        RAW_COLS = ["start", "end", "label", "score", "text"]
        df_raw, meta = infer_auto_df(
            text=request.text,
            pipe=ner_pipe,
            tokenizer=tokenizer,
            token_threshold=token_threshold,
        )

        # Post-process results
        missing = set(RAW_COLS) - set(df_raw.columns)
        if missing:
            raise ValueError(f"df_raw missing columns: {sorted(list(missing))}. got={list(df_raw.columns)}")

        df_final = postprocess_global_df(request.text, df_raw)

    except Exception as ex:
        return GenericErrorResponse(
            code=500,
            message=MESSAGE_ERROR,
            error=str(ex),
        )
    # Map pandas df_final to EntityResult
    entities = [
        EntityResult(
            label=row["label"],
            text=row["text"],
            score=float(row["score"]),
            start=int(row["start"]),
            end=int(row["end"])
        )
        for _, row in df_final.iterrows()
    ]
    return SuccessResponse(
        code=200,
        message=MESSAGE_SUCCESS,
        data=PredictData(entities=entities, count=len(entities))
    )