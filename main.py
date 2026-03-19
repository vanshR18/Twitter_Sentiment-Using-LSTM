

import pickle
import time
import logging
import torch
from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from model import SentimentLSTM, predict, DEVICE, EMBED_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT

# ── Logging 
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
)
logger = logging.getLogger(__name__)

# ── Paths 
WEIGHTS_PATH = "best_lstm_sentiment.pt"
VOCAB_PATH   = "word2idx.pkl"
MAX_BATCH    = 20

# ── Global state 
app_state = {}


# ── Startup / shutdown 
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(" Starting Twitter Sentiment API...")

    # Load vocab
    logger.info(f" Loading vocab from {VOCAB_PATH}...")
    with open(VOCAB_PATH, 'rb') as f:
        word2idx = pickle.load(f)
    vocab_size = len(word2idx)
    logger.info(f"   Vocab size : {vocab_size:,}")

    # Build model and load weights
    logger.info(f" Loading model from {WEIGHTS_PATH}...")
    model = SentimentLSTM(
        vocab_size = vocab_size,
        embed_dim  = EMBED_DIM,
        hidden_dim = HIDDEN_DIM,
        num_layers = NUM_LAYERS,
        dropout    = DROPOUT
    ).to(DEVICE)
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=DEVICE))
    model.eval()

    app_state["model"]        = model
    app_state["word2idx"]     = word2idx
    app_state["vocab_size"]   = vocab_size
    app_state["startup_time"] = time.time()

    logger.info(f" Model ready on {DEVICE}")

    yield

    logger.info("Shutting down...")
    app_state.clear()


# ── App 
app = FastAPI(
    title       = "Twitter Sentiment Classifier",
    description = "Bidirectional LSTM trained on Sentiment140 (1.6M tweets). Classifies text as Positive or Negative.",
    version     = "1.0.0",
    lifespan    = lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response schemas 
class TweetRequest(BaseModel):
    text      : str   = Field(..., min_length=1, max_length=500,
                              example="I absolutely love this!")
    threshold : float = Field(default=0.5, ge=0.0, le=1.0,
                              description="Probability cutoff for Positive label")


class TweetResponse(BaseModel):
    text       : str
    sentiment  : str          # "Positive" or "Negative"
    confidence : float        # raw probability (0–1)
    confidence_pct : str      
    inference_ms   : float


class BatchRequest(BaseModel):
    tweets    : List[str] = Field(..., min_items=1, max_items=MAX_BATCH,
                                  example=["I love this!", "This is terrible."])
    threshold : float     = Field(default=0.5, ge=0.0, le=1.0)


class BatchResponse(BaseModel):
    total         : int
    results       : List[TweetResponse]
    total_time_ms : float


# ── Routes 
@app.get("/", tags=["General"])
async def root():
    return {
        "message"  : "Twitter Sentiment Classifier API",
        "version"  : "1.0.0",
        "docs"     : "/docs",
        "endpoints": {
            "GET  /health"         : "Health check",
            "POST /predict"        : "Single tweet prediction",
            "POST /predict/batch"  : f"Batch prediction (up to {MAX_BATCH} tweets)",
        }
    }


@app.get("/health", tags=["General"])
async def health():
    model_loaded = "model" in app_state
    uptime       = round(time.time() - app_state.get("startup_time", time.time()), 2)
    return {
        "status"      : "ok" if model_loaded else "degraded",
        "model_loaded": model_loaded,
        "device"      : str(DEVICE),
        "vocab_size"  : app_state.get("vocab_size", 0),
        "uptime_sec"  : uptime,
    }


@app.post("/predict", response_model=TweetResponse, tags=["Prediction"])
async def predict_single(req: TweetRequest):
    """
    Predict sentiment for a single tweet.

    - **text**: the tweet text (max 500 chars)
    - **threshold**: probability cutoff for Positive (default 0.5)
    """
    if "model" not in app_state:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")

    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Tweet text cannot be empty.")

    t0 = time.perf_counter()
    label, prob = predict(
        text      = req.text,
        model     = app_state["model"],
        word2idx  = app_state["word2idx"],
        threshold = req.threshold
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    logger.info(f"predict | '{req.text[:50]}' → {label} ({prob}) | {elapsed_ms}ms")

    return TweetResponse(
        text           = req.text,
        sentiment      = label,
        confidence     = prob,
        confidence_pct = f"{prob * 100:.2f}%",
        inference_ms   = elapsed_ms,
    )


@app.post("/predict/batch", response_model=BatchResponse, tags=["Prediction"])
async def predict_batch(req: BatchRequest):
    """
    Predict sentiment for multiple tweets at once (up to 20).

    - **tweets**: list of tweet strings
    - **threshold**: shared probability cutoff (default 0.5)
    """
    if "model" not in app_state:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")

    t_start = time.perf_counter()
    results = []

    for text in req.tweets:
        if not text.strip():
            raise HTTPException(status_code=400, detail=f"Empty tweet in batch: '{text}'")

        t0 = time.perf_counter()
        label, prob = predict(
            text      = text,
            model     = app_state["model"],
            word2idx  = app_state["word2idx"],
            threshold = req.threshold
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

        results.append(TweetResponse(
            text           = text,
            sentiment      = label,
            confidence     = prob,
            confidence_pct = f"{prob * 100:.2f}%",
            inference_ms   = elapsed_ms,
        ))

    total_ms = round((time.perf_counter() - t_start) * 1000, 2)
    logger.info(f"batch predict | {len(req.tweets)} tweets | {total_ms}ms")

    return BatchResponse(
        total         = len(results),
        results       = results,
        total_time_ms = total_ms,
    )
