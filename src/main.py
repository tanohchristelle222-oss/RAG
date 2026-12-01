import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.atelier import AtelierChatRequest, atelier_turn
from src.chat import handle_chat
from src.intent import MODEL_NAME, OLLAMA_HOST
from src.recommandation import load_catalog, load_model
from src.schemas import ChatRequest, ChatResponse

logger = logging.getLogger(__name__)
# Givaudan Atelier site (designGivaudan): python server.py → 5500, npx serve → 3000.
ALLOWED_ORIGINS = [o.strip() for o in os.getenv(
    'ALLOWED_ORIGINS', 'http://localhost:5500,http://127.0.0.1:5500,http://localhost:3000,http://127.0.0.1:3000',
).split(',') if o.strip()]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm up catalogue + embedding model so the first chat request is not slow.
    try:
        load_model()
    except Exception:
        logger.exception('Embedding model preload failed; will retry on first request')
    yield


app = FastAPI(
    title="Givaudan AI Assistant",
    description="Intelligent Fragrance Ordering API",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_methods=['GET', 'POST'],
    allow_headers=['Content-Type', 'ngrok-skip-browser-warning'],
)


@app.get("/")
def root():
    return {
        "message": "Givaudan AI Assistant API"
    }


@app.get("/health")
def health_check():
    # Shape read by the site's status pill (js/api.js → recheck).
    try:
        import ollama
        models = [m.model for m in ollama.Client(host=OLLAMA_HOST, timeout=3).list().models]
    except Exception:
        models = None
    try:
        catalog = bool(load_catalog()[0])
    except Exception:
        catalog = False
    installed = models is not None and any(m == MODEL_NAME or m.split(':')[0] == MODEL_NAME for m in models)
    return {
        "status": "ok",
        "ollama": {"available": models is not None, "chat_model": MODEL_NAME, "chat_model_installed": installed,
                   # embeddings are computed locally by sentence-transformers, not by Ollama
                   "embed_model_installed": True},
        "catalog_available": catalog,
        "search": "semantic",
    }


@app.post('/api/chat', response_model=ChatResponse)
def chat(request: ChatRequest):
    try:
        return handle_chat(request)
    except Exception as exc:
        logger.exception('Chat failed')
        raise HTTPException(status_code=503, detail='Le moteur intelligent est temporairement indisponible.') from exc


@app.post('/atelier/chat')
def atelier_chat(request: AtelierChatRequest):
    """One turn of the site's « Créer un projet » conversation (same contract as its getAssistantTurn)."""
    try:
        return atelier_turn(request)
    except Exception as exc:
        logger.exception('Atelier chat failed')
        # code "ollama_unavailable": the site falls back to its scripted simulation
        raise HTTPException(status_code=503, detail={
            'code': 'ollama_unavailable', 'message': 'Le moteur intelligent est temporairement indisponible.',
        }) from exc
