import logging
import httpx
import ollama

from contextlib import asynccontextmanager
from threading import Lock

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.data_loader import load_resources
from app.pipeline import rag_pipeline
from app.schemas import (
    RecommendationRequest,
    RecommendationResponse
)
from app.config import MAX_RECOMMENDATIONS


# Configuration des logs
logger = logging.getLogger("uvicorn.error")

# Verrou de protection du pipeline RAG
recommendation_lock = Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):

    # Initialisation des ressources
    df, embeddings, model = load_resources()

    print(f"Nombre de parfums : {len(df)}")
    print(f"Dimensions des embeddings : {embeddings.shape}")

    yield

    # Arrêt de l'application
    print("Arrêt du serveur.")


app = FastAPI(
    title="Givaudan AI API",
    description="AI-powered fragrance recommendation system",
    version="1.0.0",
    lifespan=lifespan
)


# Configuration CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {
        "message": "Welcome to Givaudan AI API",
        "status": "running"
    }


@app.get("/health")
def health_check():

    df, embeddings, model = load_resources()

    return {
        "status": "healthy",
        "total_perfumes": len(df),
        "embedding_dimension": embeddings.shape[1]
    }


@app.post(
    "/recommend",
    response_model=RecommendationResponse,
    tags=["Recommendations"]
)
def recommend(request: RecommendationRequest):

    # Vérifier si le moteur traite déjà une demande
    if not recommendation_lock.acquire(blocking=False):

        raise HTTPException(
            status_code=503,
            detail=(
                "Le moteur de recommandation est actuellement "
                "occupé. Veuillez réessayer ultérieurement."
            )
        )

    try:

        logger.info("Début du traitement de la recommandation.")

        # 1. Exécuter le pipeline RAG
        result = rag_pipeline(
            query=request.query,
            top_k=request.top_k,
            semantic_weight=request.semantic_weight
        )

        # 2. Sélectionner les parfums présentés au client
        recommendations = result["recommendations"].head(
            MAX_RECOMMENDATIONS
        )

        # 3. Convertir le DataFrame en liste de dictionnaires
        perfumes = recommendations.to_dict(
            orient="records"
        )

        logger.info(
            "Recommandation terminée en %.2f secondes.",
            result["total_execution_time"]
        )

        # 4. Retourner la réponse
        return {
            "query": result["query"],
            "criteria": result["criteria"],
            "invalid_criteria": result["invalid_criteria"],
            "recommendations": perfumes,
            "answer": result["answer"],
            "execution_time": result["execution_time"],
            "total_execution_time": result["total_execution_time"]
        }

    except httpx.TimeoutException as error:

        logger.exception("Timeout Ollama.")

        raise HTTPException(
            status_code=504,
            detail="Le moteur IA a dépassé le délai de réponse autorisé."
        ) from error

    except (httpx.RequestError, ConnectionError) as error:

        logger.exception("Erreur de connexion à Ollama.")

        raise HTTPException(
            status_code=503,
            detail="Le moteur IA est actuellement inaccessible."
        ) from error

    except ollama.ResponseError as error:

        logger.exception("Erreur retournée par Ollama.")

        raise HTTPException(
            status_code=502,
            detail="Le moteur IA a rencontré une erreur."
        ) from error

    except ValueError as error:

        logger.exception("Erreur de validation ou de traitement.")

        raise HTTPException(
            status_code=502,
            detail="Le moteur de recommandation a produit un résultat invalide."
        ) from error

    except Exception as error:

        logger.exception("Erreur inattendue du pipeline RAG.")

        raise HTTPException(
            status_code=500,
            detail="Une erreur interne est survenue."
        ) from error

    finally:

        # Libérer le verrou même en cas d'erreur
        recommendation_lock.release()

        logger.info("Verrou de recommandation libéré.")