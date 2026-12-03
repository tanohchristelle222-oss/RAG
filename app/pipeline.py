from time import perf_counter

from app.extraction import extract_criteria
from app.retrieval import recommend_perfumes_hybrid
from app.generation import generate_response

from app.config import (
    DEFAULT_TOP_K,
    DEFAULT_SEMANTIC_WEIGHT
)


def retrieve_perfumes(
    query,
    top_k=DEFAULT_TOP_K,
    semantic_weight=DEFAULT_SEMANTIC_WEIGHT
):

    start = perf_counter()

    # 1. Extraction et validation des critères
    extraction = extract_criteria(query)

    criteria = extraction["valid_criteria"]

    # 2. Recherche hybride
    recommendations = recommend_perfumes_hybrid(
        query=query,
        criteria=criteria,
        top_k=top_k,
        semantic_weight=semantic_weight
    )

    # 3. Retourner les résultats
    return {
        "query": query,
        "criteria": criteria,
        "invalid_criteria": extraction["invalid_criteria"],
        "recommendations": recommendations,
        "execution_time": perf_counter() - start
    }


def rag_pipeline(
    query,
    top_k=DEFAULT_TOP_K,
    semantic_weight=DEFAULT_SEMANTIC_WEIGHT
):

    start = perf_counter()

    # 1. Recherche des parfums
    retrieval = retrieve_perfumes(
        query=query,
        top_k=top_k,
        semantic_weight=semantic_weight
    )

    # 2. Génération de la réponse
    answer = generate_response(
        query=query,
        criteria=retrieval["criteria"],
        recommendations=retrieval["recommendations"]
    )

    # 3. Retourner le résultat complet
    return {
        **retrieval,
        "answer": answer,
        "total_execution_time": perf_counter() - start
    }