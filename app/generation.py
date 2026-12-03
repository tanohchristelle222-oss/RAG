import json
import ollama

from app.config import (
    LLM_MODEL,
    OLLAMA_HOST,
    GENERATION_TEMPERATURE,
    GENERATION_MAX_TOKENS,
    GENERATION_TIMEOUT,
    MAX_RECOMMENDATIONS
)

from app.prompts import generation_prompt


# Configuration du client Ollama
client = ollama.Client(
    host=OLLAMA_HOST,
    timeout=GENERATION_TIMEOUT
)


def build_context(recommendations):

    context_columns = [
        "name",
        "description",
        "family",
        "character",
        "seasons",
        "times_of_day",
        "top_notes",
        "heart_notes",
        "base_notes"
    ]

    context = recommendations[
        context_columns
    ].to_dict(orient="records")

    return json.dumps(
        context,
        ensure_ascii=False,
        indent=2
    )


def generate_response(query, criteria, recommendations):

    if recommendations.empty:
        return (
            "Aucun parfum correspondant à vos critères "
            "n'a été trouvé dans notre base."
        )

    # Récupérer uniquement les meilleurs parfums
    context = build_context(
        recommendations.head(MAX_RECOMMENDATIONS)
    )

    # Construire le message utilisateur
    user_prompt = f"""
    Demande du client :
    {query}

    Critères extraits :
    {json.dumps(criteria, ensure_ascii=False)}

    Parfums disponibles :
    {context}
    """

    # Interroger le LLM
    response = client.chat(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": generation_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        options={
            "temperature": GENERATION_TEMPERATURE,
            "num_predict": GENERATION_MAX_TOKENS
        }
    )

    # Vérifier si la limite de génération a été atteinte
    if response.done_reason == "length":
        raise ValueError(
            "La génération a atteint la limite maximale de tokens."
        )

    # Vérifier que la réponse n'est pas vide
    if not response.message.content or not response.message.content.strip():
        raise ValueError(
            "Le modèle a généré une réponse vide."
        )

    return response.message.content