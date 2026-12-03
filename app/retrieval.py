import pandas as pd

from sklearn.metrics.pairwise import cosine_similarity

from app.data_loader import load_resources

from app.config import (
    DEFAULT_TOP_K,
    DEFAULT_SEMANTIC_WEIGHT
)

df, perfume_embeddings, model = load_resources()

def filter_perfumes(df, criteria):

    # Créer une copie des données
    filtered_df = df.copy()

    # Récupérer les notes à exclure
    excluded_notes = criteria.get("excluded_notes", [])

    # Exclure les parfums contenant une note non souhaitée
    if excluded_notes:
        filtered_df = filtered_df[
            ~filtered_df["notes"].apply(
                lambda notes: any(
                    note in notes for note in excluded_notes
                )
            )
        ]

    return filtered_df

def calculate_criteria_score(row, criteria):

    matched_criteria = 0
    total_criteria = 0

    # Associer les critères aux colonnes du dataset
    criteria_mapping = {
        "seasons": "seasons",
        "characters": "character",
        "times_of_day": "times_of_day",
        "required_notes": "notes"
    }

    # Comparer les préférences avec les attributs du parfum
    for criterion, column in criteria_mapping.items():

        desired_values = criteria.get(criterion, [])

        for value in desired_values:

            total_criteria += 1

            if value in row[column]:
                matched_criteria += 1

    # Gérer les demandes sans critères explicites
    if total_criteria == 0:
        return 0.0

    return matched_criteria / total_criteria

def recommend_perfumes_hybrid(
    query,
    criteria,
    top_k=DEFAULT_TOP_K,
    semantic_weight=DEFAULT_SEMANTIC_WEIGHT
):

    # 1. Appliquer les filtres métier
    results = filter_perfumes(df, criteria).copy()

    # Gérer le cas où aucun parfum n'est retenu
    if results.empty:
        return results

    # 2. Calculer le score de correspondance
    results["criteria_score"] = results.apply(
        lambda row: calculate_criteria_score(row, criteria),
        axis=1
    )

    # 3. Vectoriser la demande du client
    query_embedding = model.encode(query)

    # 4. Calculer la similarité sémantique
    scores = cosine_similarity(
        [query_embedding],
        perfume_embeddings
    )[0]

    semantic_scores = pd.Series(scores, index=df.index)

    results["semantic_score"] = semantic_scores.loc[
        results.index
    ]

    # 5. Vérifier la présence de préférences explicites
    has_preferences = any(
        criteria.get(key, [])
        for key in [
            "seasons",
            "characters",
            "times_of_day",
            "required_notes"
        ]
    )

    # 6. Calculer le score hybride
    if has_preferences:
        results["hybrid_score"] = (
            semantic_weight * results["semantic_score"]
            + (1 - semantic_weight) * results["criteria_score"]
        )
    else:
        results["hybrid_score"] = results["semantic_score"]

    # 7. Retourner les meilleures recommandations
    return results.sort_values(
        by="hybrid_score",
        ascending=False
    ).head(top_k)