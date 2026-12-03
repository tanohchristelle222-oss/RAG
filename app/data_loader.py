import pandas as pd
import numpy as np

from functools import lru_cache
from sentence_transformers import SentenceTransformer

from app.config import (
    FRAGRANCES_PATH,
    EMBEDDINGS_PATH,
    EMBEDDING_MODEL
)


@lru_cache(maxsize=1)
def load_resources():

    print("Chargement des données...")

    df = pd.read_json(FRAGRANCES_PATH)

    print("Chargement des embeddings...")

    embeddings = np.load(EMBEDDINGS_PATH)

    print("Chargement du modèle de vectorisation...")

    model = SentenceTransformer(EMBEDDING_MODEL)

    # Vérifier la cohérence des données
    if len(df) != len(embeddings):
        raise ValueError(
            "Le nombre de parfums et d'embeddings "
            "ne correspond pas."
        )

    print("Ressources chargées avec succès.")

    return df, embeddings, model


def extract_unique_values(column):

    df, _, _ = load_resources()

    return sorted(
        df[column]
        .explode()
        .dropna()
        .unique()
        .tolist()
    )


@lru_cache(maxsize=1)


def load_allowed_values():

    return {
        "characters": extract_unique_values("character"),
        "seasons": extract_unique_values("seasons"),
        "times_of_day": extract_unique_values("times_of_day"),
        "notes": extract_unique_values("notes")
    }