from pathlib import Path
from functools import lru_cache
import json
import re
import unicodedata
import numpy as np
from src.schemas import CustomerPreferences, FragranceRecommendation

DATA = Path(__file__).resolve().parents[1] / 'data' / 'processed'
ALPHA = 0.4  # notebook 04: 40% baseline, 60% normalized cosine
# Minimum share of explicit criteria a fragrance must match to count as a full match.
# Pedagogical assumption (70/100 in the project brief), to calibrate. Not applied to the
# total score: it is too compressed (~0.7-0.9) to discriminate, even for nonsense queries.
MIN_CRITERIA_COVERAGE = 0.7
# Soft constraints, as score penalties (assumptions to calibrate; scores sit around 0.7-0.9):
# a nuanced character ("pas trop sucré") is kept but pushed down, and a fragrance named for the
# other gender than the target ("pour Homme" for women) too. Neither is a filter.
NUANCE_PENALTY = 0.1
GENDER_PENALTY = 0.15

_MASC = re.compile(r"\b(homme|hommes|man|men|him|his|male|uomo|hombre|boy|gentleman|masculin\w*|masculine)\b", re.I)
_FEM = re.compile(r"\b(femme|femmes|woman|women|her|she|donna|mujer|girl|lady|feminin\w*|feminine|elle)\b", re.I)


def fragrance_gender(row) -> str | None:
    """'m' / 'f' when the name (or description) says who the fragrance is for, else None."""
    for text in (row['name'], row.get('description') or ''):
        masc, fem = bool(_MASC.search(text)), bool(_FEM.search(text))
        if masc != fem:
            return 'm' if masc else 'f'
    return None


def target_gender(target: str | None) -> str | None:
    """'f' for « Femmes », 'm' for « Hommes »; None for mixed or unknown targets."""
    if not target:
        return None
    t = unicodedata.normalize('NFKD', target.lower())
    fem = bool(re.search(r'\b(femme|fille|elle|women|woman|madame)', t))
    masc = bool(re.search(r'\b(homme|garcon|lui|men|man|monsieur)', t))
    return None if fem == masc else ('f' if fem else 'm')

@lru_cache(maxsize=1)
def load_catalog():
    rows = json.loads((DATA / 'fragrances_clean.json').read_text(encoding='utf-8'))
    with np.load(DATA / 'fragrance_embeddings.npz', allow_pickle=False) as archive:
        vectors = archive['embeddings']
        ids = archive['ids']
        model_name = archive['model_name'].item()
    if not np.array_equal(np.array([str(r['id']) for r in rows]), ids) or len(rows) != len(vectors):
        raise ValueError('Catalogue and embeddings are not aligned')
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
        raise ValueError('Embeddings must be normalized')
    return rows, vectors, model_name

@lru_cache(maxsize=1)
def load_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(load_catalog()[2], local_files_only=True)

def recommend(preferences: CustomerPreferences, top_k=5, query_vector=None):
    rows, vectors, _ = load_catalog()
    excluded = set(preferences.excluded_characters)
    indices = [i for i,r in enumerate(rows) if not excluded.intersection(r['character'])]
    if not indices:
        return []
    if query_vector is None:
        query_vector = load_model().encode(preferences.semantic_query, normalize_embeddings=True)
    query_vector = np.asarray(query_vector)
    if query_vector.shape != (vectors.shape[1],) or not np.isfinite(query_vector).all() or not np.isclose(np.linalg.norm(query_vector), 1, atol=1e-4):
        raise ValueError('Invalid query embedding')
    chars, seasons = set(preferences.desired_characters), set(preferences.desired_seasons)
    count = len(chars) + len(seasons)
    alpha = ALPHA if count else 0.0
    semantic = (np.clip(vectors[indices] @ query_vector, -1, 1) + 1) / 2
    nuanced = set(preferences.softened_characters)
    wanted_gender = target_gender(preferences.target)
    ranked = []
    for i, similarity in zip(indices, semantic):
        row = rows[i]
        baseline = (len(chars.intersection(row['character'])) + len(seasons.intersection(row['seasons']))) / count if count else 0
        score = alpha * baseline + (1-alpha) * float(similarity)
        score -= NUANCE_PENALTY * len(nuanced.intersection(row['character']))
        gender = fragrance_gender(row)
        if wanted_gender and gender and gender != wanted_gender:
            score -= GENDER_PENALTY
        coverage = baseline if count else None
        ranked.append(FragranceRecommendation(
            **{k:row[k] for k in ('id','name','house','description','character')},
            score=score,
            criteria_coverage=coverage,
            partial_match=coverage is not None and coverage < MIN_CRITERIA_COVERAGE,
        ))
    return sorted(ranked, key=lambda r:(-r.score,r.id))[:top_k]
