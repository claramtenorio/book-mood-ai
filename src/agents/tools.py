import logging
from typing import Any, Dict, List, Optional

from src.analytics.reader_persona import ReaderArchetypeModel
from src.recsys.engine import EngineWeights, HybridBookEngine

logger = logging.getLogger(__name__)

# Singleton caches so Streamlit / Agent reuse loaded matrices in memory (<1s)
_HYBRID_ENGINE: Optional[HybridBookEngine] = None
_ARCHETYPE_MODEL: Optional[ReaderArchetypeModel] = None


def get_hybrid_engine() -> HybridBookEngine:
    global _HYBRID_ENGINE
    if _HYBRID_ENGINE is None:
        _HYBRID_ENGINE = HybridBookEngine()
    return _HYBRID_ENGINE


def get_archetype_model() -> ReaderArchetypeModel:
    global _ARCHETYPE_MODEL
    if _ARCHETYPE_MODEL is None:
        _ARCHETYPE_MODEL = ReaderArchetypeModel.load_or_fit(n_clusters=7)
    return _ARCHETYPE_MODEL


def search_hybrid_recommendations(
    mood_query: str = "",
    liked_books: Optional[List[str]] = None,
    disliked_books: Optional[List[str]] = None,
    serendipity: float = 0.05,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Query the Hybrid Recommendation Engine (Taste Twins + Vibe Embeddings + Serendipity).

    Args:
        mood_query: Free-text mood or atmosphere desired by the reader (Portuguese or English).
        liked_books: List of book titles the reader loved (assigned 5 stars).
        disliked_books: List of book titles the reader disliked (assigned 1 star).
        serendipity: Popularity penalty lambda (0.0 = Safe, 0.05 = Balanced, 0.10 = Hidden Gems).
        top_k: Number of candidate books to retrieve (between 1 and 8).
    """
    engine = get_hybrid_engine()
    user_ratings: Dict[str, int] = {}

    for title in liked_books or []:
        if title and title.strip():
            user_ratings[title.strip()] = 5
    for title in disliked_books or []:
        if title and title.strip():
            user_ratings[title.strip()] = 1

    safe_top_k = max(1, min(int(top_k), 8))
    safe_lambda = max(0.0, min(float(serendipity), 0.15))

    has_mood = bool(mood_query and mood_query.strip())
    weights = EngineWeights(
        alpha=1.0 if liked_books else 0.0,
        beta=1.2 if disliked_books else 0.0,
        gamma=1.0 if has_mood else 0.0,
        cf_weight=0.50 if user_ratings else 0.0,
        serendipity=safe_lambda,
    )

    recs_df = engine.recommend(
        user_ratings=user_ratings or None,
        mood_query=mood_query.strip() if has_mood else None,
        weights=weights,
        top_k=safe_top_k,
    )

    # Enrich candidates with genres and a short atmosphere-only snippet (first 240 chars)
    # so the LLM focuses on vibe instead of late-synopsis plot details
    catalog_lookup = engine.catalog_df.set_index("book_id")
    candidates: List[Dict[str, Any]] = []
    for _, row in recs_df.iterrows():
        bid = row["book_id"]
        genres: List[str] = []
        vibe_snippet = ""
        if bid in catalog_lookup.index:
            cat_row = catalog_lookup.loc[bid]
            if hasattr(cat_row, "iloc") and getattr(cat_row, "ndim", 1) > 1:
                cat_row = cat_row.iloc[0]
            raw_genres = cat_row.get("genres", [])
            if isinstance(raw_genres, (list, tuple)) or hasattr(raw_genres, "__iter__"):
                genres = [str(g) for g in list(raw_genres)[:5]]
            desc = str(cat_row.get("description", "") or "").strip()
            vibe_snippet = desc[:240] + ("..." if len(desc) > 240 else "")

        twin_stars = None if row["twin_stars"] != row["twin_stars"] else float(row["twin_stars"])
        candidates.append(
            {
                "title": str(row["title"]),
                "author": str(row["author"]),
                "genres": genres,
                "global_rating": float(row["rating"]),
                "num_ratings": int(row["num_ratings"]),
                "passion_5star_rate": float(row["passion_5★"]),
                "vibe_similarity": float(row["vibe_sim"]),
                "taste_twin_avg_stars": twin_stars,
                "taste_twin_votes": int(row["twin_votes"]),
                "hybrid_score": float(row["hybrid_score"]),
                "atmosphere_opening_snippet": vibe_snippet,
            }
        )

    logger.info("Tool search_hybrid_recommendations returned %d candidates.", len(candidates))
    return {
        "candidates": candidates,
        "serendipity_lambda": safe_lambda,
        "total_returned": len(candidates),
    }


def get_reader_archetype(
    liked_books: Optional[List[str]] = None,
    disliked_books: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Classify the reader into behavioral archetypes based on Taste Twins voting.

    Args:
        liked_books: List of book titles the reader loved (5 stars).
        disliked_books: List of book titles the reader disliked (1 star).
    """
    user_ratings: Dict[str, int] = {}
    for title in liked_books or []:
        if title and title.strip():
            user_ratings[title.strip()] = 5
    for title in disliked_books or []:
        if title and title.strip():
            user_ratings[title.strip()] = 1

    if not user_ratings:
        return {"status": "unavailable", "reason": "No rated books provided."}

    try:
        model = get_archetype_model()
        result = model.classify_reader(user_ratings)
        return {
            "status": "ok",
            "primary_archetype": result["primary_archetype"],
            "secondary_archetype": result["secondary_archetype"],
            "matched_books": result["matched_books"],
        }
    except Exception as exc:
        logger.warning("Could not classify reader archetype: %s", exc)
        return {"status": "unavailable", "reason": str(exc)}
