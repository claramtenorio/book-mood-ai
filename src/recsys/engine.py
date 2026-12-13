from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from src.etl.transform import _normalize_text_key
from src.recsys.collaborative import TasteTwinEngine
from src.recsys.embeddings import (
    MODEL_NAME,
    compute_cosine_scores,
    generate_catalog_embeddings,
    get_compute_device,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


@dataclass
class EngineWeights:
    """Weights controlling the hybrid recommendation engine (Taste Twins + Mood + Serendipity)."""

    alpha: float = 1.0          # Weight for loved books semantic affinity (4-5 stars)
    beta: float = 1.2           # Relative contrast penalty when candidate leans closer to hated books
    gamma: float = 0.8          # Weight for current session mood prompt
    cf_weight: float = 0.45     # Weight for Taste Twin collaborative lift
    passion_weight: float = 0.10  # Light bonus for 5-star passion rate (never penalizes controversial books)
    serendipity: float = 0.0    # lambda: 0.0 (Pure Match) -> 0.05 (Balanced) -> 0.10 (Hidden Gems)
    min_ratings: int = 100      # Floor to avoid tiny-sample noise


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Normalize a 1D vector to unit L2 norm safely."""
    norm = float(np.linalg.norm(vec))
    return (vec / norm).astype(np.float64) if norm > 0.0 else vec


def _compute_passion_rate(ratings_by_stars: Any) -> float:
    """Compute % of 5-star ratings from [5★, 4★, 3★, 2★, 1★] list (rewards passion, not consensus)."""
    if isinstance(ratings_by_stars, (list, np.ndarray)) and len(ratings_by_stars) >= 5:
        counts = [float(x) for x in ratings_by_stars[:5]]
        total = sum(counts)
        if total > 0:
            return counts[0] / total
    return 0.40  # Neutral fallback when star histogram is unavailable (e.g., fresh API releases)


class HybridBookEngine:
    """Hybrid recommendation engine uniting Taste Twins (CF) + Relative-Contrast Vibe Embeddings."""

    def __init__(
        self,
        embeddings: Optional[np.ndarray] = None,
        catalog_df: Optional[pd.DataFrame] = None,
        cf_engine: Optional[TasteTwinEngine] = None,
        model: Optional[SentenceTransformer] = None,
    ) -> None:
        if embeddings is None or catalog_df is None:
            embeddings, catalog_df = generate_catalog_embeddings()

        self.embeddings = embeddings
        self.catalog_df = catalog_df.reset_index(drop=True)
        self.cf_engine = cf_engine or TasteTwinEngine()
        self._model = model

        # Precompute fast lookup keys and passion rate
        self._titles_lower = self.catalog_df["title"].astype(str).str.lower()
        self._authors_lower = self.catalog_df["author"].astype(str).str.strip().str.lower()
        self._norm_titles = self.catalog_df["title"].apply(
            lambda x: _normalize_text_key(x, strip_parentheses=True)
        )
        self._passion_rates = np.array(
            [_compute_passion_rate(r) for r in self.catalog_df["ratings_by_stars"]],
            dtype=np.float64,
        )

    @property
    def model(self) -> SentenceTransformer:
        """Lazy-load SentenceTransformer only when a free-text mood query is provided."""
        if self._model is None:
            self._model = SentenceTransformer(MODEL_NAME, device=get_compute_device())
        return self._model

    def resolve_book_index(self, title_query: str) -> Optional[int]:
        """Resolve a book title to its catalog index (exact match first, then substring)."""
        needle = title_query.strip().lower()
        exact = self.catalog_df[self._titles_lower == needle]
        if not exact.empty:
            return int(exact["num_ratings"].idxmax())

        partial = self.catalog_df[self._titles_lower.str.contains(needle, regex=False, na=False)]
        if not partial.empty:
            return int(partial["num_ratings"].idxmax())

        logger.warning("Book not found in 42k catalog: '%s'", title_query)
        return None

    def _build_weighted_centroid(
        self, book_weights: dict[str, float]
    ) -> tuple[Optional[np.ndarray], set[int]]:
        """Build L2-normalized weighted average embedding for a set of books."""
        vectors: list[np.ndarray] = []
        weights: list[float] = []
        matched: set[int] = set()

        for title, weight in book_weights.items():
            idx = self.resolve_book_index(title)
            if idx is not None and weight > 0:
                vectors.append(self.embeddings[idx].astype(np.float64))
                weights.append(float(weight))
                matched.add(idx)

        if not vectors:
            return None, matched

        centroid = np.average(np.vstack(vectors), axis=0, weights=weights)
        return _l2_normalize(centroid), matched

    def recommend(
        self,
        user_ratings: Optional[dict[str, int]] = None,
        mood_query: Optional[str] = None,
        weights: Optional[EngineWeights] = None,
        top_k: int = 10,
        language_filter: Optional[list[str]] = None,
        exclude_disliked_authors: bool = True,
    ) -> pd.DataFrame:
        """Generate hybrid recommendations combining Taste Twins + Relative-Contrast Vibe + Mood."""
        w = weights or EngineWeights()
        n_books = len(self.catalog_df)

        liked_books: dict[str, float] = {}
        disliked_books: dict[str, float] = {}

        if user_ratings:
            for title, stars in user_ratings.items():
                if stars >= 5:
                    liked_books[title] = 1.0
                elif stars == 4:
                    liked_books[title] = 0.6
                elif stars <= 1:
                    disliked_books[title] = 1.0
                elif stars == 2:
                    disliked_books[title] = 0.6

        excluded_indices: set[int] = set()
        v_loved, liked_idx = self._build_weighted_centroid(liked_books) if liked_books else (None, set())
        v_hated, hated_idx = self._build_weighted_centroid(disliked_books) if disliked_books else (None, set())
        excluded_indices.update(liked_idx | hated_idx)

        # 1. Semantic Affinity + Relative Contrast (avoids erasing shared genres like Romantasy)
        sim_loved = compute_cosine_scores(self.embeddings, v_loved) if v_loved is not None else np.zeros(n_books)
        sim_hated = compute_cosine_scores(self.embeddings, v_hated) if v_hated is not None else np.zeros(n_books)

        if v_loved is not None and v_hated is not None:
            # Penalize only when candidate leans MORE toward hated signature than loved signature
            negative_excess = np.maximum(0.0, sim_hated - sim_loved)
        elif v_hated is not None:
            negative_excess = np.maximum(0.0, sim_hated)
        else:
            negative_excess = np.zeros(n_books)

        # 2. Session Mood Signal
        if mood_query and mood_query.strip():
            v_mood = self.model.encode(
                [mood_query.strip()],
                normalize_embeddings=True,
                convert_to_numpy=True,
            ).astype(np.float64)[0]
            sim_mood = compute_cosine_scores(self.embeddings, v_mood)
        else:
            sim_mood = np.zeros(n_books)

        if v_loved is None and not (mood_query and mood_query.strip()):
            raise ValueError("Provide at least one liked book or a mood_query.")

        # 3. Taste Twin Collaborative Signal (goodbooks-10k user_id matching)
        cf_scores = np.zeros(n_books, dtype=np.float64)
        twin_avg_col = np.full(n_books, np.nan, dtype=np.float64)
        twin_votes_col = np.zeros(n_books, dtype=np.int32)

        if user_ratings and w.cf_weight > 0:
            cf_recs = self.cf_engine.recommend(
                user_ratings=user_ratings,
                top_k=800,
                top_n_twins=150,
                min_twin_votes=3,
            )
            if not cf_recs.empty:
                cf_recs["norm_title"] = cf_recs["title"].apply(
                    lambda x: _normalize_text_key(x, strip_parentheses=True)
                )
                # Normalize positive CF lift to [0, 1] for clean fusion with cosine similarity
                max_lift = max(float(cf_recs["twin_lift_score"].max()), 1e-6)
                cf_lookup = (
                    cf_recs.sort_values("twin_lift_score", ascending=False)
                    .drop_duplicates("norm_title")
                    .set_index("norm_title")
                )
                for idx, nt in enumerate(self._norm_titles):
                    if nt in cf_lookup.index:
                        row_cf = cf_lookup.loc[nt]
                        lift = max(0.0, float(row_cf["twin_lift_score"]))
                        cf_scores[idx] = lift / max_lift
                        twin_avg_col[idx] = float(row_cf["twin_avg_stars"])
                        twin_votes_col[idx] = int(row_cf["twin_votes"])

        # 4. Unified Hybrid Score (NO average-rating penalty -> controversial books shine!)
        v = self.catalog_df["num_ratings"].astype(np.float64).values
        popularity_penalty = w.serendipity * np.log10(v + 1.0)

        final_score = (
            (w.alpha * sim_loved)
            - (w.beta * negative_excess)
            + (w.gamma * sim_mood)
            + (w.cf_weight * cf_scores)
            + (w.passion_weight * self._passion_rates)
            - popularity_penalty
        )

        # 5. Eligibility Filters
        effective_min_ratings = max(w.min_ratings, 200) if w.serendipity >= 0.08 else w.min_ratings
        eligible = v >= effective_min_ratings

        if excluded_indices:
            eligible[list(excluded_indices)] = False

        if language_filter:
            allowed = {lang.strip().lower() for lang in language_filter}
            eligible &= self.catalog_df["language"].str.lower().isin(allowed).values

        if exclude_disliked_authors and disliked_books:
            bad_authors = {
                self._authors_lower.iloc[idx]
                for title in disliked_books
                if (idx := self.resolve_book_index(title)) is not None
            }
            if bad_authors:
                eligible &= ~self._authors_lower.isin(bad_authors).values

        # Keep books with meaningful vibe OR strong Taste Twin endorsement
        if v_loved is not None:
            eligible &= (sim_loved > 0.25) | (cf_scores > 0.35)

        masked_score = np.where(eligible, final_score, -np.inf)
        top_indices = np.argsort(masked_score)[::-1][:top_k]

        results = self.catalog_df.iloc[top_indices][
            ["book_id", "title", "author", "rating", "num_ratings"]
        ].copy()
        results["passion_5★"] = np.round(self._passion_rates[top_indices], 2)
        results["vibe_sim"] = np.round(sim_loved[top_indices], 3)
        results["twin_stars"] = np.round(twin_avg_col[top_indices], 2)
        results["twin_votes"] = twin_votes_col[top_indices]
        results["hybrid_score"] = np.round(final_score[top_indices], 3)
        return results.reset_index(drop=True)


if __name__ == "__main__":
    engine = HybridBookEngine()

    clara_profile = {
        "The Cruel Prince": 5,
        "Six of Crows": 5,
        "Heated Rivalry": 5,
        "It Ends with Us": 1,
        "A Court of Thorns and Roses": 1,
        "The Love Hypothesis": 1,
    }

    print("\n=== PERFIL REAL DA CLARA — MODO PURO (Taste Twins + Vibe, sem mood) ===")
    recs_pure = engine.recommend(
        user_ratings=clara_profile,
        mood_query=None,
        weights=EngineWeights(alpha=1.0, beta=1.2, gamma=0.0, cf_weight=0.55, serendipity=0.0),
        top_k=10,
    )
    print(recs_pure.drop(columns=["book_id"]).to_string(index=False))

    print("\n=== PERFIL REAL DA CLARA — MODO CAÇADORA DE TESOUROS (lambda = 0.08) ===")
    recs_gems = engine.recommend(
        user_ratings=clara_profile,
        mood_query=None,
        weights=EngineWeights(alpha=1.0, beta=1.2, gamma=0.0, cf_weight=0.45, serendipity=0.08),
        top_k=10,
    )
    print(recs_gems.drop(columns=["book_id"]).to_string(index=False))
