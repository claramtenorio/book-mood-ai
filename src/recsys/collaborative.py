from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import sparse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

GB10K_DIR = Path("data/raw/goodbooks-10k")
GB10K_BOOKS_PATH = GB10K_DIR / "books.csv"
GB10K_RATINGS_PATH = GB10K_DIR / "ratings.csv"

PROCESSED_DIR = Path("data/processed")
CF_CENTERED_MATRIX_PATH = PROCESSED_DIR / "cf_centered_matrix.npz"
CF_RAW_MATRIX_PATH = PROCESSED_DIR / "cf_raw_matrix.npz"
CF_BOOKS_PATH = PROCESSED_DIR / "cf_books.parquet"


def build_or_load_cf_artifacts(
    books_csv: Path = GB10K_BOOKS_PATH,
    ratings_csv: Path = GB10K_RATINGS_PATH,
    force_rebuild: bool = False,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, pd.DataFrame]:
    """Build (or load cached) user-book sparse matrices (centered and raw) from goodbooks-10k."""
    if (
        not force_rebuild
        and CF_CENTERED_MATRIX_PATH.exists()
        and CF_RAW_MATRIX_PATH.exists()
        and CF_BOOKS_PATH.exists()
    ):
        logger.info("Loading cached Collaborative Filtering matrices...")
        centered = sparse.load_npz(CF_CENTERED_MATRIX_PATH).tocsr()
        raw = sparse.load_npz(CF_RAW_MATRIX_PATH).tocsr()
        books_df = pd.read_parquet(CF_BOOKS_PATH)
        logger.info(
            "Loaded CF matrix: %d users x %d books (%d ratings).",
            centered.shape[0],
            centered.shape[1],
            centered.nnz,
        )
        return centered, raw, books_df

    if not books_csv.exists() or not ratings_csv.exists():
        raise FileNotFoundError(
            f"goodbooks-10k files not found in {GB10K_DIR}. Download books.csv and ratings.csv first."
        )

    logger.info("Reading goodbooks-10k metadata and 5.97M ratings...")
    books_df = pd.read_csv(
        books_csv,
        usecols=[
            "book_id",
            "goodreads_book_id",
            "authors",
            "original_publication_year",
            "original_title",
            "title",
            "average_rating",
            "ratings_count",
            "ratings_1",
            "ratings_2",
            "ratings_3",
            "ratings_4",
            "ratings_5",
            "image_url",
        ],
    ).sort_values("book_id").reset_index(drop=True)

    # Compute Passion Rate (% of 5-star ratings) to highlight beloved/polarizing books
    total_stars = (
        books_df[["ratings_1", "ratings_2", "ratings_3", "ratings_4", "ratings_5"]]
        .sum(axis=1)
        .replace(0, np.nan)
    )
    books_df["passion_rate_5star"] = (books_df["ratings_5"] / total_stars).round(4)

    ratings_df = pd.read_csv(
        ratings_csv,
        dtype={"user_id": np.int32, "book_id": np.int32, "rating": np.float32},
    )

    # Convert 1-based contiguous IDs to 0-based matrix indices
    user_idx = ratings_df["user_id"].values - 1
    book_idx = ratings_df["book_id"].values - 1
    rating_vals = ratings_df["rating"].values

    n_users = int(ratings_df["user_id"].max())
    n_books = int(ratings_df["book_id"].max())

    # Compute per-user mean rating to center each reader's personal grading scale
    user_sums = np.bincount(user_idx, weights=rating_vals, minlength=n_users)
    user_counts = np.bincount(user_idx, minlength=n_users)
    user_means = np.divide(
        user_sums,
        np.maximum(user_counts, 1),
        dtype=np.float64,
    )

    centered_vals = (rating_vals - user_means[user_idx]).astype(np.float32)

    raw_matrix = sparse.csr_matrix(
        (rating_vals, (user_idx, book_idx)),
        shape=(n_users, n_books),
        dtype=np.float32,
    )
    centered_matrix = sparse.csr_matrix(
        (centered_vals, (user_idx, book_idx)),
        shape=(n_users, n_books),
        dtype=np.float32,
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(CF_CENTERED_MATRIX_PATH, centered_matrix)
    sparse.save_npz(CF_RAW_MATRIX_PATH, raw_matrix)
    books_df.to_parquet(CF_BOOKS_PATH, index=False, engine="pyarrow")

    logger.info(
        "Built and cached CF matrices: %d users x %d books (%d ratings).",
        n_users,
        n_books,
        raw_matrix.nnz,
    )
    return centered_matrix, raw_matrix, books_df


class TasteTwinEngine:
    """User-based Collaborative Filtering engine that finds Taste Twins (love X, hate Z -> love Y)."""

    def __init__(
        self,
        centered_matrix: Optional[sparse.csr_matrix] = None,
        raw_matrix: Optional[sparse.csr_matrix] = None,
        books_df: Optional[pd.DataFrame] = None,
    ) -> None:
        if centered_matrix is None or raw_matrix is None or books_df is None:
            centered_matrix, raw_matrix, books_df = build_or_load_cf_artifacts()

        self.centered_matrix = centered_matrix
        self.raw_matrix = raw_matrix
        self.books_df = books_df.reset_index(drop=True)
        self._titles_lower = self.books_df["title"].fillna("").str.lower()
        self._orig_titles_lower = self.books_df["original_title"].fillna("").str.lower()

    def resolve_book_col(self, title_query: str) -> Optional[int]:
        """Resolve a book title to its 0-based column index in the goodbooks-10k matrix."""
        needle = title_query.strip().lower()

        exact = self.books_df[
            (self._titles_lower == needle) | (self._orig_titles_lower == needle)
        ]
        if not exact.empty:
            return int(exact["ratings_count"].idxmax())

        partial = self.books_df[
            self._titles_lower.str.contains(needle, regex=False, na=False)
            | self._orig_titles_lower.str.contains(needle, regex=False, na=False)
        ]
        if not partial.empty:
            return int(partial["ratings_count"].idxmax())

        logger.warning("Book not found in goodbooks-10k: '%s'", title_query)
        return None

    def find_taste_twins(
        self,
        user_ratings: dict[str, int],
        top_n_twins: int = 150,
        min_overlap: int = 2,
    ) -> tuple[np.ndarray, np.ndarray, list[int]]:
        """Find the top_n_twins readers whose love/hate pattern best matches user_ratings.

        Returns:
            (twin_user_indices, twin_similarity_scores, matched_book_cols)
        """
        matched_cols: list[int] = []
        query_vals: list[float] = []

        for title, stars in user_ratings.items():
            col = self.resolve_book_col(title)
            if col is not None:
                matched_cols.append(col)
                # Center user input around neutral 3.0 so 5★ = +2.0 (love) and 1★ = -2.0 (hate)
                query_vals.append(float(stars) - 3.0)

        if not matched_cols:
            return np.array([], dtype=np.int32), np.array([], dtype=np.float64), []

        q_vec = np.array(query_vals, dtype=np.float64)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm == 0.0:
            # Edge case: all input books rated exactly 3★
            q_vec = np.ones_like(q_vec)
            q_norm = float(np.linalg.norm(q_vec))

        # Slice only the columns of books the user rated (super fast sparse op)
        sub_centered = self.centered_matrix[:, matched_cols].toarray().astype(np.float64)
        sub_raw = self.raw_matrix[:, matched_cols].toarray()

        overlap_counts = (sub_raw > 0).sum(axis=1)
        effective_min_overlap = min(min_overlap, len(matched_cols))

        # Cosine similarity over overlapping rated books
        dot_products = np.einsum("ij,j->i", sub_centered, q_vec, dtype=np.float64)
        row_norms = np.linalg.norm(sub_centered, axis=1)

        with np.errstate(divide="ignore", invalid="ignore"):
            raw_cosine = np.where(row_norms > 0, dot_products / (row_norms * q_norm), 0.0)

        # Significance weighting: twins agreeing on more of your books get higher trust
        significance = overlap_counts / (overlap_counts + 1.0)
        sim_scores = np.where(overlap_counts >= effective_min_overlap, raw_cosine * significance, 0.0)

        positive_mask = sim_scores > 0.1
        candidate_users = np.where(positive_mask)[0]
        if len(candidate_users) == 0:
            return np.array([], dtype=np.int32), np.array([], dtype=np.float64), matched_cols

        top_order = np.argsort(sim_scores[candidate_users])[::-1][:top_n_twins]
        twin_indices = candidate_users[top_order]
        twin_sims = sim_scores[twin_indices]

        logger.info(
            "Found %d Taste Twins (matched %d/%d input books; max_sim=%.3f, min_overlap=%d).",
            len(twin_indices),
            len(matched_cols),
            len(user_ratings),
            float(twin_sims[0]),
            effective_min_overlap,
        )
        return twin_indices, twin_sims, matched_cols

    def recommend(
        self,
        user_ratings: dict[str, int],
        top_k: int = 10,
        top_n_twins: int = 150,
        min_twin_votes: int = 5,
        shrinkage: float = 4.0,
        serendipity: float = 0.0,
    ) -> pd.DataFrame:
        """Recommend books loved by your Taste Twins (without penalizing controversial books).

        Args:
            user_ratings: {book_title: stars (1-5)}.
            top_k: Number of recommendations.
            top_n_twins: Number of closest Taste Twins to aggregate.
            min_twin_votes: Minimum number of your twins who must have rated a candidate book.
            shrinkage: Bayesian smoothing on twin weight sum to prevent 1-twin flukes.
            serendipity: Optional popularity penalty lambda (0.0 = pure Taste Twin affinity).
        """
        twin_indices, twin_sims, matched_cols = self.find_taste_twins(
            user_ratings=user_ratings,
            top_n_twins=top_n_twins,
        )
        if len(twin_indices) == 0:
            return pd.DataFrame()

        # Sub-matrices for only the selected Taste Twins (shape: [top_n_twins, 10000])
        twins_centered = self.centered_matrix[twin_indices, :]
        twins_raw = self.raw_matrix[twin_indices, :]
        twins_rated_mask = (twins_raw > 0).astype(np.float64)

        # Weighted preference score above each twin's personal average
        weighted_centered_sum = np.asarray(twin_sims @ twins_centered).ravel()
        weight_sum = np.asarray(twin_sims @ twins_rated_mask).ravel()
        twin_vote_counts = np.asarray(twins_rated_mask.sum(axis=0)).ravel().astype(int)

        # Real average star rating given specifically by your Taste Twins
        raw_star_sum = np.asarray(twins_raw.sum(axis=0)).ravel()
        with np.errstate(divide="ignore", invalid="ignore"):
            twin_avg_stars = np.where(twin_vote_counts > 0, raw_star_sum / twin_vote_counts, 0.0)

        # Positive lift score: how strongly your twins LOVED this book above their own average
        twin_lift_score = weighted_centered_sum / (weight_sum + shrinkage)

        # Specificity boost: how much MORE your twins loved this book vs. the general public
        global_avg = self.books_df["average_rating"].astype(np.float64).values
        vote_confidence = twin_vote_counts / (twin_vote_counts + shrinkage)
        twin_vs_global_boost = np.clip(twin_avg_stars - global_avg, -1.0, 1.5) * vote_confidence
        twin_lift_score = twin_lift_score + 0.5 * twin_vs_global_boost

        # Optional serendipity penalty (only if user wants more obscure books from the 10k set)
        if serendipity > 0.0:
            v = self.books_df["ratings_count"].astype(np.float64).values
            final_score = twin_lift_score - serendipity * np.log10(v + 1.0)
        else:
            final_score = twin_lift_score

        # Exclude books already rated by the user and books with too few twin votes
        eligible = twin_vote_counts >= min_twin_votes
        if matched_cols:
            eligible[matched_cols] = False

        masked_score = np.where(eligible, final_score, -np.inf)
        top_cols = np.argsort(masked_score)[::-1][:top_k]

        results = self.books_df.iloc[top_cols][
            ["book_id", "title", "authors", "average_rating", "ratings_count", "passion_rate_5star"]
        ].copy()
        results["twin_avg_stars"] = np.round(twin_avg_stars[top_cols], 2)
        results["twin_votes"] = twin_vote_counts[top_cols]
        results["twin_lift_score"] = np.round(twin_lift_score[top_cols], 4)
        return results.reset_index(drop=True)


if __name__ == "__main__":
    engine = TasteTwinEngine()

    # Smoke test: loves dark/sharp stories, hated ACOTAR & Twilight
    sample_profile = {
        "The Secret History": 5,
        "The Hunger Games": 5,
        "A Court of Thorns and Roses": 1,
        "Twilight": 1,
    }
    print(f"\n=== TASTE TWIN RECOMMENDATIONS FOR PROFILE: {sample_profile} ===")
    recs = engine.recommend(sample_profile, top_k=10, min_twin_votes=5)
    print(
        recs[
            [
                "title",
                "authors",
                "average_rating",
                "twin_avg_stars",
                "twin_votes",
                "passion_rate_5star",
                "twin_lift_score",
            ]
        ].to_string(index=False)
    )
