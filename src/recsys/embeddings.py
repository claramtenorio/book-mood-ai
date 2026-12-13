from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from src.etl.load import PROCESSED_DATA_PATH

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDINGS_PATH = Path("data/processed/book_embeddings.npy")
EMBEDDING_INDEX_PATH = Path("data/processed/embedding_index.parquet")


def get_compute_device() -> str:
    """Select the fastest available compute device (Apple Silicon MPS, CUDA, or CPU)."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _format_genres(genres: Any) -> str:
    """Safely format genres loaded from Parquet (list or numpy ndarray) into a string."""
    if isinstance(genres, (list, np.ndarray)):
        cleaned = [str(g).strip() for g in genres if str(g).strip()]
        return ", ".join(cleaned[:6])
    return ""


def build_vibe_text(row: pd.Series) -> str:
    """Build a pure atmosphere/vibe text (genres + synopsis, omitting title to avoid franchise leakage)."""
    genres_str = _format_genres(row.get("genres"))
    description = str(row.get("description", "")).strip()
    desc_snippet = description[:500]

    parts: list[str] = []
    if genres_str:
        parts.append(f"Genres: {genres_str}.")
    if desc_snippet:
        parts.append(f"Synopsis: {desc_snippet}")
    return " ".join(parts)


def compute_cosine_scores(embeddings: np.ndarray, query_vec: np.ndarray) -> np.ndarray:
    """Compute exact cosine similarity via float64 dot product (avoids macOS Accelerate float32 warnings)."""
    return np.einsum("ij,j->i", embeddings, query_vec, dtype=np.float64)


def generate_catalog_embeddings(
    catalog_path: Path = PROCESSED_DATA_PATH,
    embeddings_path: Path = EMBEDDINGS_PATH,
    index_path: Path = EMBEDDING_INDEX_PATH,
    model_name: str = MODEL_NAME,
    batch_size: int = 128,
    force_recompute: bool = False,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Generate (or load cached) L2-normalized semantic embeddings for the full catalog."""
    if not catalog_path.exists():
        raise FileNotFoundError(
            f"Catalog not found at {catalog_path}. Run `python3 -m src.etl.load` first."
        )

    catalog_df = pd.read_parquet(catalog_path).reset_index(drop=True)

    if not force_recompute and embeddings_path.exists() and index_path.exists():
        cached_index = pd.read_parquet(index_path)
        if len(cached_index) == len(catalog_df) and (
            cached_index["book_id"].astype(str).values
            == catalog_df["book_id"].astype(str).values
        ).all():
            logger.info(
                "Loaded cached embeddings from %s (%d books).",
                embeddings_path,
                len(catalog_df),
            )
            return np.load(embeddings_path), catalog_df

    device = get_compute_device()
    logger.info("Loading embedding model '%s' on device='%s'...", model_name, device)
    model = SentenceTransformer(model_name, device=device)

    logger.info("Building pure vibe texts (no title leakage) for %d books...", len(catalog_df))
    vibe_texts = catalog_df.apply(build_vibe_text, axis=1).tolist()

    logger.info("Encoding %d books (batch_size=%d)...", len(vibe_texts), batch_size)
    embeddings = model.encode(
        vibe_texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    embeddings_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_emb = embeddings_path.with_suffix(".tmp.npy")
    np.save(tmp_emb, embeddings)
    tmp_emb.replace(embeddings_path)

    tmp_idx = index_path.with_suffix(".parquet.tmp")
    catalog_df[["book_id"]].to_parquet(tmp_idx, index=False, engine="pyarrow")
    tmp_idx.replace(index_path)

    size_mb = embeddings_path.stat().st_size / (1024 * 1024)
    logger.info(
        "Saved embeddings matrix %s to %s (%.2f MB).",
        embeddings.shape,
        embeddings_path,
        size_mb,
    )
    return embeddings, catalog_df


def search_by_mood(
    mood_query: str,
    embeddings: np.ndarray,
    catalog_df: pd.DataFrame,
    model: Optional[SentenceTransformer] = None,
    top_k: int = 5,
    min_ratings: int = 100,
) -> pd.DataFrame:
    """Find books closest in cosine similarity to a free-text mood description (PT or EN)."""
    if model is None:
        model = SentenceTransformer(MODEL_NAME, device=get_compute_device())

    query_vec = model.encode(
        [mood_query],
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)[0]

    scores = compute_cosine_scores(embeddings, query_vec)
    eligible_mask = catalog_df["num_ratings"].values >= min_ratings
    masked_scores = np.where(eligible_mask, scores, -1.0)

    top_indices = np.argsort(masked_scores)[::-1][:top_k]
    results = catalog_df.iloc[top_indices][
        ["title", "author", "language", "bayesian_rating", "num_ratings"]
    ].copy()
    results["cosine_similarity"] = np.round(masked_scores[top_indices], 4)
    return results


def search_similar_books(
    book_title: str,
    embeddings: np.ndarray,
    catalog_df: pd.DataFrame,
    top_k: int = 5,
    min_ratings: int = 100,
    exclude_same_author: bool = True,
) -> pd.DataFrame:
    """Find books with the closest semantic vibe to a given book in the catalog."""
    matches = catalog_df[
        catalog_df["title"].str.lower() == book_title.strip().lower()
    ]
    if matches.empty:
        matches = catalog_df[
            catalog_df["title"].str.lower().str.contains(book_title.strip().lower(), na=False)
        ]
    if matches.empty:
        raise ValueError(f"Book '{book_title}' not found in catalog.")

    target_idx = matches.index[0]
    target_vec = embeddings[target_idx]
    target_author = str(catalog_df.loc[target_idx, "author"]).strip().lower()

    scores = compute_cosine_scores(embeddings, target_vec)
    eligible_mask = catalog_df["num_ratings"].values >= min_ratings
    eligible_mask[target_idx] = False
    if exclude_same_author:
        same_author_mask = catalog_df["author"].str.strip().str.lower().values == target_author
        eligible_mask = eligible_mask & (~same_author_mask)

    masked_scores = np.where(eligible_mask, scores, -1.0)
    top_indices = np.argsort(masked_scores)[::-1][:top_k]

    results = catalog_df.iloc[top_indices][
        ["title", "author", "language", "bayesian_rating", "num_ratings"]
    ].copy()
    results["cosine_similarity"] = np.round(masked_scores[top_indices], 4)
    return results


if __name__ == "__main__":
    emb_matrix, df_catalog = generate_catalog_embeddings()
    shared_model = SentenceTransformer(MODEL_NAME, device=get_compute_device())

    mood_prompt = (
        "atmosfera melancólica e chuvosa, mistério psicológico em uma universidade antiga, "
        "segredos sombrios entre amigos"
    )
    print(f"\n=== MOOD SEARCH (PT): '{mood_prompt}' ===")
    print(
        search_by_mood(mood_prompt, emb_matrix, df_catalog, model=shared_model, top_k=5)
        .to_string(index=False)
    )

    seed_book = "The Hunger Games"
    print(f"\n=== SIMILAR VIBE TO: '{seed_book}' ===")
    print(
        search_similar_books(seed_book, emb_matrix, df_catalog, top_k=5)
        .to_string(index=False)
    )
