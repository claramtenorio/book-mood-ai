from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

from src.etl.load import PROCESSED_DATA_PATH
from src.etl.transform import _normalize_text_key
from src.recsys.collaborative import TasteTwinEngine, build_or_load_cf_artifacts

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

ARCHETYPE_MODEL_PATH = Path("data/processed/reader_archetypes.joblib")
ARCHETYPE_SUMMARY_PATH = Path("data/processed/reader_archetypes_summary.parquet")
USER_CLUSTERS_PATH = Path("data/processed/user_clusters.parquet")

EDITORIAL_ARCHETYPE_NAMES = {
    0: "Contadores de Sagas Históricas & Dramas",
    1: "Apaixonados por Romance Intenso & Paranormal",
    2: "Arquitetos de Fantasia Épica",
    3: "Exploradores de Clássicos & Filosofia",
    4: "Pais, Educadores & Leitores Infantis",
    5: "Guardiões de Sagas Mágicas",
    6: "Clube do Livro Contemporâneo & Suspense",
}


def _map_cf_books_to_genres(
    cf_books_df: pd.DataFrame,
    catalog_path: Path = PROCESSED_DATA_PATH,
) -> dict[int, list[str]]:
    """Map goodbooks-10k 0-based book column indices to standardized genres from our 42k catalog."""
    if not catalog_path.exists():
        return {}

    catalog_df = pd.read_parquet(catalog_path, columns=["title", "genres", "num_ratings"])
    catalog_df["norm_title"] = catalog_df["title"].apply(
        lambda x: _normalize_text_key(x, strip_parentheses=True)
    )
    genre_lookup = (
        catalog_df.sort_values("num_ratings", ascending=False)
        .drop_duplicates("norm_title")
        .set_index("norm_title")["genres"]
        .to_dict()
    )

    col_to_genres: dict[int, list[str]] = {}
    for col_idx, row in cf_books_df.iterrows():
        nt = _normalize_text_key(str(row["title"]), strip_parentheses=True)
        genres = genre_lookup.get(nt)
        if isinstance(genres, (list, np.ndarray)):
            col_to_genres[int(col_idx)] = [str(g) for g in genres[:4]]
    return col_to_genres


def _build_positive_affinity_matrix(
    raw_matrix: sparse.csr_matrix,
    centered_matrix: sparse.csr_matrix,
) -> sparse.csr_matrix:
    """Create a taste-signal matrix combining positive love (4-5★) and centered lift."""
    # Emphasize books a reader actually loved (4★ = +1, 5★ = +2) while keeping dislike signal (-1/-2)
    shifted = raw_matrix.copy().astype(np.float32)
    shifted.data = shifted.data - 3.0
    # Blend raw sentiment around neutral 3★ with personal mean-centered deviation
    blended = (0.5 * shifted + 0.5 * centered_matrix).tocsr()
    return blended


class ReaderArchetypeModel:
    """Clusters 53k+ real readers into behavioral archetypes and classifies new reader profiles."""

    def __init__(
        self,
        n_clusters: int = 7,
        n_components: int = 30,
        random_state: int = 42,
    ) -> None:
        self.n_clusters = n_clusters
        self.n_components = n_components
        self.random_state = random_state

        self.svd: Optional[TruncatedSVD] = None
        self.kmeans: Optional[KMeans] = None
        self.centroids_norm: Optional[np.ndarray] = None
        self.cluster_profiles: Optional[pd.DataFrame] = None
        self.silhouette: Optional[float] = None
        self.archetype_names: dict[int, str] = {}
        self.user_labels_: Optional[np.ndarray] = None

    def fit(
        self,
        centered_matrix: Optional[sparse.csr_matrix] = None,
        raw_matrix: Optional[sparse.csr_matrix] = None,
        cf_books_df: Optional[pd.DataFrame] = None,
    ) -> ReaderArchetypeModel:
        """Fit TruncatedSVD + L2 Normalization (Spherical K-Means) on all 53,424 readers."""
        if centered_matrix is None or raw_matrix is None or cf_books_df is None:
            centered_matrix, raw_matrix, cf_books_df = build_or_load_cf_artifacts()

        logger.info(
            "Building taste-signal matrix for %d readers x %d books...",
            raw_matrix.shape[0],
            raw_matrix.shape[1],
        )
        taste_matrix = _build_positive_affinity_matrix(raw_matrix, centered_matrix)

        logger.info("Running TruncatedSVD (n_components=%d)...", self.n_components)
        self.svd = TruncatedSVD(
            n_components=self.n_components,
            random_state=self.random_state,
        )
        user_latent = self.svd.fit_transform(taste_matrix).astype(np.float64)
        explained = float(self.svd.explained_variance_ratio_.sum())
        logger.info("SVD explained variance (top %d components): %.2f%%", self.n_components, explained * 100)

        # L2 normalization -> Spherical K-Means (clusters by taste direction, not reading volume)
        user_latent_norm = normalize(user_latent, norm="l2", axis=1)

        logger.info("Clustering %d readers into k=%d archetypes...", len(user_latent_norm), self.n_clusters)
        self.kmeans = KMeans(
            n_clusters=self.n_clusters,
            n_init=10,
            random_state=self.random_state,
        )
        labels = self.kmeans.fit_predict(user_latent_norm)
        self.user_labels_ = labels
        self.centroids_norm = normalize(self.kmeans.cluster_centers_, norm="l2", axis=1)

        # Evaluate clustering quality on a deterministic 10,000-reader sample (cosine metric)
        rng = np.random.default_rng(self.random_state)
        sample_idx = rng.choice(len(user_latent_norm), size=min(10_000, len(user_latent_norm)), replace=False)
        self.silhouette = float(
            silhouette_score(user_latent_norm[sample_idx], labels[sample_idx], metric="cosine")
        )
        logger.info("Cosine Silhouette Score (10k sample): %.4f", self.silhouette)

        self.cluster_profiles = self._profile_clusters(
            labels=labels,
            raw_matrix=raw_matrix,
            cf_books_df=cf_books_df,
        )

        # Persist model & summary artifacts
        ARCHETYPE_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "n_clusters": self.n_clusters,
                "n_components": self.n_components,
                "random_state": self.random_state,
                "svd": self.svd,
                "kmeans": self.kmeans,
                "centroids_norm": self.centroids_norm,
                "cluster_profiles": self.cluster_profiles,
                "silhouette": self.silhouette,
                "archetype_names": self.archetype_names,
                "user_labels_": self.user_labels_,
            },
            ARCHETYPE_MODEL_PATH,
        )
        self.cluster_profiles.to_parquet(ARCHETYPE_SUMMARY_PATH, index=False, engine="pyarrow")
        pd.DataFrame({"user_id": np.arange(1, len(labels) + 1), "cluster_id": labels}).to_parquet(
            USER_CLUSTERS_PATH, index=False, engine="pyarrow"
        )
        logger.info("Saved archetype model to %s and summary to %s.", ARCHETYPE_MODEL_PATH, ARCHETYPE_SUMMARY_PATH)
        return self

    def _profile_clusters(
        self,
        labels: np.ndarray,
        raw_matrix: sparse.csr_matrix,
        cf_books_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Characterize each cluster via signature books (Lift), top genres, and rating behavior."""
        col_to_genres = _map_cf_books_to_genres(cf_books_df)
        loved_matrix = (raw_matrix >= 4.0).astype(np.float32)

        # Global love rate per book (% of all 53k readers who rated the book 4-5★)
        n_total_users = raw_matrix.shape[0]
        global_love_rate = np.asarray(loved_matrix.sum(axis=0)).ravel() / n_total_users

        rows: list[dict[str, Any]] = []
        for cid in range(self.n_clusters):
            member_idx = np.where(labels == cid)[0]
            n_members = len(member_idx)
            sub_raw = raw_matrix[member_idx, :]
            sub_loved = loved_matrix[member_idx, :]

            # Cluster love rate per book & Lift vs. global population
            cluster_love_rate = np.asarray(sub_loved.sum(axis=0)).ravel() / max(n_members, 1)
            # Smoothed lift highlights books disproportionately loved by THIS tribe
            lift = (cluster_love_rate + 0.005) / (global_love_rate + 0.015)

            # Require at least 2% of cluster members to have loved the book for clean interpretability
            eligible_sig = cluster_love_rate >= 0.02
            sig_scores = np.where(eligible_sig, lift, -1.0)
            top_book_cols = np.argsort(sig_scores)[::-1][:6]

            signature_titles = [
                f"{cf_books_df.iloc[c]['title']} (lift={lift[c]:.1f}x)"
                for c in top_book_cols
                if sig_scores[c] > 0
            ]

            # Aggregate genres across top 15 signature books
            top_15_cols = np.argsort(sig_scores)[::-1][:15]
            genre_counts: dict[str, int] = {}
            for c in top_15_cols:
                if sig_scores[c] <= 0:
                    continue
                for g in col_to_genres.get(int(c), []):
                    if g.lower() not in {"fiction", "audiobook"}:
                        genre_counts[g] = genre_counts.get(g, 0) + 1
            top_genres = [
                g for g, _ in sorted(genre_counts.items(), key=lambda kv: kv[1], reverse=True)[:4]
            ]

            # Behavioral metrics of this reader tribe
            all_ratings = sub_raw.data
            avg_star = float(all_ratings.mean()) if len(all_ratings) else 0.0
            pct_5star = float((all_ratings == 5.0).mean()) if len(all_ratings) else 0.0
            avg_books_read = float(sub_raw.nnz / max(n_members, 1))

            default_name = EDITORIAL_ARCHETYPE_NAMES.get(cid, f"Archetype {cid}")
            self.archetype_names[cid] = default_name

            rows.append(
                {
                    "cluster_id": cid,
                    "archetype_name": default_name,
                    "n_readers": n_members,
                    "share_pct": round(100.0 * n_members / n_total_users, 2),
                    "avg_rating_given": round(avg_star, 2),
                    "pct_5star_given": round(100.0 * pct_5star, 1),
                    "avg_books_rated": round(avg_books_read, 1),
                    "top_genres": ", ".join(top_genres),
                    "signature_books": " | ".join(signature_titles[:5]),
                }
            )

        return pd.DataFrame(rows).sort_values("n_readers", ascending=False).reset_index(drop=True)

    @classmethod
    def load_or_fit(cls, n_clusters: int = 7, force_refit: bool = False) -> ReaderArchetypeModel:
        """Load cached archetype model or train it if missing."""
        if not force_refit and ARCHETYPE_MODEL_PATH.exists():
            logger.info("Loading cached ReaderArchetypeModel from %s...", ARCHETYPE_MODEL_PATH)
            try:
                loaded = joblib.load(ARCHETYPE_MODEL_PATH)
                if isinstance(loaded, dict):
                    model = cls(
                        n_clusters=loaded["n_clusters"],
                        n_components=loaded["n_components"],
                        random_state=loaded["random_state"],
                    )
                    model.svd = loaded["svd"]
                    model.kmeans = loaded["kmeans"]
                    model.centroids_norm = loaded["centroids_norm"]
                    model.cluster_profiles = loaded["cluster_profiles"]
                    model.silhouette = loaded["silhouette"]
                    model.archetype_names = loaded["archetype_names"]
                    model.user_labels_ = loaded["user_labels_"]
                    return model
                return loaded
            except Exception as exc:
                logger.warning("Incompatible cached archetype file (%s); refitting cleanly...", exc)
        return cls(n_clusters=n_clusters).fit()

    def classify_reader(
        self,
        user_ratings: dict[str, int],
        cf_engine: Optional[TasteTwinEngine] = None,
    ) -> dict[str, Any]:
        """Project a reader's ratings into the SVD space and compute affinity to all archetypes."""
        if self.svd is None or self.centroids_norm is None or self.cluster_profiles is None:
            raise RuntimeError("Model must be fitted before classifying readers.")

        engine = cf_engine or TasteTwinEngine()

        # Prefer Taste Twins cluster voting when user_labels_ are available (captures love/hate nuance)
        if self.user_labels_ is not None:
            twin_indices, twin_sims, matched_cols = engine.find_taste_twins(
                user_ratings=user_ratings,
                top_n_twins=150,
                min_overlap=2,
            )
            if len(twin_indices) >= 10:
                twin_clusters = self.user_labels_[twin_indices]
                cluster_weights = np.bincount(
                    twin_clusters, weights=twin_sims, minlength=self.n_clusters
                )
                total_w = float(cluster_weights.sum()) or 1.0
                pct_shares = 100.0 * cluster_weights / total_w
                ranking = np.argsort(pct_shares)[::-1]
                matched_titles = [
                    t for t in user_ratings if engine.resolve_book_col(t) is not None
                ]
                breakdown = []
                for cid in ranking:
                    profile_row = self.cluster_profiles[self.cluster_profiles["cluster_id"] == cid].iloc[0]
                    breakdown.append(
                        {
                            "cluster_id": int(cid),
                            "archetype_name": self.archetype_names.get(int(cid), profile_row["archetype_name"]),
                            "twin_weight": round(float(cluster_weights[cid]), 3),
                            "affinity_pct": round(float(pct_shares[cid]), 1),
                            "top_genres": profile_row["top_genres"],
                        }
                    )
                return {
                    "method": "taste_twins_voting",
                    "n_twins_used": int(len(twin_indices)),
                    "primary_archetype": breakdown[0],
                    "secondary_archetype": breakdown[1],
                    "matched_books": matched_titles,
                    "affinity_breakdown": breakdown,
                }

        n_books = self.svd.components_.shape[1]

        cols: list[int] = []
        vals: list[float] = []
        matched_titles: list[str] = []

        valid_stars = [float(s) for s in user_ratings.values()]
        user_mean = float(np.mean(valid_stars)) if valid_stars else 3.0

        for title, stars in user_ratings.items():
            col = engine.resolve_book_col(title)
            if col is not None:
                cols.append(col)
                # Same blended signal used during fit: 0.5*(r - 3) + 0.5*(r - user_mean)
                signal = 0.5 * (float(stars) - 3.0) + 0.5 * (float(stars) - user_mean)
                vals.append(signal)
                matched_titles.append(title)

        if not cols:
            raise ValueError("None of the provided books matched goodbooks-10k for archetype classification.")

        user_sparse = sparse.csr_matrix(
            (np.array(vals, dtype=np.float32), (np.zeros(len(cols), dtype=np.int32), np.array(cols, dtype=np.int32))),
            shape=(1, n_books),
        )
        user_latent = self.svd.transform(user_sparse).astype(np.float64)
        user_latent_norm = normalize(user_latent, norm="l2", axis=1)[0]

        # Cosine similarity to every archetype centroid (via einsum, no macOS Accelerate warnings)
        sims = np.einsum("ij,j->i", self.centroids_norm, user_latent_norm, dtype=np.float64)

        # Convert cosine similarities to intuitive 0-100% radar affinity shares (temperature softmax)
        shifted_logits = (sims - np.max(sims)) * 4.0
        exp_scores = np.exp(shifted_logits)
        pct_shares = 100.0 * exp_scores / np.sum(exp_scores)

        ranking = np.argsort(sims)[::-1]
        breakdown = []
        for cid in ranking:
            profile_row = self.cluster_profiles[self.cluster_profiles["cluster_id"] == cid].iloc[0]
            breakdown.append(
                {
                    "cluster_id": int(cid),
                    "archetype_name": self.archetype_names.get(int(cid), profile_row["archetype_name"]),
                    "cosine_similarity": round(float(sims[cid]), 4),
                    "affinity_pct": round(float(pct_shares[cid]), 1),
                    "top_genres": profile_row["top_genres"],
                }
            )

        return {
            "primary_archetype": breakdown[0],
            "secondary_archetype": breakdown[1],
            "matched_books": matched_titles,
            "affinity_breakdown": breakdown,
        }


if __name__ == "__main__":
    model = ReaderArchetypeModel.load_or_fit(n_clusters=7, force_refit=True)

    print(f"\n=== DESCOBERTA DE ARQUÉTIPOS (53.424 LEITORES | Cosine Silhouette = {model.silhouette:.4f}) ===\n")
    for _, row in model.cluster_profiles.iterrows():
        print(
            f"[Cluster {row['cluster_id']}] {row['archetype_name']} "
            f"— {row['n_readers']:,} leitores ({row['share_pct']}%)"
        )
        print(
            f"   Comportamento: média dada {row['avg_rating_given']}★ | "
            f"{row['pct_5star_given']}% notas 5★ | {row['avg_books_rated']} livros/leitor"
        )
        print(f"   Top Gêneros:   {row['top_genres']}")
        print(f"   Livros-Assinatura: {row['signature_books']}\n")

    clara_profile = {
        "Six of Crows": 5,
        "The Hunger Games": 5,
        "The Secret History": 5,
        "It Ends with Us": 1,
        "A Court of Thorns and Roses": 1,
    }
    classification = model.classify_reader(clara_profile)
    print("=== CLASSIFICAÇÃO DO PERFIL DA CLARA ===")
    print(f"Livros mapeados: {classification['matched_books']}")
    print(
        f"Arquétipo Principal:  {classification['primary_archetype']['archetype_name']} "
        f"({classification['primary_archetype']['affinity_pct']}%)"
    )
    print(
        f"Arquétipo Secundário: {classification['secondary_archetype']['archetype_name']} "
        f"({classification['secondary_archetype']['affinity_pct']}%)"
    )
    print("\nDistribuição Completa (base para o Gráfico de Radar no Streamlit):")
    print(pd.DataFrame(classification["affinity_breakdown"]).to_string(index=False))
