from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.etl.load import PROCESSED_DATA_PATH

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

TRENDS_SUMMARY_PATH = Path("data/processed/genre_trends_summary.parquet")

GENRE_ALIASES: dict[str, str] = {
    "sci-fi": "Science Fiction",
    "science fiction fantasy": "Science Fiction",
    "young-adult": "Young Adult",
    "ya": "Young Adult",
    "childrens": "Children's",
    "children's literature": "Children's",
    "mystery thriller": "Thriller",
    "crime thriller": "Thriller",
}

CURATED_LITERARY_NICHES: set[str] = {
    "Fantasy",
    "Young Adult",
    "Romance",
    "Thriller",
    "Mystery",
    "Suspense",
    "Crime",
    "Horror",
    "Science Fiction",
    "Historical Fiction",
    "Classics",
    "Contemporary",
    "Literary Fiction",
    "Epic Fantasy",
    "High Fantasy",
    "Urban Fantasy",
    "Paranormal",
    "Graphic Novels",
    "Manga",
    "Philosophy",
    "Psychology",
    "History",
    "Biography",
    "Memoir",
    "Picture Books",
    "Children's",
    "Poetry",
    "Adventure",
}


def _canonicalize_genre(raw_genre: str) -> Optional[str]:
    """Normalize genre label and keep only curated editorial/literary niches."""
    cleaned = " ".join(str(raw_genre).strip().split())
    if not cleaned:
        return None
    lower = cleaned.lower()
    if lower in GENRE_ALIASES:
        canonical = GENRE_ALIASES[lower]
    else:
        # Title-case cleanly while preserving standard acronyms/labels
        canonical = cleaned.title()
    return canonical if canonical in CURATED_LITERARY_NICHES else None


def _extract_star_counts(ratings_by_stars: Any) -> Optional[np.ndarray]:
    """Extract [5★, 4★, 3★, 2★, 1★] counts from list/ndarray if available."""
    if isinstance(ratings_by_stars, (list, np.ndarray)) and len(ratings_by_stars) >= 5:
        arr = np.array([float(x) for x in ratings_by_stars[:5]], dtype=np.float64)
        if arr.sum() > 0:
            return arr
    return None


def compute_genre_trends(
    catalog_path: Path = PROCESSED_DATA_PATH,
    min_books_per_genre: int = 50,
    top_n_genres: int = 20,
    save_artifact: bool = True,
) -> pd.DataFrame:
    """Compute editorial trend metrics per curated literary genre/niche."""
    if not catalog_path.exists():
        raise FileNotFoundError(
            f"Catalog not found at {catalog_path}. Run the ETL pipeline first."
        )

    df = pd.read_parquet(catalog_path)
    logger.info("Computing curated literary trends across %d catalog books...", len(df))

    records: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        genres = row.get("genres")
        if not isinstance(genres, (list, np.ndarray)) or len(genres) == 0:
            continue

        stars_arr = _extract_star_counts(row.get("ratings_by_stars"))
        book_5star = float(stars_arr[0]) if stars_arr is not None else np.nan
        book_total_star_votes = float(stars_arr.sum()) if stars_arr is not None else np.nan

        seen_in_book: set[str] = set()
        for raw_g in genres[:6]:
            canonical = _canonicalize_genre(str(raw_g))
            if canonical and canonical not in seen_in_book:
                seen_in_book.add(canonical)
                records.append(
                    {
                        "genre": canonical,
                        "book_id": row.get("book_id", idx),
                        "rating": float(row.get("rating", np.nan)),
                        "bayesian_rating": float(row.get("bayesian_rating", np.nan)),
                        "num_ratings": float(row.get("num_ratings", 0.0)),
                        "votes_5star": book_5star,
                        "star_votes_total": book_total_star_votes,
                    }
                )

    if not records:
        return pd.DataFrame()

    expanded = pd.DataFrame(records)

    grouped = expanded.groupby("genre", as_index=False).agg(
        n_books=("book_id", "nunique"),
        avg_rating=("rating", "mean"),
        avg_bayesian_rating=("bayesian_rating", "mean"),
        median_ratings_volume=("num_ratings", "median"),
        mean_ratings_volume=("num_ratings", "mean"),
        total_ratings_volume=("num_ratings", "sum"),
        sum_5star=("votes_5star", "sum"),
        sum_star_votes=("star_votes_total", "sum"),
    )

    grouped = grouped[grouped["n_books"] >= min_books_per_genre].copy()
    if grouped.empty:
        return grouped

    with np.errstate(divide="ignore", invalid="ignore"):
        passion_pct = np.where(
            grouped["sum_star_votes"] > 0,
            100.0 * grouped["sum_5star"] / grouped["sum_star_votes"],
            np.nan,
        )

    grouped["passion_rate_pct"] = np.round(passion_pct, 2)
    grouped["avg_rating"] = grouped["avg_rating"].round(3)
    grouped["avg_bayesian_rating"] = grouped["avg_bayesian_rating"].round(3)
    grouped["median_ratings_volume"] = grouped["median_ratings_volume"].round(0)
    grouped["mean_ratings_volume"] = grouped["mean_ratings_volume"].round(0)

    log_hype = np.log10(grouped["mean_ratings_volume"].clip(lower=1.0))
    hype_z = (log_hype - log_hype.mean()) / max(float(log_hype.std()), 1e-6)
    qual_z = (grouped["avg_rating"] - grouped["avg_rating"].mean()) / max(
        float(grouped["avg_rating"].std()), 1e-6
    )

    grouped["hype_index"] = np.round(log_hype, 2)
    grouped["hype_vs_rating_gap"] = np.round(hype_z - qual_z, 2)

    def _classify_niche(row: pd.Series) -> str:
        if pd.notna(row["passion_rate_pct"]) and row["hype_vs_rating_gap"] >= 0.6:
            return "Alto Hype / Pressão de Nota"
        if (
            pd.notna(row["passion_rate_pct"])
            and row["passion_rate_pct"] >= float(grouped["passion_rate_pct"].median())
            and row["hype_vs_rating_gap"] < 0
        ):
            return "Alta Retenção de 5★ / Nicho Forte"
        if row["avg_rating"] >= float(grouped["avg_rating"].median()):
            return "Consenso Sólido"
        return "Dispersão / Crítico"

    grouped["niche_quadrant"] = grouped.apply(_classify_niche, axis=1)

    ranked = (
        grouped.sort_values(
            by=["passion_rate_pct", "n_books"],
            ascending=[False, False],
            na_position="last",
        )
        .head(top_n_genres)
        .reset_index(drop=True)
    )

    if save_artifact:
        TRENDS_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = TRENDS_SUMMARY_PATH.with_suffix(".parquet.tmp")
        ranked.to_parquet(tmp_path, index=False, engine="pyarrow")
        tmp_path.replace(TRENDS_SUMMARY_PATH)
        logger.info("Saved curated trends summary to %s (%d genres).", TRENDS_SUMMARY_PATH, len(ranked))

    return ranked


def build_passion_vs_hype_chart(trends_df: pd.DataFrame) -> go.Figure:
    """Interactive scatter plot: 5-star passion rate vs. hype index (log10 average ratings)."""
    fig = go.Figure()
    if trends_df.empty:
        return fig

    for quadrant, sub in trends_df.groupby("niche_quadrant"):
        fig.add_trace(
            go.Scatter(
                x=sub["hype_index"],
                y=sub["passion_rate_pct"],
                mode="markers+text",
                name=str(quadrant),
                text=sub["genre"],
                textposition="top center",
                marker=dict(
                    size=np.clip(np.sqrt(sub["n_books"]) * 0.9, 10, 28),
                    opacity=0.85,
                ),
                customdata=np.stack(
                    [sub["n_books"], sub["avg_rating"], sub["hype_vs_rating_gap"]],
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>%{text}</b><br>"
                    "Retenção 5★: %{y:.2f}%<br>"
                    "Índice de Hype (log10): %{x:.2f}<br>"
                    "Obras: %{customdata[0]:.0f} | Nota média: %{customdata[1]:.2f}<br>"
                    "Gap Hype vs. Nota: %{customdata[2]:+.2f}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title="Radar de Nichos Literários: Retenção de 5 Estrelas vs. Índice de Hype",
        xaxis_title="Índice de Hype (log10 da média de avaliações por obra)",
        yaxis_title="Retenção de 5 Estrelas (%)",
        template="plotly_white",
        hovermode="closest",
    )
    return fig


def build_top_passion_bar_chart(trends_df: pd.DataFrame, top_n: int = 10) -> go.Figure:
    """Horizontal bar chart of top literary niches by 5-star retention rate."""
    if trends_df.empty:
        return go.Figure()

    top_df = (
        trends_df.dropna(subset=["passion_rate_pct"])
        .sort_values("passion_rate_pct", ascending=True)
        .tail(top_n)
    )

    fig = go.Figure(
        go.Bar(
            x=top_df["passion_rate_pct"],
            y=top_df["genre"],
            orientation="h",
            text=[f"{v:.1f}%" for v in top_df["passion_rate_pct"]],
            textposition="outside",
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Retenção 5★: %{x:.2f}%<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title=f"Top {len(top_df)} Nichos Literários por Retenção de 5 Estrelas",
        xaxis_title="Percentual de Avaliações 5 Estrelas (%)",
        yaxis_title="Gênero / Nicho Literário",
        template="plotly_white",
    )
    return fig


def build_trends_executive_summary(trends_df: pd.DataFrame) -> dict[str, str]:
    """Generate structured factual insights (What happened / Why / What to do next)."""
    if trends_df.empty:
        return {
            "what_happened": "Sem dados suficientes para calcular tendências de nicho.",
            "why_it_happened": "Catálogo vazio ou filtro restritivo demais.",
            "what_to_do": "Execute o pipeline ETL para gerar o catálogo processado.",
        }

    valid_passion = trends_df.dropna(subset=["passion_rate_pct"])
    top_passion = valid_passion.iloc[0] if not valid_passion.empty else trends_df.iloc[0]
    high_hype = trends_df.sort_values("hype_vs_rating_gap", ascending=False).iloc[0]

    what_happened = (
        f"Entre os nichos literários analisados, '{top_passion['genre']}' lidera a retenção de 5 estrelas "
        f"({top_passion['passion_rate_pct']:.1f}% em {int(top_passion['n_books'])} obras), enquanto "
        f"'{high_hype['genre']}' concentra o maior descolamento de hype vs. nota média "
        f"(gap {high_hype['hype_vs_rating_gap']:+.2f}, nota média {high_hype['avg_rating']:.2f})."
    )
    why_it_happened = (
        "Gêneros de grande apelo popular acumulam volumes altos e públicos diversos, o que "
        "pressiona a nota média para baixo mesmo com forte base de fãs, enquanto nichos de "
        "afinidade específica concentram leitores com maior propensão a avaliar com 5 estrelas."
    )
    what_to_do = (
        "Na aba de descoberta e analytics, combinar o filtro por nicho literário com o controle de "
        "serendipidade ajuda a separar obras com alta retenção de 5 estrelas daquelas puxadas apenas "
        "pelo volume de exposição."
    )
    return {
        "what_happened": what_happened,
        "why_it_happened": why_it_happened,
        "what_to_do": what_to_do,
    }


def save_trends_charts(
    trends_df: pd.DataFrame,
    output_dir: Path = Path("data/processed/trends_charts"),
) -> dict[str, Path]:
    """Save interactive Plotly charts as standalone HTML files for inspection."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig_scatter = build_passion_vs_hype_chart(trends_df)
    fig_bar = build_top_passion_bar_chart(trends_df, top_n=10)

    scatter_path = output_dir / "passion_vs_hype.html"
    bar_path = output_dir / "top_passion_niches.html"

    fig_scatter.write_html(str(scatter_path), include_plotlyjs="cdn")
    fig_bar.write_html(str(bar_path), include_plotlyjs="cdn")
    logger.info("Saved HTML charts to %s and %s", scatter_path, bar_path)
    return {"scatter": scatter_path, "bar": bar_path}


if __name__ == "__main__":
    trends_table = compute_genre_trends(min_books_per_genre=50, top_n_genres=20)
    print("\n=== TOP 12 NICHOS LITERÁRIOS POR RETENÇÃO DE 5 ESTRELAS ===")
    cols = [
        "genre",
        "n_books",
        "avg_rating",
        "passion_rate_pct",
        "hype_index",
        "hype_vs_rating_gap",
        "niche_quadrant",
    ]
    print(trends_table[cols].head(12).to_string(index=False))

    print("\n=== MAIOR DESCOLAMENTO HYPE VS. NOTA MÉDIA ===")
    print(
        trends_table.sort_values("hype_vs_rating_gap", ascending=False)[cols]
        .head(5)
        .to_string(index=False)
    )

    summary = build_trends_executive_summary(trends_table)
    print("\n=== RESUMO EXECUTIVO (ESTRUTURA PARA AI INSIGHTS) ===")
    print("O que aconteceu:", summary["what_happened"])
    print("Por que aconteceu:", summary["why_it_happened"])
    print("O que fazer agora:", summary["what_to_do"])

    saved_paths = save_trends_charts(trends_table)
    print(
        f"\nGráficos HTML salvos em: {saved_paths['scatter']} e {saved_paths['bar']}"
    )
