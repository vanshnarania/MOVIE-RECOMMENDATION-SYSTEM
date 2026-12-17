"""Movie recommendation engine powered by Pandas and scikit-learn."""

from __future__ import annotations

import difflib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_DATA_PATH = Path(__file__).resolve().parent / "data" / "movies.csv"


class MovieNotFoundError(LookupError):
    """Raised when a requested movie title cannot be matched in the catalog."""


def _split_pipe_field(value: Any) -> list[str]:
    """Split a pipe-delimited metadata string into stripped, non-empty items."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    return [item.strip() for item in str(value).split("|") if item.strip()]


def _to_atomic_tokens(items: list[str], weight: int = 1) -> str:
    """Convert metadata phrases into underscore-joined tokens repeated by weight."""
    tokens: list[str] = []
    for item in items:
        normalized = "_".join(item.lower().split())
        if normalized:
            tokens.extend([normalized] * weight)
    return " ".join(tokens)


def _build_feature_soup(row: pd.Series) -> str:
    """Create a weighted text representation combining metadata and overview."""
    genres = _split_pipe_field(row["genres"])
    keywords = _split_pipe_field(row["keywords"])
    directors = _split_pipe_field(row["director"])
    cast = _split_pipe_field(row["cast"])
    overview = str(row["overview"] or "")

    parts = [
        _to_atomic_tokens(genres, weight=3),
        " ".join(genres).lower(),
        _to_atomic_tokens(keywords, weight=3),
        " ".join(keywords).lower(),
        _to_atomic_tokens(directors, weight=2),
        " ".join(directors).lower(),
        _to_atomic_tokens(cast, weight=2),
        " ".join(cast).lower(),
        overview.lower(),
    ]
    return " ".join(part for part in parts if part)


class MovieRecommender:
    """Content-based and hybrid movie recommender using TF-IDF + cosine similarity."""

    REQUIRED_COLUMNS = {
        "movie_id",
        "title",
        "year",
        "genres",
        "director",
        "cast",
        "keywords",
        "overview",
        "vote_average",
        "vote_count",
    }

    def __init__(self, movies_df: pd.DataFrame) -> None:
        missing = self.REQUIRED_COLUMNS - set(movies_df.columns)
        if missing:
            raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
        if movies_df.empty:
            raise ValueError("Dataset must contain at least one movie.")

        df = movies_df.copy().reset_index(drop=True)
        for col in ("title", "genres", "director", "cast", "keywords", "overview"):
            df[col] = df[col].fillna("").astype(str)
        df["movie_id"] = df["movie_id"].astype(int)
        df["year"] = df["year"].astype(int)
        df["vote_average"] = df["vote_average"].astype(float)
        df["vote_count"] = df["vote_count"].astype(int)

        df["_genres_list"] = df["genres"].apply(_split_pipe_field)
        df["_directors_list"] = df["director"].apply(_split_pipe_field)
        df["_cast_list"] = df["cast"].apply(_split_pipe_field)
        df["_keywords_list"] = df["keywords"].apply(_split_pipe_field)
        df["_soup"] = df.apply(_build_feature_soup, axis=1)

        # Compute IMDb-style Bayesian weighted rating and normalize to [0, 1]
        mean_vote = float(df["vote_average"].mean())
        min_votes = float(df["vote_count"].quantile(0.25))
        v = df["vote_count"].astype(float)
        r = df["vote_average"].astype(float)
        denom = (v + min_votes).replace(0.0, 1.0)
        df["weighted_rating"] = (v / denom) * r + (min_votes / denom) * mean_vote

        wr_min = float(df["weighted_rating"].min())
        wr_max = float(df["weighted_rating"].max())
        if wr_max > wr_min:
            df["_popularity_norm"] = (df["weighted_rating"] - wr_min) / (wr_max - wr_min)
        else:
            df["_popularity_norm"] = 0.5

        self.df = df
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(df["_soup"])
        self.similarity_matrix = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)

        self._title_to_idx = {
            title.strip().lower(): idx for idx, title in enumerate(df["title"])
        }

    @classmethod
    def from_csv(cls, csv_path: str | Path = DEFAULT_DATA_PATH) -> "MovieRecommender":
        """Load movie metadata from a CSV file and initialize the recommender."""
        df = pd.read_csv(csv_path)
        return cls(df)

    def get_genres(self) -> list[str]:
        """Return sorted unique genres available across the catalog."""
        genres = {g for genre_list in self.df["_genres_list"] for g in genre_list}
        return sorted(genres)

    def resolve_title(self, query: str) -> int:
        """Resolve a movie title query to its DataFrame index, allowing fuzzy matches."""
        cleaned = (query or "").strip()
        if not cleaned:
            raise MovieNotFoundError("Please provide a movie title.")

        lowered = cleaned.lower()
        if lowered in self._title_to_idx:
            return self._title_to_idx[lowered]

        # Substring match (preferring shorter/closer titles, e.g. 'Dune' -> 'Dune')
        substring_matches = [
            (len(title), idx)
            for idx, title in enumerate(self.df["title"])
            if lowered in title.lower()
        ]
        if substring_matches:
            substring_matches.sort(key=lambda item: item[0])
            return substring_matches[0][1]

        # Fuzzy match fallback for typos
        titles_lower = list(self._title_to_idx.keys())
        close = difflib.get_close_matches(lowered, titles_lower, n=1, cutoff=0.55)
        if close:
            return self._title_to_idx[close[0]]

        raise MovieNotFoundError(f"No movie matching '{cleaned}' was found in the catalog.")

    def _serialize_row(self, row: pd.Series) -> dict[str, Any]:
        """Convert a catalog DataFrame row into a JSON-friendly dictionary."""
        return {
            "movie_id": int(row["movie_id"]),
            "title": str(row["title"]),
            "year": int(row["year"]),
            "genres": list(row["genres"].split("|")) if row["genres"] else [],
            "director": list(row["director"].split("|")) if row["director"] else [],
            "cast": list(row["cast"].split("|")) if row["cast"] else [],
            "keywords": list(row["keywords"].split("|")) if row["keywords"] else [],
            "overview": str(row["overview"]),
            "vote_average": round(float(row["vote_average"]), 1),
            "vote_count": int(row["vote_count"]),
            "weighted_rating": round(float(row["weighted_rating"]), 2),
        }

    def _shared_reasons(self, source_idx: int, target_idx: int) -> list[str]:
        """Build human-readable explanations for why target_idx matches source_idx."""
        src = self.df.iloc[source_idx]
        tgt = self.df.iloc[target_idx]
        reasons: list[str] = []

        shared_directors = [
            d for d in src["_directors_list"] if d in tgt["_directors_list"]
        ]
        if shared_directors:
            reasons.append(f"Director: {', '.join(shared_directors)}")

        shared_genres = [g for g in src["_genres_list"] if g in tgt["_genres_list"]]
        if shared_genres:
            reasons.append(f"Genres: {', '.join(shared_genres)}")

        shared_cast = [c for c in src["_cast_list"] if c in tgt["_cast_list"]]
        if shared_cast:
            reasons.append(f"Cast: {', '.join(shared_cast[:2])}")

        shared_keywords = [
            k for k in src["_keywords_list"] if k in tgt["_keywords_list"]
        ]
        if shared_keywords:
            reasons.append(f"Themes: {', '.join(shared_keywords[:3])}")

        return reasons

    def _rank_candidates(
        self,
        similarities: np.ndarray,
        top_n: int,
        min_rating: float,
        genre: str | None,
        hybrid_weight: float,
        exclude_idx: int | None = None,
        source_idx: int | None = None,
    ) -> list[dict[str, Any]]:
        """Score, filter, and format top candidate recommendations."""
        clamped_weight = float(np.clip(hybrid_weight, 0.0, 1.0))
        pop_scores = self.df["_popularity_norm"].to_numpy()
        combined_scores = (
            similarities * (1.0 - clamped_weight) + pop_scores * clamped_weight
        )

        genre_lower = genre.strip().lower() if genre and genre.strip() else None
        candidates: list[tuple[float, int]] = []

        for idx in range(len(self.df)):
            if exclude_idx is not None and idx == exclude_idx:
                continue
            row = self.df.iloc[idx]
            if float(row["vote_average"]) < float(min_rating):
                continue
            if genre_lower and not any(
                g.lower() == genre_lower for g in row["_genres_list"]
            ):
                continue
            candidates.append((float(combined_scores[idx]), idx))

        candidates.sort(key=lambda item: (item[0], similarities[item[1]]), reverse=True)
        selected = candidates[: max(1, int(top_n))]

        results: list[dict[str, Any]] = []
        for score, idx in selected:
            item = self._serialize_row(self.df.iloc[idx])
            sim_pct = round(float(similarities[idx]) * 100, 1)
            item["similarity_score"] = round(float(similarities[idx]), 4)
            item["match_percent"] = sim_pct
            item["hybrid_score"] = round(score, 4)
            item["reasons"] = (
                self._shared_reasons(source_idx, idx)
                if source_idx is not None
                else []
            )
            results.append(item)
        return results

    def recommend_by_title(
        self,
        title: str,
        top_n: int = 6,
        min_rating: float = 0.0,
        genre: str | None = None,
        hybrid_weight: float = 0.15,
    ) -> dict[str, Any]:
        """Recommend movies similar to the specified title."""
        idx = self.resolve_title(title)
        similarities = self.similarity_matrix[idx]
        recommendations = self._rank_candidates(
            similarities=similarities,
            top_n=top_n,
            min_rating=min_rating,
            genre=genre,
            hybrid_weight=hybrid_weight,
            exclude_idx=idx,
            source_idx=idx,
        )
        return {
            "source_movie": self._serialize_row(self.df.iloc[idx]),
            "recommendations": recommendations,
        }

    def recommend_by_query(
        self,
        query: str,
        top_n: int = 6,
        min_rating: float = 0.0,
        genre: str | None = None,
        hybrid_weight: float = 0.15,
    ) -> dict[str, Any]:
        """Recommend movies matching a free-text description, mood, or keywords."""
        cleaned = (query or "").strip()
        if not cleaned:
            raise ValueError("Please provide a search query or mood description.")

        query_vec = self.vectorizer.transform([cleaned.lower()])
        similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()

        # If no TF-IDF terms matched at all, still honor filters gracefully
        recommendations = self._rank_candidates(
            similarities=similarities,
            top_n=top_n,
            min_rating=min_rating,
            genre=genre,
            hybrid_weight=hybrid_weight,
        )
        return {
            "query": cleaned,
            "has_semantic_match": bool(np.any(similarities > 0)),
            "recommendations": recommendations,
        }

    def search_movies(
        self,
        query: str = "",
        genre: str | None = None,
        min_rating: float = 0.0,
        sort_by: str = "rating",
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Filter and sort the movie catalog."""
        filtered = self.df
        if query and query.strip():
            q = query.strip().lower()
            mask = (
                filtered["title"].str.lower().str.contains(q, regex=False)
                | filtered["director"].str.lower().str.contains(q, regex=False)
                | filtered["cast"].str.lower().str.contains(q, regex=False)
                | filtered["keywords"].str.lower().str.contains(q, regex=False)
            )
            filtered = filtered[mask]

        if genre and genre.strip():
            genre_lower = genre.strip().lower()
            mask = filtered["_genres_list"].apply(
                lambda gs: any(g.lower() == genre_lower for g in gs)
            )
            filtered = filtered[mask]

        if min_rating > 0:
            filtered = filtered[filtered["vote_average"] >= float(min_rating)]

        sort_map = {
            "rating": ("weighted_rating", False),
            "year": ("year", False),
            "popularity": ("vote_count", False),
            "title": ("title", True),
        }
        sort_col, ascending = sort_map.get(sort_by, ("weighted_rating", False))
        filtered = filtered.sort_values(by=sort_col, ascending=ascending)

        if limit is not None and limit > 0:
            filtered = filtered.head(int(limit))

        return [self._serialize_row(row) for _, row in filtered.iterrows()]
