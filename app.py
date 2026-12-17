"""Flask web application and REST API for the Movie Recommendation System."""

from __future__ import annotations

from pathlib import Path

from flask import Flask, jsonify, render_template, request

from recommender import DEFAULT_DATA_PATH, MovieNotFoundError, MovieRecommender


def _parse_int(value: str | None, default: int, min_val: int, max_val: int) -> int:
    if value is None or value == "":
        return default
    parsed = int(value)
    return max(min_val, min(max_val, parsed))


def _parse_float(
    value: str | None, default: float, min_val: float, max_val: float
) -> float:
    if value is None or value == "":
        return default
    parsed = float(value)
    return max(min_val, min(max_val, parsed))


def create_app(data_path: str | Path = DEFAULT_DATA_PATH) -> Flask:
    """Create and configure the Flask application instance."""
    app = Flask(__name__)
    recommender = MovieRecommender.from_csv(data_path)
    app.config["RECOMMENDER"] = recommender

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            genres=recommender.get_genres(),
            total_movies=len(recommender.df),
        )

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok", "movies_loaded": len(recommender.df)})

    @app.get("/api/genres")
    def genres():
        return jsonify({"genres": recommender.get_genres()})

    @app.get("/api/movies")
    def movies():
        try:
            min_rating = _parse_float(request.args.get("min_rating"), 0.0, 0.0, 10.0)
            limit_raw = request.args.get("limit")
            limit = _parse_int(limit_raw, 60, 1, 200) if limit_raw else None
        except ValueError:
            return jsonify({"error": "Invalid numeric parameter."}), 400

        items = recommender.search_movies(
            query=request.args.get("q", ""),
            genre=request.args.get("genre") or None,
            min_rating=min_rating,
            sort_by=request.args.get("sort_by", "rating"),
            limit=limit,
        )
        return jsonify({"count": len(items), "movies": items})

    @app.get("/api/recommend")
    def recommend_by_title():
        title = request.args.get("title", "").strip()
        if not title:
            return jsonify({"error": "Query parameter 'title' is required."}), 400

        try:
            top_n = _parse_int(request.args.get("top_n"), 6, 1, 24)
            min_rating = _parse_float(request.args.get("min_rating"), 0.0, 0.0, 10.0)
            hybrid_weight = _parse_float(
                request.args.get("hybrid_weight"), 0.15, 0.0, 1.0
            )
        except ValueError:
            return jsonify({"error": "Invalid numeric filter parameter."}), 400

        genre = request.args.get("genre") or None
        try:
            result = recommender.recommend_by_title(
                title=title,
                top_n=top_n,
                min_rating=min_rating,
                genre=genre,
                hybrid_weight=hybrid_weight,
            )
        except MovieNotFoundError as exc:
            return jsonify({"error": str(exc)}), 404

        return jsonify(result)

    @app.get("/api/recommend/query")
    def recommend_by_query():
        query = request.args.get("q", "").strip()
        if not query:
            return jsonify({"error": "Query parameter 'q' is required."}), 400

        try:
            top_n = _parse_int(request.args.get("top_n"), 6, 1, 24)
            min_rating = _parse_float(request.args.get("min_rating"), 0.0, 0.0, 10.0)
            hybrid_weight = _parse_float(
                request.args.get("hybrid_weight"), 0.15, 0.0, 1.0
            )
        except ValueError:
            return jsonify({"error": "Invalid numeric filter parameter."}), 400

        genre = request.args.get("genre") or None
        result = recommender.recommend_by_query(
            query=query,
            top_n=top_n,
            min_rating=min_rating,
            genre=genre,
            hybrid_weight=hybrid_weight,
        )
        return jsonify(result)

    return app


if __name__ == "__main__":
    application = create_app()
    application.run(host="127.0.0.1", port=5000, debug=True)
