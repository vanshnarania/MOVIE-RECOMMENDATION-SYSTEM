# CineMatch — Movie Recommendation System

A content-based and hybrid movie recommendation web application built with **Python**, **Pandas**, **scikit-learn**, and **Flask**.

## Features

- **Content-Based Filtering (`recommender.py`)**: Uses Pandas to clean and prepare pipe-delimited metadata (`genres`, `keywords`, `director`, `cast`, `overview`), builds weighted feature soups, and computes TF-IDF vectors (`TfidfVectorizer`) + pairwise cosine similarity (`cosine_similarity`).
- **Hybrid Ranking**: Blends TF-IDF cosine similarity with an IMDb-style Bayesian weighted rating (`hybrid_weight`).
- **Fuzzy Title Resolution**: Supports exact, substring, and typo-tolerant matching via `difflib`.
- **Natural-Language / Mood Search**: Vectorizes free-text descriptions or keywords against the TF-IDF model.
- **Flask REST API & Interactive UI (`app.py`, `templates/index.html`)**:
  - `GET /` — Interactive single-page web interface with autocomplete, filters, and match explanations
  - `GET /api/recommend?title=Inception&top_n=6` — Similar movie recommendations
  - `GET /api/recommend/query?q=space+time+survival` — Free-text mood/plot recommendations
  - `GET /api/movies?genre=Sci-Fi&min_rating=8.0` — Search & filter the catalog
  - `GET /api/genres` — List available genres
  - `GET /api/health` — Health check

## Quick Start

```bash
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

## Running Tests

```bash
python -m unittest discover -s tests -v
```
