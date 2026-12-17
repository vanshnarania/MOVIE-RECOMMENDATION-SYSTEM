"""Unit tests for the Pandas + scikit-learn MovieRecommender engine."""

import unittest

import pandas as pd

from recommender import MovieNotFoundError, MovieRecommender


class TestMovieRecommender(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.recommender = MovieRecommender.from_csv()

    def test_catalog_loaded_and_genres_present(self) -> None:
        self.assertEqual(len(self.recommender.df), 60)
        genres = self.recommender.get_genres()
        self.assertIn("Sci-Fi", genres)
        self.assertIn("Drama", genres)
        self.assertIn("Animation", genres)

    def test_recommend_by_title_returns_relevant_movies(self) -> None:
        result = self.recommender.recommend_by_title("Inception", top_n=5)
        self.assertEqual(result["source_movie"]["title"], "Inception")
        recs = result["recommendations"]
        self.assertEqual(len(recs), 5)
        rec_titles = [r["title"] for r in recs]
        self.assertNotIn("Inception", rec_titles)
        # Should surface related Nolan / mind-bending / Sci-Fi films
        expected_any = {"Interstellar", "The Prestige", "Memento", "Shutter Island", "The Matrix"}
        self.assertTrue(expected_any.intersection(rec_titles))
        for rec in recs:
            self.assertIn("match_percent", rec)
            self.assertIn("reasons", rec)

    def test_fuzzy_and_case_insensitive_title_resolution(self) -> None:
        res_case = self.recommender.recommend_by_title("spirited away", top_n=3)
        self.assertEqual(res_case["source_movie"]["title"], "Spirited Away")

        res_typo = self.recommender.recommend_by_title("Interstelar", top_n=3)
        self.assertEqual(res_typo["source_movie"]["title"], "Interstellar")

    def test_unknown_title_raises_not_found(self) -> None:
        with self.assertRaises(MovieNotFoundError):
            self.recommender.recommend_by_title("Nonexistent Movie XYZ 999")

    def test_genre_and_rating_filters(self) -> None:
        result = self.recommender.recommend_by_title(
            "Inception", top_n=6, min_rating=8.0, genre="Sci-Fi"
        )
        for rec in result["recommendations"]:
            self.assertIn("Sci-Fi", rec["genres"])
            self.assertGreaterEqual(rec["vote_average"], 8.0)

    def test_recommend_by_query(self) -> None:
        result = self.recommender.recommend_by_query("space wormhole astronaut mars", top_n=5)
        self.assertTrue(result["has_semantic_match"])
        titles = [r["title"] for r in result["recommendations"]]
        self.assertTrue({"Interstellar", "The Martian", "Alien"}.intersection(titles))

    def test_search_movies_sorting_and_filtering(self) -> None:
        nolan_movies = self.recommender.search_movies(query="Christopher Nolan")
        titles = [m["title"] for m in nolan_movies]
        self.assertIn("Inception", titles)
        self.assertIn("Oppenheimer", titles)

    def test_invalid_dataframe_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            MovieRecommender(pd.DataFrame({"title": ["Only Title"]}))


if __name__ == "__main__":
    unittest.main()
