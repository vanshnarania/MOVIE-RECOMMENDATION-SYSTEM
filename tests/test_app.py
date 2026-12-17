"""Integration tests for the Flask Movie Recommendation API and UI."""

import unittest

from app import create_app


class TestFlaskApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = create_app()
        cls.app.config["TESTING"] = True
        cls.client = cls.app.test_client()

    def test_index_renders(self) -> None:
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"CineMatch", resp.data)

    def test_health_and_genres(self) -> None:
        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.get_json()["movies_loaded"], 60)

        genres = self.client.get("/api/genres")
        self.assertEqual(genres.status_code, 200)
        self.assertIn("Action", genres.get_json()["genres"])

    def test_recommend_endpoint_success_and_errors(self) -> None:
        ok = self.client.get("/api/recommend?title=Parasite&top_n=4")
        self.assertEqual(ok.status_code, 200)
        payload = ok.get_json()
        self.assertEqual(payload["source_movie"]["title"], "Parasite")
        self.assertEqual(len(payload["recommendations"]), 4)

        missing = self.client.get("/api/recommend")
        self.assertEqual(missing.status_code, 400)

        not_found = self.client.get("/api/recommend?title=TotallyUnknownFilm999")
        self.assertEqual(not_found.status_code, 404)

        bad_num = self.client.get("/api/recommend?title=Parasite&top_n=abc")
        self.assertEqual(bad_num.status_code, 400)

    def test_recommend_query_endpoint(self) -> None:
        resp = self.client.get("/api/recommend/query?q=serial+killer+detective&top_n=5")
        self.assertEqual(resp.status_code, 200)
        titles = [m["title"] for m in resp.get_json()["recommendations"]]
        self.assertTrue({"Se7en", "Zodiac", "The Silence of the Lambs", "Memories of Murder"}.intersection(titles))

        empty = self.client.get("/api/recommend/query?q=")
        self.assertEqual(empty.status_code, 400)

    def test_movies_filter_endpoint(self) -> None:
        resp = self.client.get("/api/movies?genre=Animation&min_rating=8.3&sort_by=year")
        self.assertEqual(resp.status_code, 200)
        movies = resp.get_json()["movies"]
        self.assertGreater(len(movies), 0)
        for m in movies:
            self.assertIn("Animation", m["genres"])
            self.assertGreaterEqual(m["vote_average"], 8.3)


if __name__ == "__main__":
    unittest.main()
