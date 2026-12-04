import unittest

from recommender import Recommender

ROWS = [
    {
        "name": "A",
        "latitude": 36.10,
        "longitude": -115.10,
        "stars": 4.0,
        "review_count": 12,
    },
    {
        "name": "B",
        "latitude": 36.11,
        "longitude": -115.10,
        "stars": 5.0,
        "review_count": 12,
    },
    {
        "name": "C",
        "latitude": 36.25,
        "longitude": -115.25,
        "stars": 5.0,
        "review_count": 20,
    },
    {
        "name": "D",
        "latitude": 36.26,
        "longitude": -115.25,
        "stars": 4.0,
        "review_count": 8,
    },
]


class RecommenderTest(unittest.TestCase):
    def test_ranking_and_repeatability(self):
        model = Recommender(ROWS, max_clusters=2)
        result = model.recommend(36.10, -115.10)
        self.assertEqual([row["name"] for row in result], ["B", "A"])
        self.assertEqual(
            result, Recommender(ROWS, max_clusters=2).recommend(36.10, -115.10)
        )

    def test_abstains_outside_coverage(self):
        model = Recommender(ROWS, max_clusters=2)
        self.assertEqual(model.recommend(40, -115), [])
        with self.assertRaises(ValueError):
            model.recommend(100, -115)
