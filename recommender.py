import json
import math
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits


def distance_km(lat, lon, other_lat, other_lon):
    delta_lat = math.radians(other_lat - lat)
    delta_lon = math.radians(other_lon - lon)
    a = math.sin(delta_lat / 2) ** 2 + (
        math.cos(math.radians(lat))
        * math.cos(math.radians(other_lat))
        * math.sin(delta_lon / 2) ** 2
    )
    return 6371 * 2 * math.asin(math.sqrt(min(1.0, a)))


def coordinates(latitude, longitude):
    latitude, longitude = float(latitude), float(longitude)
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise ValueError("Coordinates are outside valid latitude and longitude ranges")
    return latitude, longitude


def load_yelp(path: Path, city="Las Vegas"):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            categories = {
                item.strip() for item in (row.get("categories") or "").split(",")
            }
            if (
                row.get("city") == city
                and row.get("is_open") == 1
                and "Restaurants" in categories
            ):
                yield row


class Recommender:
    def __init__(self, records, max_clusters=8, max_distance_km=5):
        self.records = sorted(
            (dict(row) for row in records),
            key=lambda row: (
                row["name"],
                row["latitude"],
                row["longitude"],
                row.get("business_id", ""),
            ),
        )
        if not self.records or max_clusters < 1 or not 0 < max_distance_km <= 100:
            raise ValueError(
                "Provide restaurants and valid clustering and coverage limits"
            )
        self.max_distance_km = max_distance_km
        positions = np.array(
            [coordinates(row["latitude"], row["longitude"]) for row in self.records]
        )
        self.scale = np.array(
            [1, max(0.01, abs(math.cos(math.radians(positions[:, 0].mean()))))]
        )
        local = positions * self.scale
        upper = min(max_clusters, len(local) - 1, len(np.unique(local, axis=0)))
        self.scores = {}
        self.inertia = {}
        self.model = None
        best = float("-inf")
        score_rows = np.random.default_rng(42).permutation(len(local))[:2000]
        with threadpool_limits(limits=1):
            for clusters in range(1, max(1, upper) + 1):
                candidate = KMeans(n_clusters=clusters, random_state=42, n_init=10).fit(
                    local
                )
                self.inertia[clusters] = candidate.inertia_
                if clusters == 1:
                    self.model = candidate
                    continue
                labels = candidate.labels_[score_rows]
                count = len(np.unique(labels))
                if not 2 <= count < len(labels):
                    continue
                score = silhouette_score(local[score_rows], labels)
                self.scores[clusters] = score
                if score > best:
                    self.model, best = candidate, score

    def recommend(self, latitude, longitude, limit=5):
        latitude, longitude = coordinates(latitude, longitude)
        if limit < 1:
            raise ValueError("Result limit must be positive")
        label = self.model.predict(np.array([[latitude, longitude]]) * self.scale)[0]
        nearby = []
        for row, cluster in zip(self.records, self.model.labels_, strict=True):
            if cluster != label:
                continue
            distance = distance_km(
                latitude, longitude, float(row["latitude"]), float(row["longitude"])
            )
            if distance <= self.max_distance_km:
                nearby.append({**row, "distance_km": round(distance, 3)})
        return sorted(
            nearby,
            key=lambda row: (
                -row["review_count"],
                -row["stars"],
                row["distance_km"],
                row["name"],
            ),
        )[:limit]
