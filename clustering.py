"""
Groups hands into play-pattern clusters using k-means over simple
numeric features. This is the visible, textbook "ML" component --
unsupervised learning finding patterns you didn't hand-label -- which is
exactly what your professor said the project needed more clearly.
"""

from collections import defaultdict

import numpy as np
from sklearn.cluster import KMeans

FEATURE_ORDER = ["hand_tier_num", "position_num", "stack_bb", "pot_odds", "score"]


def build_feature_matrix(hands: list) -> np.ndarray:
    return np.array([[h[f] for f in FEATURE_ORDER] for h in hands], dtype=float)


def cluster_hands(hands: list, n_clusters: int = 4):
    """
    hands: list of hand dicts (from db.fetch_all_hands()).
    Returns: (hand_id -> cluster_id dict, fitted model, feature mean, feature std)
    so you can inspect cluster centroids for the demo/talking points.
    """
    if len(hands) < n_clusters:
        n_clusters = max(1, len(hands))

    X = build_feature_matrix(hands)
    # Standardize so stack_bb (big numbers) doesn't dominate pot_odds (0-1 range)
    X_mean, X_std = X.mean(axis=0), X.std(axis=0)
    X_std[X_std == 0] = 1.0
    X_scaled = (X - X_mean) / X_std

    model = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
    labels = model.fit_predict(X_scaled)

    hand_id_to_cluster = {h["hand_id"]: int(label) for h, label in zip(hands, labels)}
    return hand_id_to_cluster, model, X_mean, X_std


def describe_clusters(hands: list, hand_id_to_cluster: dict) -> dict:
    """Plain-language summary per cluster for the dashboard + your talking points."""
    groups = defaultdict(list)
    for h in hands:
        groups[hand_id_to_cluster[h["hand_id"]]].append(h)

    summaries = {}
    for cluster_id, group in groups.items():
        avg_score = sum(h["score"] for h in group) / len(group)
        avg_pot_odds = sum(h["pot_odds"] for h in group) / len(group)
        common_position = max(
            set(h["position"] for h in group),
            key=lambda p: sum(1 for h in group if h["position"] == p),
        )
        common_tier = max(
            set(h["hand_tier"] for h in group),
            key=lambda t: sum(1 for h in group if h["hand_tier"] == t),
        )
        summaries[cluster_id] = {
            "size": len(group),
            "avg_score": round(avg_score, 2),
            "avg_pot_odds": round(avg_pot_odds, 2),
            "common_position": common_position,
            "common_tier": common_tier,
        }
    return summaries
