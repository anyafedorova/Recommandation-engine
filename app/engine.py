"""
engine.py — Recommendation engine module.
Loads pre-computed cache and exposes functions used by Flask routes.
"""

import os
import pickle
import numpy as np
import pandas as pd

# Module-level globals populated by load_cache()
_sim_df = None          # pd.DataFrame: item×item similarity
_user_item = None       # pd.DataFrame: user×item ratings
_item_means = None      # pd.Series: per-product mean
_global_mean = None     # float
_product_meta = None    # dict: product_id → {name, rating_count, ...}
_user_list = None       # list of {user_id, rating_count}
_popularity_ranking = None  # list of product_ids ordered by Bayesian score
_cf_users = None        # set of user_ids in CF matrix

K_NEIGHBORS = 10


def load_cache(cache_dir: str) -> None:
    global _sim_df, _user_item, _item_means, _global_mean
    global _product_meta, _user_list, _popularity_ranking, _cf_users

    def _load(filename):
        with open(os.path.join(cache_dir, filename), "rb") as f:
            return pickle.load(f)

    print("Loading sim_matrix.pkl...")
    _sim_df = _load("sim_matrix.pkl")
    print("Loading user_item.pkl...")
    _user_item = _load("user_item.pkl")
    print("Loading item_means.pkl...")
    _item_means = _load("item_means.pkl")
    print("Loading global_mean.pkl...")
    _global_mean = _load("global_mean.pkl")
    print("Loading product_meta.pkl...")
    _product_meta = _load("product_meta.pkl")
    print("Loading user_list.pkl...")
    _user_list = _load("user_list.pkl")
    print("Loading popularity_ranking.pkl...")
    _popularity_ranking = _load("popularity_ranking.pkl")

    _cf_users = set(_user_item.index.tolist())
    print(f"Engine ready: {len(_cf_users)} CF users, {len(_sim_df)} items")


def is_ready() -> bool:
    return _sim_df is not None


def get_cf_stats() -> dict:
    if not is_ready():
        return {}
    return {
        "users_in_matrix": len(_cf_users),
        "products_in_matrix": len(_sim_df),
    }


def get_dataset_stats() -> dict:
    if not is_ready():
        return {}
    n_users, n_products = _user_item.shape
    n_ratings = int(_user_item.notna().sum().sum())
    sparsity = round((1 - n_ratings / (n_users * n_products)) * 100, 2)
    return {
        "clean_ratings": n_ratings,
        "unique_users": n_users,
        "products": n_products,
        "sparsity_pct": sparsity,
    }


def get_all_users() -> list:
    return _user_list or []


def _predict_rating(user_id: str, item_id: str) -> float:
    """Predict a single rating using K nearest neighbours."""
    if item_id not in _sim_df.columns:
        return _global_mean
    user_row = _user_item.loc[user_id]
    rated_mask = user_row.notna()
    rated_items = user_row[rated_mask].index.tolist()
    if not rated_items:
        return _item_means.get(item_id, _global_mean)

    sims = _sim_df.loc[item_id, rated_items]
    top_k = sims.abs().nlargest(K_NEIGHBORS)
    top_k_items = top_k.index.tolist()

    numerator = 0.0
    denominator = 0.0
    item_mean = _item_means.get(item_id, _global_mean)

    for neighbor in top_k_items:
        sim = _sim_df.loc[item_id, neighbor]
        r_user_neighbor = user_row[neighbor]
        neighbor_mean = _item_means.get(neighbor, _global_mean)
        numerator += sim * (r_user_neighbor - neighbor_mean)
        denominator += abs(sim)

    if denominator == 0:
        return item_mean
    pred = item_mean + numerator / denominator
    return float(np.clip(pred, 1.0, 5.0))


def _popularity_recs(n: int = 5) -> list:
    """Return top-n popular items as recommendation dicts."""
    results = []
    for pid in _popularity_ranking:
        if len(results) >= n:
            break
        if pid not in _product_meta:
            continue
        meta = _product_meta[pid]
        results.append({
            "rank": len(results) + 1,
            "product_id": pid,
            "product_name": meta["product_name"],
            "predicted_rating": round(meta["avg_rating"], 1),
            "confidence": "high" if meta["avg_rating"] >= 4.5 else "lower",
            "sentiment_pct_positive": meta["pct_positive"],
            "sentiment_pct_negative": meta["pct_negative"],
            "total_product_ratings": meta["rating_count"],
        })
    return results


def recommend_items(user_id: str, n: int = 5) -> dict:
    """
    Returns recommendation dict for a user.
    Falls back to popularity for cold-start users.
    """
    if not is_ready():
        return {"error": "Engine not ready"}

    in_cf = user_id in _cf_users

    if not in_cf:
        return {
            "in_cf_matrix": False,
            "recommendations": _popularity_recs(n),
        }

    user_row = _user_item.loc[user_id]
    rated_mask = user_row.notna()
    rated_items = user_row[rated_mask].index.tolist()
    unrated_items = user_row[~rated_mask].index.tolist()

    predictions = []
    for item_id in unrated_items:
        pred = _predict_rating(user_id, item_id)
        predictions.append((item_id, pred))

    predictions.sort(key=lambda x: x[1], reverse=True)
    top_n = predictions[:n]

    recommendations = []
    for rank, (pid, pred) in enumerate(top_n, start=1):
        meta = _product_meta.get(pid, {})
        recommendations.append({
            "rank": rank,
            "product_id": pid,
            "product_name": meta.get("product_name", pid),
            "predicted_rating": round(pred, 1),
            "confidence": "high" if pred >= 4.5 else "lower",
            "sentiment_pct_positive": meta.get("pct_positive", 50),
            "sentiment_pct_negative": meta.get("pct_negative", 50),
            "total_product_ratings": meta.get("rating_count", 0),
        })

    return {
        "in_cf_matrix": True,
        "recommendations": recommendations,
    }


def get_user_rated_items(user_id: str) -> list:
    """Return list of items rated by this user with metadata."""
    if not is_ready():
        return []

    in_cf = user_id in _cf_users

    if in_cf:
        user_row = _user_item.loc[user_id]
        rated = user_row.dropna()
        items = []
        for pid, rating in rated.items():
            meta = _product_meta.get(pid, {})
            items.append({
                "product_id": pid,
                "product_name": meta.get("product_name", pid),
                "rating": round(float(rating), 1),
                "total_ratings": meta.get("rating_count", 0),
                "reliability_tier": meta.get("reliability_tier", 5),
            })
        # Sort by rating descending
        items.sort(key=lambda x: x["rating"], reverse=True)
        return items
    else:
        # User not in CF matrix — look up from user_list for rating count
        # They have ratings but below the filter threshold
        return []


def get_user_rating_count(user_id: str) -> int:
    for u in (_user_list or []):
        if u["user_id"] == user_id:
            return u["rating_count"]
    return 0
