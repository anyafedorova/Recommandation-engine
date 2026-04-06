"""
precompute.py — Run once to build recommendation cache.
Usage: /opt/miniconda3/bin/python precompute.py
Takes ~2 minutes. Produces cache/*.pkl files loaded by Flask at startup.
"""

import os
import pickle
import re
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
CACHE_DIR = os.path.join(BASE_DIR, "cache")

CSV_PATH = os.path.join(PROJECT_DIR, "Dataset.csv")
POS_WORDS_PATH = os.path.join(PROJECT_DIR, "positive-words.txt")
NEG_WORDS_PATH = os.path.join(PROJECT_DIR, "negative-words.txt")

MIN_RATINGS_PER_ITEM = 2
MIN_RATINGS_PER_USER = 2
K_NEIGHBORS = 10
C_BAYESIAN = 10  # Bayesian smoothing constant

# ── Sentiment integration ──────────────────────────────────────────────────
# Set USE_SENTIMENT=False to build a baseline cache (raw ratings only).
# Set USE_SENTIMENT=True  to build the sentiment-integrated cache.
# Run precompute.py once per setting and compare the printed metrics.
USE_SENTIMENT = True

# α controls how much sentiment can shift a rating.
# sentiment_score_norm ∈ (-1, 1), so max shift = ±ALPHA stars.
# Default 0.5 → ±0.5 on a 1–5 scale (10% of range): meaningful but
# not large enough to override a user's explicit star choice.
ALPHA = 0.5


def load_sentiment_words(path):
    words = set()
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith(";") and not line.startswith("!"):
                words.add(line.lower())
    return words


def tokenize(text):
    if pd.isna(text) or not isinstance(text, str):
        return []
    return re.findall(r"[a-z]+", text.lower())


def compute_sentiment(reviews_series, pos_words, neg_words):
    """Return (pct_positive, pct_negative) as ints 0-100."""
    total_pos = 0
    total_neg = 0
    for review in reviews_series:
        tokens = tokenize(review)
        for t in tokens:
            if t in pos_words:
                total_pos += 1
            elif t in neg_words:
                total_neg += 1
    total = total_pos + total_neg
    if total == 0:
        return 50, 50
    pct_pos = round(total_pos / total * 100)
    pct_neg = 100 - pct_pos
    return pct_pos, pct_neg


def compute_sentiment_score_normalized(review_text, pos_words, neg_words):
    """
    Per-review normalized sentiment in (-1, 1).
    Formula: (pos_count - neg_count) / (pos_count + neg_count + 1)
    The +1 in the denominator prevents division-by-zero and acts as
    Laplace smoothing: a single positive word gives 0.5, not 1.0.
    Returns 0.0 for missing/empty text → neutral, no rating adjustment.
    """
    tokens = tokenize(review_text)
    pos = sum(1 for w in tokens if w in pos_words)
    neg = sum(1 for w in tokens if w in neg_words)
    return (pos - neg) / (pos + neg + 1)


def get_reliability_tier(count):
    if count >= 500:
        return 1
    elif count >= 100:
        return 2
    elif count >= 25:
        return 3
    elif count >= 5:
        return 4
    else:
        return 5


def _compute_ranking_metrics(df_cf, cache_dir, k_neighbors, rating_col="Rating"):
    """
    Evaluate ranking quality via 80/20 split (seed 42).
    Matches the methodology of Cell 32 in the notebook.
    Saves cache/ranking_metrics.pkl with K=5 metrics only.

    rating_col: column used to train the CF matrix (e.g. "effective_rating").
    Relevance is always judged against raw "Rating" regardless of rating_col,
    so we measure whether the model surfaces items the user actually liked.
    """
    RELEVANCE_THRESHOLD = 4
    K_EVAL   = 5    # ranking depth
    MAX_EVAL = 300  # cap for runtime (~5–10 min)

    print("\nComputing ranking metrics (80/20 split, K=5)...")
    train_df, test_df = train_test_split(df_cf, test_size=0.2, random_state=42)

    # Build training-only user-item matrix and similarity (no data leakage).
    # Trained on rating_col (raw Rating or effective_rating depending on mode).
    train_ui = train_df.pivot_table(index="UserId", columns="ProductId", values=rating_col)
    train_user_means = train_ui.mean(axis=1)
    train_centered   = train_ui.sub(train_user_means, axis=0).fillna(0)
    print("  Computing training similarity matrix...")
    train_sim_arr = cosine_similarity(train_centered.T)
    train_sim_df  = pd.DataFrame(train_sim_arr,
                                 index=train_ui.columns,
                                 columns=train_ui.columns)
    np.fill_diagonal(train_sim_df.values, 0)

    train_item_means  = train_ui.mean(axis=0)
    train_global_mean = float(train_df[rating_col].mean())

    def _predict(user_id, product_id):
        if user_id not in train_ui.index:
            return train_item_means.get(product_id, train_global_mean)
        if product_id not in train_sim_df.columns:
            return train_global_mean
        user_ratings = train_ui.loc[user_id].dropna()
        common = user_ratings.index.intersection(train_sim_df.columns)
        if len(common) == 0:
            return train_item_means.get(product_id, train_global_mean)
        sims     = train_sim_df.loc[product_id, common]
        top_sims = sims.nlargest(k_neighbors)
        top_sims = top_sims[top_sims > 0]
        if len(top_sims) < 2:
            return train_item_means.get(product_id, train_global_mean)
        neighbor_ratings = user_ratings[top_sims.index]
        neighbor_means   = train_item_means[top_sims.index]
        numerator   = np.dot(top_sims.values,
                             neighbor_ratings.values - neighbor_means.values)
        denominator = top_sims.abs().sum()
        pred = train_item_means.get(product_id, train_global_mean) + numerator / denominator
        return float(np.clip(pred, 1, 5))

    all_train_items = set(train_sim_df.columns)
    test_groups     = {uid: grp for uid, grp in test_df.groupby("UserId")}
    test_users      = list(test_groups.keys())

    total_users     = len(test_users)
    evaluated_users = 0
    skipped_cold    = 0
    skipped_no_rel  = 0
    hits   = []
    ndcgs  = []
    covered_items       = set()
    covered_users_count = 0

    print(f"  Evaluating up to {MAX_EVAL} users (threshold ≥{RELEVANCE_THRESHOLD}★)...")
    for user_id in test_users:
        if evaluated_users >= MAX_EVAL:
            break

        if user_id not in train_ui.index:
            skipped_cold += 1
            continue

        user_test = test_groups[user_id]
        relevant  = set(
            user_test.loc[user_test["Rating"] >= RELEVANCE_THRESHOLD, "ProductId"]
        )
        if not relevant:
            skipped_no_rel += 1
            continue

        user_train_rated = set(train_ui.loc[user_id].dropna().index)
        candidates = list(all_train_items - user_train_rated)
        if not candidates:
            skipped_no_rel += 1
            continue

        scored = sorted(
            [(item, _predict(user_id, item)) for item in candidates],
            key=lambda x: x[1], reverse=True
        )
        top_k_items = [item for item, _ in scored[:K_EVAL]]
        top_k_set   = set(top_k_items)

        # HitRate@5
        hit = 1 if top_k_set & relevant else 0
        hits.append(hit)

        # NDCG@5 (log2, rank starts at 1 — matches notebook Cell 32)
        dcg = sum(
            1.0 / np.log2(rank + 1)
            for rank, item in enumerate(top_k_items, start=1)
            if item in relevant
        )
        ideal_hits = min(len(relevant), K_EVAL)
        idcg = sum(1.0 / np.log2(r + 1) for r in range(1, ideal_hits + 1))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

        covered_items.update(top_k_set)
        if hit:
            covered_users_count += 1
        evaluated_users += 1

    n = len(hits)
    hit_rate_at_5 = float(np.mean(hits))  if n > 0 else 0.0
    ndcg_at_5     = float(np.mean(ndcgs)) if n > 0 else 0.0
    user_cov_at_5 = covered_users_count / evaluated_users if evaluated_users > 0 else 0.0
    item_cov_at_5 = len(covered_items) / len(all_train_items) if all_train_items else 0.0

    print(f"  Evaluated: {evaluated_users} / {total_users} test users")
    print(f"  Skipped cold-start: {skipped_cold}  |  Skipped no-relevant: {skipped_no_rel}")
    print(f"  HitRate@5:  {hit_rate_at_5:.4f}")
    print(f"  NDCG@5:     {ndcg_at_5:.4f}")
    print(f"  UserCov@5:  {user_cov_at_5:.4f}")
    print(f"  ItemCov@5:  {item_cov_at_5:.4f}")

    ranking_metrics = {
        "hit_rate_at_5":   round(hit_rate_at_5, 6),
        "ndcg_at_5":       round(ndcg_at_5, 6),
        "user_cov_at_5":   round(user_cov_at_5, 6),
        "item_cov_at_5":   round(item_cov_at_5, 6),
        "total_users":     int(total_users),
        "evaluated_users": int(evaluated_users),
        "skipped_cold":    int(skipped_cold),
        "skipped_no_rel":  int(skipped_no_rel),
    }

    with open(os.path.join(cache_dir, "ranking_metrics.pkl"), "wb") as f:
        pickle.dump(ranking_metrics, f, protocol=pickle.HIGHEST_PROTOCOL)
    print("  ranking_metrics.pkl saved")


def main():
    print("Loading dataset...")
    df = pd.read_csv(CSV_PATH, sep=";", encoding="latin-1", on_bad_lines="skip")
    # Keep only the 6 expected columns (drop trailing comma-created empty cols)
    df = df.iloc[:, :6]
    df.columns = ["UserId", "ProductId", "product_name", "Rating", "Reviews", "Timestamp"]
    df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce")

    print(f"  Raw rows: {len(df):,}")

    # Drop duplicates — keep mean rating per user-product pair
    df_clean = df.groupby(["UserId", "ProductId", "product_name", "Reviews"]).agg(
        Rating=("Rating", "mean")
    ).reset_index()
    # Simpler dedup: keep first per user+product, then take mean rating
    df_dedup = df.copy()
    df_dedup = df_dedup.groupby(["UserId", "ProductId"]).agg(
        product_name=("product_name", "first"),
        Rating=("Rating", "mean"),
        Reviews=("Reviews", lambda x: " ".join(x.dropna().astype(str)))
    ).reset_index()
    print(f"  After dedup: {len(df_dedup):,}")

    # Keep full dataset for user list and sentiment computation
    # product_meta uses all reviews (pre-filter)
    print("Loading sentiment word lists...")
    pos_words = load_sentiment_words(POS_WORDS_PATH)
    neg_words = load_sentiment_words(NEG_WORDS_PATH)
    print(f"  Positive words: {len(pos_words):,}  |  Negative words: {len(neg_words):,}")

    # ── Per-row effective_rating ───────────────────────────────────────────────
    # df_dedup is grouped by (UserId, ProductId): each row is one unique
    # user-item pair and Reviews contains that user's own words for that
    # product.  Using it to adjust that row's Rating is therefore valid.
    if USE_SENTIMENT:
        print("Computing per-row sentiment for effective_rating...")
        df_dedup["sentiment_score_norm"] = df_dedup["Reviews"].apply(
            lambda r: compute_sentiment_score_normalized(r, pos_words, neg_words)
        )
        df_dedup["effective_rating"] = np.clip(
            df_dedup["Rating"] + ALPHA * df_dedup["sentiment_score_norm"],
            1.0, 5.0
        )
        adj = ALPHA * df_dedup["sentiment_score_norm"]
        print(f"  Adjustment range: {adj.min():.3f} to {adj.max():.3f} stars")
        print(f"  Effective rating: mean={df_dedup['effective_rating'].mean():.3f}, "
              f"std={df_dedup['effective_rating'].std():.3f}")
    else:
        df_dedup["effective_rating"] = df_dedup["Rating"]

    print("Computing per-product sentiment (this may take a moment)...")
    product_groups = df_dedup.groupby("ProductId")
    product_meta = {}
    for pid, grp in product_groups:
        pname = grp["product_name"].iloc[0]
        rating_count = len(grp)
        avg_rating = grp["Rating"].mean()
        all_reviews = grp["Reviews"].fillna("").astype(str)
        pct_pos, pct_neg = compute_sentiment(all_reviews, pos_words, neg_words)
        tier = get_reliability_tier(rating_count)
        eff_avg = grp["effective_rating"].mean() if USE_SENTIMENT else avg_rating
        product_meta[pid] = {
            "product_name": pname,
            "rating_count": int(rating_count),
            "avg_rating": round(float(avg_rating), 2),
            "effective_avg_rating": round(float(eff_avg), 2),
            "pct_positive": pct_pos,
            "pct_negative": pct_neg,
            "reliability_tier": tier,
        }
    print(f"  Products with metadata: {len(product_meta):,}")

    # Build user_list from full deduped dataset (before CF filtering)
    user_rating_counts = df_dedup.groupby("UserId").size().reset_index(name="rating_count")
    user_list = sorted(
        [{"user_id": row["UserId"], "rating_count": int(row["rating_count"])}
         for _, row in user_rating_counts.iterrows()],
        key=lambda x: x["user_id"]
    )
    print(f"  Total users in dropdown: {len(user_list):,}")

    # Filter for CF matrix
    print("Filtering for collaborative filtering matrix...")
    item_counts = df_dedup.groupby("ProductId").size()
    valid_items = item_counts[item_counts >= MIN_RATINGS_PER_ITEM].index
    df_cf = df_dedup[df_dedup["ProductId"].isin(valid_items)]

    user_counts = df_cf.groupby("UserId").size()
    valid_users = user_counts[user_counts >= MIN_RATINGS_PER_USER].index
    df_cf = df_cf[df_cf["UserId"].isin(valid_users)]

    print(f"  CF users: {df_cf['UserId'].nunique():,}  |  CF products: {df_cf['ProductId'].nunique():,}")

    # Build user-item matrix
    print("Building user-item pivot matrix...")
    rating_col = "effective_rating" if USE_SENTIMENT else "Rating"
    user_item = df_cf.pivot_table(index="UserId", columns="ProductId", values=rating_col)
    print(f"  Matrix shape: {user_item.shape}  (trained on: '{rating_col}')")

    # Item means and global mean (derived from the same column as the matrix)
    item_means = user_item.mean(axis=0)
    global_mean = float(df_cf[rating_col].mean())
    print(f"  Global mean ({rating_col}): {global_mean:.4f}")

    # Adjusted cosine similarity (mean-center per user, then cosine on item axis)
    print("Computing adjusted cosine similarity matrix (this takes ~2 minutes)...")
    # Mean-center by user
    user_means = user_item.mean(axis=1)
    user_item_centered = user_item.subtract(user_means, axis=0)
    user_item_filled = user_item_centered.fillna(0)

    # Compute item-item cosine similarity
    # sim_matrix shape: (n_items, n_items)
    sim_array = cosine_similarity(user_item_filled.T)
    sim_df = pd.DataFrame(sim_array, index=user_item.columns, columns=user_item.columns)
    print(f"  Similarity matrix shape: {sim_df.shape}")

    # Popularity recommendations (Bayesian-weighted) for cold-start
    print("Computing popularity rankings...")
    item_stats = df_dedup.groupby("ProductId").agg(
        count=("Rating", "count"),
        mean=("Rating", "mean")
    )
    bayesian_score = (item_stats["count"] / (item_stats["count"] + C_BAYESIAN)) * item_stats["mean"] + \
                     (C_BAYESIAN / (item_stats["count"] + C_BAYESIAN)) * global_mean
    popularity_ranking = bayesian_score.sort_values(ascending=False).index.tolist()

    # Save all cache files
    print("Saving cache files...")
    os.makedirs(CACHE_DIR, exist_ok=True)

    with open(os.path.join(CACHE_DIR, "sim_matrix.pkl"), "wb") as f:
        pickle.dump(sim_df, f, protocol=pickle.HIGHEST_PROTOCOL)
    print("  sim_matrix.pkl saved")

    with open(os.path.join(CACHE_DIR, "user_item.pkl"), "wb") as f:
        pickle.dump(user_item, f, protocol=pickle.HIGHEST_PROTOCOL)
    print("  user_item.pkl saved")

    with open(os.path.join(CACHE_DIR, "item_means.pkl"), "wb") as f:
        pickle.dump(item_means, f, protocol=pickle.HIGHEST_PROTOCOL)
    print("  item_means.pkl saved")

    with open(os.path.join(CACHE_DIR, "product_meta.pkl"), "wb") as f:
        pickle.dump(product_meta, f, protocol=pickle.HIGHEST_PROTOCOL)
    print("  product_meta.pkl saved")

    with open(os.path.join(CACHE_DIR, "user_list.pkl"), "wb") as f:
        pickle.dump(user_list, f, protocol=pickle.HIGHEST_PROTOCOL)
    print("  user_list.pkl saved")

    with open(os.path.join(CACHE_DIR, "global_mean.pkl"), "wb") as f:
        pickle.dump(global_mean, f, protocol=pickle.HIGHEST_PROTOCOL)
    print("  global_mean.pkl saved")

    with open(os.path.join(CACHE_DIR, "popularity_ranking.pkl"), "wb") as f:
        pickle.dump(popularity_ranking, f, protocol=pickle.HIGHEST_PROTOCOL)
    print("  popularity_ranking.pkl saved")

    # ── Ranking metrics evaluation (80/20 split, K=5 only) ────────────────────
    # Train on rating_col; relevance judged on raw "Rating" (see function docstring).
    _compute_ranking_metrics(df_cf, CACHE_DIR, K_NEIGHBORS,
                             rating_col="effective_rating" if USE_SENTIMENT else "Rating")

    print(f"\n✓ Cache saved. {user_item.shape[0]} users × {user_item.shape[1]} products")
    print(f"  Cache location: {CACHE_DIR}")
    print("\n" + "=" * 57)
    mode = "SENTIMENT-INTEGRATED" if USE_SENTIMENT else "BASELINE (raw ratings)"
    print(f"  MODE: {mode}")
    if USE_SENTIMENT:
        print(f"  Alpha={ALPHA}  |  Rating column used: effective_rating")
        print("  To run baseline for comparison: set USE_SENTIMENT=False and re-run.")
    else:
        print("  To run sentiment version: set USE_SENTIMENT=True and re-run.")
    print("=" * 57)


if __name__ == "__main__":
    main()
