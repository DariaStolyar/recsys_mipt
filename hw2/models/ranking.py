import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker
from scipy.sparse import csr_matrix


def observed_pairs(anchors, pairs, rated):
    links = pairs[["anchor", "item"]]
    parts = []
    for start in range(0, len(anchors), 10000):
        batch = anchors.iloc[start:start + 10000]
        ratings = rated[rated.user.isin(batch.user)]
        candidates = batch.merge(links, on="anchor")
        parts.append(candidates.merge(ratings, on=["user", "item"]))
    return pd.concat(parts, ignore_index=True).merge(pairs, on=["anchor", "item"])


def attractiveness(train, pairs, seed):
    features = ["title_cos", "text_cos", "bpr_cos", "audience_cos", "likes", "rate", "rate_diff", "relevance"]
    model = CatBoostClassifier(iterations=120, depth=6, learning_rate=0.08, random_seed=seed, verbose=False, allow_writing_files=False, thread_count=4)
    model.fit(train[features], train.rating)
    return model.predict_proba(pairs[features])[:, 1]


def user_lists(anchors, known, pairs, score, shape, limit):
    history = csr_matrix((np.ones(len(anchors), dtype=np.float32), (anchors.user, anchors.anchor)), shape=shape)
    weights = csr_matrix((pairs[score].to_numpy(dtype=np.float32), (pairs.anchor, pairs.item)), shape=(shape[1], shape[1]))
    scores = history @ weights
    seen = csr_matrix((np.ones(len(known), dtype=np.float32), (known.user, known.item)), shape=shape)
    scores = scores - scores.multiply(seen)
    scores.eliminate_zeros()
    rows = []
    for start, end in zip(scores.indptr[:-1], scores.indptr[1:]):
        ids = scores.indices[start:end]
        values = scores.data[start:end]
        order = np.lexsort((ids, -values))[:limit]
        rows.append(ids[order])
    return rows


def ranking_features(lists, pairs, anchors, users, items, ids):
    features = []
    links = pairs[["anchor", "item", "relevance", "attraction"]]
    for start in range(0, len(ids), 300):
        batch = ids[start:start + 300]
        candidates = [lists[u] for u in batch]
        selected = pd.DataFrame({"user": np.repeat(batch, [len(row) for row in candidates]), "item": np.concatenate(candidates)})
        block = anchors[anchors.user.isin(batch)].merge(links, on="anchor")
        block = block.merge(selected, on=["user", "item"])
        frame = block.groupby(["user", "item"], as_index=False).agg({"anchor": "size", "relevance": ["max", "sum"], "attraction": ["max", "sum"]})
        frame.columns = ["user", "item", "count", "max_rel", "sum_rel", "max_attr", "sum_attr"]
        frame["bpr"] = np.einsum("ij,ij->i", users[frame.user], items[frame.item])
        features.append(frame)
    return pd.concat(features, ignore_index=True)


def fit_ranker(frame, rated, seed):
    train = frame.merge(rated, on=["user", "item"]).sort_values("user")
    train = train[train.groupby("user").rating.transform("nunique") == 2]
    features = frame.columns.drop(["user", "item"]).tolist()
    model = CatBoostRanker(loss_function="PairLogit", iterations=100, depth=5, learning_rate=0.08, random_seed=seed, verbose=False, allow_writing_files=False, thread_count=4)
    model.fit(train[features], train.rating, group_id=train.user)
    return model, features, train.user.nunique(), len(train)
