import numpy as np
import pandas as pd
from implicit.bpr import BayesianPersonalizedRanking
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.utils.extmath import safe_sparse_dot


def train_bpr(anchors, shape, seed, factors, epochs):
    matrix = csr_matrix((np.ones(len(anchors), dtype=np.float32), (anchors.user, anchors.anchor)), shape=shape)
    model = BayesianPersonalizedRanking(factors=factors, iterations=epochs, learning_rate=0.01, regularization=0.001, random_state=seed, num_threads=1, use_gpu=False)
    model.fit(matrix, show_progress=False)
    return model.user_factors, model.item_factors


def neighbors(matrix, k):
    matrix = normalize(matrix)
    batches = []
    for start in range(0, matrix.shape[0], 256):
        block = safe_sparse_dot(matrix[start:start + 256], matrix.T, dense_output=True)
        rows = np.arange(len(block))
        block[rows, rows + start] = -np.inf
        idx = np.argpartition(-block, k, axis=1)[:, :k]
        row, col = np.where(block[rows[:, None], idx] > 0)
        batches.append(pd.DataFrame({"anchor": row + start, "item": idx[row, col]}))
    return pd.concat(batches, ignore_index=True).astype("int32")


def pair_cosine(matrix, pairs):
    scores = []
    for start in range(0, len(pairs), 20000):
        batch = pairs.iloc[start:start + 20000]
        left = matrix[batch.anchor.to_numpy()]
        right = matrix[batch.item.to_numpy()]
        if isinstance(matrix, np.ndarray):
            scores.append(np.einsum("ij,ij->i", left, right))
        else:
            scores.append(left.multiply(right).sum(axis=1).A1)
    return np.concatenate(scores)


def pair_features(articles, history, factors, k):
    titles = TfidfVectorizer(dtype=np.float32, max_df=0.1).fit_transform(articles.title)
    texts = TfidfVectorizer(dtype=np.float32, min_df=3, max_df=0.1).fit_transform(articles.content)
    factors = normalize(factors[:, :-1])
    pairs = pd.concat([neighbors(titles, k), neighbors(factors, k)]).drop_duplicates()
    pairs = pairs.sort_values(["anchor", "item"], ignore_index=True)

    likes = history[history.rating == 1]
    audience = csr_matrix((np.ones(len(likes), dtype=np.float32), (likes.item, likes.user)))
    counts = history.groupby("item").rating.agg(["size", "sum"])
    rate = (counts["sum"] + 20 * history.rating.mean()) / (counts["size"] + 20)

    pairs["title_cos"] = pair_cosine(titles, pairs)
    pairs["text_cos"] = pair_cosine(texts, pairs)
    pairs["bpr_cos"] = pair_cosine(factors, pairs)
    pairs["audience_cos"] = pair_cosine(normalize(audience), pairs)
    pairs["likes"] = pairs.item.map(counts["sum"])
    pairs["rate"] = pairs.item.map(rate)
    pairs["rate_diff"] = pairs["rate"] - pairs.anchor.map(rate)
    return pairs
