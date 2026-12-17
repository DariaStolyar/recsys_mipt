import numpy as np
from catboost import CatBoostClassifier
from sklearn.feature_extraction.text import TfidfVectorizer

from .retrieval import pair_cosine


def label_pairs(pairs, titles, embeddings):
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3), dtype=np.float32)
    lexical = pair_cosine(chars.fit_transform(titles), pairs)
    semantic = pair_cosine(embeddings, pairs)
    related = (semantic >= 0.60) | ((semantic >= 0.40) & (lexical >= 0.15))
    return related.astype("int8")


def fit_relevance(pairs, mask, seed):
    features = ["title_cos", "text_cos", "bpr_cos", "audience_cos", "rate_diff"]
    model = CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, random_seed=seed, verbose=False, allow_writing_files=False, thread_count=4)
    model.fit(pairs.loc[mask, features], pairs.loc[mask, "related"])
    return model.predict_proba(pairs[features])[:, 1]
