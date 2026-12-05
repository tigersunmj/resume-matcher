"""Retrieval scoring: TF-IDF cosine similarity and BM25.

The job description is the query, and resumes (or resume sections) are the documents.
"""

import math
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .preprocess import tokenize


class TfidfScorer:
    """Cosine similarity between TF-IDF vectors of the query and each document."""

    def __init__(self, sublinear_tf=True):
        self.vectorizer = TfidfVectorizer(
            tokenizer=tokenize, lowercase=False, token_pattern=None,
            sublinear_tf=sublinear_tf, ngram_range=(1, 2),
        )
        self.doc_matrix = None

    def fit(self, documents):
        self.doc_matrix = self.vectorizer.fit_transform(documents)
        return self

    def score(self, query):
        """Return one cosine score in [0, 1] per document."""
        q = self.vectorizer.transform([query])
        return cosine_similarity(q, self.doc_matrix).ravel()


class BM25Scorer:
    """Okapi BM25, implemented from scratch.

    score(q, d) = sum over terms t in q of
        IDF(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
    with IDF(t) = ln((N - df(t) + 0.5) / (df(t) + 0.5) + 1).
    """

    def __init__(self, k1=1.2, b=0.75):
        self.k1 = k1
        self.b = b

    def fit(self, documents):
        self.doc_tfs = [Counter(tokenize(d)) for d in documents]
        self.doc_lens = np.array([sum(tf.values()) for tf in self.doc_tfs], dtype=float)
        self.avgdl = self.doc_lens.mean() if len(documents) else 0.0
        self.N = len(documents)
        df = Counter()
        for tf in self.doc_tfs:
            df.update(tf.keys())
        self.idf = {t: math.log((self.N - n + 0.5) / (n + 0.5) + 1) for t, n in df.items()}
        return self

    def score(self, query):
        """Return one BM25 score per document (higher is better, not bounded)."""
        q_terms = Counter(tokenize(query))
        scores = np.zeros(self.N)
        for i, tf in enumerate(self.doc_tfs):
            norm = self.k1 * (1 - self.b + self.b * self.doc_lens[i] / (self.avgdl or 1))
            s = 0.0
            for term, qtf in q_terms.items():
                f = tf.get(term, 0)
                if f:
                    # qtf: a skill repeated in the JD counts a little more (saturated).
                    q_weight = (qtf * 2.2) / (qtf + 1.2)
                    s += q_weight * self.idf[term] * f * (self.k1 + 1) / (f + norm)
            scores[i] = s
        return scores


def rank(scores, labels):
    """Return (label, score) pairs sorted from best to worst."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    return [(labels[i], float(scores[i])) for i in order]
