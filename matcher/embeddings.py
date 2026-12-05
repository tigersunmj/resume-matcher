"""Embedding-based semantic similarity (optional; needs `pip install sentence-transformers`).

Two ways to score a (query, document) pair with sentence embeddings:

  * Whole-text cosine: embed each text as one vector and take the cosine.
    Simple, but long texts get truncated by the model and details are averaged away.
  * Chunk max-sim: split both texts into lines/sentences, and for each query chunk
    take its best-matching document chunk; the score is the mean of these maxima.
    This works like a "soft" skill coverage: every requirement in the JD looks for
    the resume line that comes closest in meaning, even with different wording.

A hybrid method combines BM25 (exact terms) with chunk max-sim (meaning), after
min-max normalizing each method's scores within a query.
"""

import re

import numpy as np

from .scoring import BM25Scorer

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # ~90 MB, runs fine on a laptop CPU

_model_cache = {}


def get_encoder(model_name=DEFAULT_MODEL):
    """Return a function texts -> L2-normalized embedding matrix."""
    if model_name not in _model_cache:
        from sentence_transformers import SentenceTransformer  # imported lazily
        _model_cache[model_name] = SentenceTransformer(model_name)
    model = _model_cache[model_name]

    def encode(texts):
        return model.encode(list(texts), batch_size=64, normalize_embeddings=True,
                            show_progress_bar=False)
    return encode


def chunk(text, min_words=3):
    """Split text into lines/sentences, dropping very short fragments such as names."""
    parts = re.split(r"[\n•]+|(?<=[.;])\s+", text)
    out = [p.strip(" -*\t") for p in parts]
    out = [p for p in out if len(p.split()) >= min_words]
    return out or [text.strip()]


class EmbeddingScorer:
    """Same fit/score interface as TfidfScorer and BM25Scorer."""

    def __init__(self, mode="maxsim", encoder=None):
        assert mode in ("whole", "maxsim")
        self.mode = mode
        self.encode = encoder or get_encoder()

    def fit(self, documents):
        if self.mode == "whole":
            self.doc_vecs = self.encode(documents)
        else:
            self.doc_chunks = [self.encode(chunk(d)) for d in documents]
        return self

    def score(self, query):
        if self.mode == "whole":
            q = self.encode([query])[0]
            return self.doc_vecs @ q
        q_chunks = self.encode(chunk(query))
        # for each query chunk, best cosine against any chunk of the document
        return np.array([float((q_chunks @ dc.T).max(axis=1).mean()) for dc in self.doc_chunks])


def _minmax(x):
    x = np.asarray(x, dtype=float)
    span = x.max() - x.min()
    return (x - x.min()) / span if span > 0 else np.zeros_like(x)


class HybridScorer:
    """alpha * BM25 + (1 - alpha) * embedding max-sim, both min-max normalized per query."""

    def __init__(self, alpha=0.5, encoder=None):
        self.alpha = alpha
        self.bm25 = BM25Scorer()
        self.emb = EmbeddingScorer("maxsim", encoder=encoder)

    def fit(self, documents):
        self.bm25.fit(documents)
        self.emb.fit(documents)
        return self

    def score(self, query):
        return self.alpha * _minmax(self.bm25.score(query)) + (1 - self.alpha) * _minmax(self.emb.score(query))


def register_embedding_methods(register, encoder=None):
    """Add the embedding methods to the evaluation (see run_evaluation.py --embed)."""
    encoder = encoder or get_encoder()

    def method(make):
        def run(queries, docs, query_is_job):
            scorer = make().fit(docs)
            return np.vstack([scorer.score(q) for q in queries])
        return run

    register("Embedding (whole text)", method(lambda: EmbeddingScorer("whole", encoder)))
    register("Embedding (chunk max-sim)", method(lambda: EmbeddingScorer("maxsim", encoder)))
    register("Hybrid (BM25 + embedding)", method(lambda: HybridScorer(0.5, encoder)))
