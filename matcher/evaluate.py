"""Evaluation: compare scoring methods on the labeled resume-job dataset.

Two ranking tasks are evaluated:
  * Recruiter view  - query = a job description, rank all resumes.
  * Job-seeker view - query = a resume, rank all job descriptions.

Labels: 2 = good fit, 1 = partial fit, 0 = poor fit (pairs not in labels.csv are 0).

Metrics (averaged over queries):
  * P@1    - is the top result a good fit (label 2)?
  * P@3    - fraction of the top 3 that are good or partial fits (label >= 1).
  * nDCG@5 - graded ranking quality with gain 2^label - 1.
  * MRR    - 1 / rank of the first good fit.
"""

import csv
import math
import os

import numpy as np

from .analyzer import analyze
from .scoring import BM25Scorer, TfidfScorer
from .skills import SOFT_SKILLS, extract_skills

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def load_dataset(data_dir=DATA_DIR):
    def read_dir(sub):
        folder = os.path.join(data_dir, sub)
        out = {}
        for fn in sorted(os.listdir(folder)):
            if fn.endswith(".txt"):
                with open(os.path.join(folder, fn), encoding="utf-8") as f:
                    out[fn[:-4]] = f.read()
        return out

    resumes, jobs = read_dir("resumes"), read_dir("jobs")
    labels = {}
    with open(os.path.join(data_dir, "labels.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            labels[(row["resume"], row["job"])] = int(row["label"])
    return resumes, jobs, labels


# ---------------------------------------------------------------- methods
# Each method returns a score matrix of shape (n_queries, n_docs).

def _retrieval(scorer_cls):
    def run(queries, docs, query_is_job):
        scorer = scorer_cls().fit(docs)
        return np.vstack([scorer.score(q) for q in queries])
    return run


def _pairwise(pair_fn):
    """Wrap a function f(resume, job) -> score so it works for both directions."""
    def run(queries, docs, query_is_job):
        if query_is_job:
            return np.array([[pair_fn(d, q) for d in docs] for q in queries])
        return np.array([[pair_fn(q, d) for d in docs] for q in queries])
    return run


def skill_coverage(resume, job):
    jd = extract_skills(job)
    basis = (jd - SOFT_SKILLS) or jd
    return len(basis & extract_skills(resume)) / len(basis) if basis else 0.0


def combined_score(resume, job):
    return analyze(resume, job)["overall_score"]


METHODS = {
    "TF-IDF cosine": _retrieval(TfidfScorer),
    "BM25": _retrieval(BM25Scorer),
    "Skill coverage": _pairwise(skill_coverage),
    "Combined (skills + TF-IDF)": _pairwise(combined_score),
}


def register_method(name, fn):
    """Add another method, e.g. embeddings, without changing this file."""
    METHODS[name] = fn


# ---------------------------------------------------------------- metrics

def _metrics(ranked_labels, k_p=3, k_ndcg=5):
    rels = list(ranked_labels)
    p1 = 1.0 if rels and rels[0] == 2 else 0.0
    p3 = sum(1 for r in rels[:k_p] if r >= 1) / k_p
    dcg = sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(rels[:k_ndcg]))
    ideal = sorted(rels, reverse=True)
    idcg = sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(ideal[:k_ndcg]))
    ndcg = dcg / idcg if idcg else 0.0
    mrr = next((1 / (i + 1) for i, r in enumerate(rels) if r == 2), 0.0)
    return {"P@1": p1, "P@3": p3, "nDCG@5": ndcg, "MRR": mrr}


TRAP_RESUMES = {"keyword_stuffer"}  # resumes that list many skills with no real experience


def evaluate(methods=None, data_dir=DATA_DIR):
    """Return {task: {method: {metric: value}}} and a list of top-1 mistakes.

    Queries with no relevant document (e.g. the keyword-stuffed resume) are skipped
    for the ranking metrics. In the recruiter view we also count how often a trap
    resume is ranked in the top 3 ("Trap@3", lower is better)."""
    resumes, jobs, labels = load_dataset(data_dir)
    r_ids, j_ids = list(resumes), list(jobs)
    tasks = {
        "Recruiter view (JD -> resumes)": (j_ids, r_ids, True),
        "Job-seeker view (resume -> JDs)": (r_ids, j_ids, False),
    }
    text = {**{("r", k): v for k, v in resumes.items()}, **{("j", k): v for k, v in jobs.items()}}
    results, mistakes = {}, []

    for task, (q_ids, d_ids, query_is_job) in tasks.items():
        q_kind, d_kind = ("j", "r") if query_is_job else ("r", "j")
        q_texts = [text[(q_kind, q)] for q in q_ids]
        d_texts = [text[(d_kind, d)] for d in d_ids]
        results[task] = {}
        for name, fn in (methods or METHODS).items():
            scores = fn(q_texts, d_texts, query_is_job)
            per_query, traps = [], 0
            for qi, q in enumerate(q_ids):
                order = np.argsort(-scores[qi], kind="stable")
                ranked = [d_ids[i] for i in order]
                lab = [labels.get((d, q) if query_is_job else (q, d), 0) for d in ranked]
                if query_is_job:
                    traps += sum(1 for d in ranked[:3] if d in TRAP_RESUMES)
                if max(lab) == 0:
                    continue
                per_query.append(_metrics(lab))
                if lab[0] != 2:
                    mistakes.append((task, name, q, ranked[0], lab[0]))
            results[task][name] = {m: float(np.mean([pq[m] for pq in per_query])) for m in per_query[0]}
            if query_is_job:
                results[task][name]["Trap@3"] = float(traps)
    return results, mistakes


def to_markdown(results):
    lines = []
    for task, by_method in results.items():
        metrics = list(next(iter(by_method.values())))
        lines += [f"### {task}", "", "| Method | " + " | ".join(metrics) + " |",
                  "|---|" + "---|" * len(metrics)]
        best = {m: (min if m == "Trap@3" else max)(v[m] for v in by_method.values()) for m in metrics}
        for name, vals in by_method.items():
            fmt = lambda m: f"{vals[m]:.0f}" if m == "Trap@3" else f"{vals[m]:.3f}"
            cells = [f"**{fmt(m)}**" if vals[m] == best[m] else fmt(m) for m in metrics]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)
