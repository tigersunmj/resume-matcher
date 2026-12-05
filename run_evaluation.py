"""Run all scoring methods on the labeled dataset and write results/evaluation.md.

Usage:
    python run_evaluation.py            # TF-IDF, BM25, skill coverage, combined
    python run_evaluation.py --embed    # also sentence embeddings (needs sentence-transformers)
"""

import argparse
import os

from matcher.evaluate import evaluate, register_method, to_markdown


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--embed", action="store_true", help="include embedding-based methods")
    args = p.parse_args()

    if args.embed:
        try:
            import sentence_transformers  # noqa: F401
        except ImportError:
            raise SystemExit("sentence-transformers is not installed. Run:\n"
                             "    pip install sentence-transformers")
        from matcher.embeddings import register_embedding_methods
        print("Loading the embedding model (the first run downloads about 90 MB)...")
        register_embedding_methods(register_method)

    results, mistakes = evaluate()
    table = to_markdown(results)

    lines = ["# Evaluation results", "",
             "15 resumes x 15 job descriptions, 225 pairs (2 = good, 1 = partial, 0 = poor).",
             "Trap@3 = times the keyword-stuffed resume appears in a top 3 (recruiter view, lower is better).", "",
             table, "## Top-1 mistakes (first result was not a good fit)", ""]
    for task, method, query, top, label in mistakes:
        lines.append(f"- {task} | {method} | query `{query}` -> top `{top}` (label {label})")
    report = "\n".join(lines) + "\n"

    os.makedirs("results", exist_ok=True)
    with open("results/evaluation.md", "w", encoding="utf-8") as f:
        f.write(report)
    print(report)


if __name__ == "__main__":
    main()
