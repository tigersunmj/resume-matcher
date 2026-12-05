"""Step 1 demo: rank three toy resumes against one job description,
then rank the sections of the best resume."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from matcher.preprocess import split_sections, tokenize
from matcher.scoring import BM25Scorer, TfidfScorer, rank

JD = """Data Scientist Intern
We are looking for a data science intern to build machine learning models in Python.
Requirements: Python, pandas, scikit-learn, SQL, statistics, A/B testing.
Experience with NLP or text mining is a plus. Familiarity with AWS preferred."""

RESUMES = {
    "ds_student": """Alex Chen
Summary
Statistics student interested in machine learning and NLP.
Skills
Python, pandas, scikit-learn, SQL, R, Tableau
Experience
Data Analyst Intern, Acme Corp
- Built a churn prediction model in Python with scikit-learn
- Designed and analyzed A/B testing experiments for the pricing team
Projects
Text classification of product reviews using TF-IDF and logistic regression
Education
B.S. Statistics, University of Illinois""",

    "web_dev": """Jordan Lee
Skills
JavaScript, React, Node.js, HTML, CSS, MongoDB
Experience
Frontend Developer Intern, WebWorks
- Built responsive web pages in React
- Wrote REST APIs with Node.js and Express
Education
B.S. Computer Science""",

    "finance": """Sam Park
Experience
Investment Banking Summer Analyst, Big Bank
- Built DCF and LBO models in Excel
- Prepared pitch books for M&A clients
Skills
Excel, PowerPoint, financial modeling, SQL basics
Education
B.S. Finance""",
}

print("Tokens of the JD:")
print(tokenize(JD), "\n")

names = list(RESUMES)
docs = [RESUMES[n] for n in names]

for scorer in (TfidfScorer(), BM25Scorer()):
    scorer.fit(docs)
    print(f"{type(scorer).__name__} ranking of resumes:")
    for name, s in rank(scorer.score(JD), names):
        print(f"  {name:12s} {s:.3f}")
    print()

print("Sections of ds_student:")
sections = split_sections(RESUMES["ds_student"])
for name, text in sections:
    print(f"  [{name}] {text[:60]!r}")

bm25 = BM25Scorer().fit([t for _, t in sections])
print("\nBM25 ranking of ds_student sections:")
for name, s in rank(bm25.score(JD), [n for n, _ in sections]):
    print(f"  {name:12s} {s:.3f}")
