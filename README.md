# Resume–Job Description Matching and Gap Analyzer

CS 410 (Text Information Systems), Fall 2026 course project — Mengjia Sun (msun57)

**Tutorial video:** https://mediaspace.illinois.edu/media/t/1_n49pod6l

Paste in a resume and a job description, and the tool tells you three things:

1. **An overall match score (0–100)**
2. **Skills and keywords from the posting that the resume is missing**
3. **Which resume sections match the posting best**

The job description is treated as the **query** and the resume (or each resume section) as a **document**, so the
problem becomes a ranked retrieval task. The project implements and compares TF-IDF cosine similarity, BM25
(written from scratch), dictionary-based skill matching, and sentence embeddings, and evaluates them on a labeled
set of resume–job pairs with Precision@K and nDCG.

---

## Quick start

Requires Python 3.9+.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt     # sentence-transformers is optional; remove it for a lighter install
```

**Web interface**

```bash
python app.py
```

Open <http://127.0.0.1:5000>, paste a resume and a job description (or load one of the examples), and click
**Analyze match**. Tick *Semantic matching* to also see, for each requirement in the posting, the resume line closest
in meaning.

**Command line**

```bash
python match.py data/resumes/ds_student.txt data/jobs/data_science_intern.txt
python match.py RESUME.txt JD.txt --embed     # add embedding-based matches
python match.py RESUME.txt JD.txt --json      # full result as JSON
```

**Evaluation**

```bash
python run_evaluation.py           # TF-IDF, BM25, skill coverage, combined score
python run_evaluation.py --embed   # also the embedding methods (downloads a ~90 MB model on first run)
```

Results are written to `results/evaluation.md`.

---

## How it works

### Preprocessing (`matcher/preprocess.py`)
- Lowercasing and tokenization that keeps technical tokens intact (`c++`, `c#`, `node.js`, `scikit-learn`,
  `A/B testing`).
- Stopword removal: the standard English list plus words that appear in almost every posting or resume but say
  nothing about skills (*experience, team, strong, required, build, develop, …*).
- **Section splitting**: lines that match common headers (Summary, Experience, Skills, Projects, Education, …) start a
  new section, so each section can be scored as its own document.

### Retrieval scoring (`matcher/scoring.py`)
- **TF-IDF cosine similarity** (scikit-learn `TfidfVectorizer`, unigrams + bigrams, sublinear TF).
- **Okapi BM25**, implemented from scratch with k1 = 1.2, b = 0.75:

  score(q, d) = Σ<sub>t∈q</sub> IDF(t) · tf(t,d)·(k1+1) / (tf(t,d) + k1·(1 − b + b·|d|/avgdl)),
  IDF(t) = ln((N − df(t) + 0.5)/(df(t) + 0.5) + 1)

  A term repeated in the job description gets a small, saturating extra weight.

### Skill gap analysis (`matcher/skills.py`, `matcher/analyzer.py`)
- A dictionary of ~90 skills with aliases (e.g. `sklearn` → scikit-learn, `postgres` → SQL, `k8s` → Kubernetes).
  Short aliases that are also ordinary words (`R`, `C`, `Go`, `options`, `rest`) only count inside skill lists or
  phrases like "proficient in …", so "go to the store" is not read as the Go language.
- **Missing skills** = skills found in the job description but not in the resume (soft skills are reported
  separately). **Other missing keywords** = the job description's highest-TF-IDF words that never appear in the resume.
- **Overall score** = 100 × (0.6 × skill coverage + 0.4 × min(1, TF-IDF cosine / 0.5)).
  ≥ 70 is a strong match, 40–70 partial, < 40 weak. The weights are a heuristic; see the evaluation for how this score
  compares to the individual methods.
- **Section ranking**: BM25 with the job description as the query and the resume sections as documents. Each section's
  share of the total score is shown, together with the job skills it contains.

### Semantic similarity (`matcher/embeddings.py`, optional)
Uses `sentence-transformers/all-MiniLM-L6-v2`.
- **Whole text**: one embedding per document, cosine similarity.
- **Chunk max-sim**: both texts are split into lines/sentences; each query line finds its most similar document line,
  and the score is the average of those maxima — a "soft" coverage that works even when the wording differs.
- **Hybrid**: 0.5 × BM25 + 0.5 × chunk max-sim, each min-max normalized within the query.

---

## Evaluation

### Dataset (`data/`)
15 resumes and 15 job descriptions written for this project, covering data science, ML engineering, data analysis,
backend / frontend / full-stack software, data engineering, search/NLP, quant research, investment banking, product
analytics, DevOps and accounting. Every one of the 225 resume–job pairs has a label: **2 = good fit**, **1 = partial
fit**, **0 = poor fit** (`labels.csv` lists the 2s and 1s; all other pairs are 0). Labels were fixed before any method
was run.

The set deliberately includes hard cases:
- `keyword_stuffer`: a resume that lists 20 technical skills but whose only experience is retail sales (should never
  rank high).
- `teacher_to_analyst`: a career changer who describes analysis work in everyday words rather than standard terms.
- `retrieval_research_engineer`: a job description written with no technical buzzwords at all.
- Near-duplicate roles: full-stack vs. frontend vs. backend; experimentation data scientist vs. ML-focused data science.

### Tasks and metrics
- **Recruiter view**: each job description is the query; rank all 15 resumes.
- **Job-seeker view**: each resume is the query; rank all 15 job descriptions (the keyword-stuffed resume is skipped
  as a query because no job fits it).
- **P@1** (top result is a good fit), **P@3** (share of the top 3 that are good or partial), **nDCG@5** (gain 2^label − 1),
  **MRR** (reciprocal rank of the first good fit), and **Trap@3** (how many times, over the 15 job queries, the
  keyword-stuffed resume lands in the top 3; lower is better).

### Results

Recruiter view (JD → resumes)

| Method | P@1 | P@3 | nDCG@5 | MRR | Trap@3 ↓ |
|---|---|---|---|---|---|
| TF-IDF cosine | **1.000** | **0.733** | 0.926 | **1.000** | **6** |
| BM25 | **1.000** | 0.711 | **0.929** | **1.000** | 7 |
| Skill coverage | 0.800 | 0.578 | 0.823 | 0.873 | 11 |
| Combined (skills + TF-IDF) | **1.000** | 0.600 | 0.912 | **1.000** | 11 |
| Embedding (whole text) | 0.933 | 0.711 | 0.900 | 0.956 | **6** |
| Embedding (chunk max-sim) | 0.933 | 0.711 | 0.926 | 0.967 | **6** |
| Hybrid (BM25 + embedding) | 0.933 | 0.711 | 0.925 | 0.967 | **6** |

Job-seeker view (resume → JDs)

| Method | P@1 | P@3 | nDCG@5 | MRR |
|---|---|---|---|---|
| TF-IDF cosine | 0.929 | 0.810 | 0.947 | 0.946 |
| BM25 | 0.929 | 0.810 | 0.951 | 0.946 |
| Skill coverage | 0.929 | 0.762 | 0.903 | 0.964 |
| Combined (skills + TF-IDF) | **1.000** | 0.786 | 0.924 | **1.000** |
| Embedding (whole text) | **1.000** | **0.905** | **0.979** | **1.000** |
| Embedding (chunk max-sim) | **1.000** | 0.881 | 0.965 | **1.000** |
| Hybrid (BM25 + embedding) | 0.929 | 0.857 | 0.958 | 0.952 |

*Embedding rows come from a run on a MacBook Air (CPU). Rerun `python run_evaluation.py --embed` to regenerate
`results/evaluation.md`; small differences in the hybrid row can come from preprocessing updates.*

### What the results show
- **Skill matching alone is easy to fool.** The keyword-stuffed resume reached the top 3 for 11 of 15 job queries and
  was ranked first for the ML engineer job. Methods that look at the whole text (TF-IDF, BM25, embeddings) let it in
  only 6–7 times. The combined score inherits the weakness through its 60% skill weight.
- **Skill matching fails when the posting has no dictionary terms.** For `retrieval_research_engineer`, every resume
  has 0% skill coverage, so the ranking is arbitrary. Methods that read the full text, including all embedding
  variants, ranked the right resume first.
- **Embeddings help most with different wording.** In the job-seeker view, TF-IDF and BM25 did not put the data analyst
  job first for the career changer, while the embedding methods did; whole-text embeddings had the best scores on
  every metric in this view.
- **Exact terms still matter for recruiters.** In the recruiter view TF-IDF and BM25 were slightly better than
  embeddings (one query out of 15: the product analyst job ranked the data science student, a partial fit, first).
- **The simple 50/50 hybrid did not beat the better of its two parts.**

### Limitations
- The dataset is small and was written by the author, so one query changes a metric by about 0.07; differences of
  that size between methods should not be over-interpreted. A larger set of real resumes and postings would be the
  natural next step.
- The skill dictionary is hand-made and favors tech, data and finance roles.
- Resumes must be plain text; PDF parsing is not included.
- The overall score weights (60/40) were chosen by hand rather than learned.

---

## Project structure

```
app.py                 web interface (Flask)
match.py               command line tool
run_evaluation.py      runs all methods on the dataset, writes results/evaluation.md
matcher/
  preprocess.py        tokenization, stopwords, resume section splitting
  scoring.py           TF-IDF cosine and BM25
  skills.py            skill dictionary and matching
  analyzer.py          match score, missing skills, section ranking
  embeddings.py        sentence-embedding scorers (optional)
  evaluate.py          dataset loading and P@K / nDCG / MRR
templates/index.html   web page
data/                  resumes, job descriptions, labels.csv
examples/              step-by-step demo script and sample files
```

## Use of AI tools
This project was developed with help from an AI assistant (Claude), which generated much of the code and the
evaluation dataset under my direction. I reviewed, ran and tested all of it, and I am responsible for its content.
