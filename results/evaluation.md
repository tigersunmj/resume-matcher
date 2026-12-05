# Evaluation results

15 resumes x 15 job descriptions, 225 pairs (2 = good, 1 = partial, 0 = poor).
Trap@3 = times the keyword-stuffed resume appears in a top 3 (recruiter view, lower is better).

### Recruiter view (JD -> resumes)

| Method | P@1 | P@3 | nDCG@5 | MRR | Trap@3 |
|---|---|---|---|---|---|
| TF-IDF cosine | **1.000** | **0.733** | 0.926 | **1.000** | **6** |
| BM25 | **1.000** | 0.711 | **0.929** | **1.000** | 7 |
| Skill coverage | 0.800 | 0.578 | 0.823 | 0.873 | 11 |
| Combined (skills + TF-IDF) | **1.000** | 0.600 | 0.912 | **1.000** | 11 |
| Embedding (whole text) | 0.933 | 0.711 | 0.900 | 0.956 | **6** |
| Embedding (chunk max-sim) | 0.933 | 0.711 | 0.926 | 0.967 | **6** |
| Hybrid (BM25 + embedding) | 0.933 | 0.711 | 0.925 | 0.967 | **6** |

### Job-seeker view (resume -> JDs)

| Method | P@1 | P@3 | nDCG@5 | MRR |
|---|---|---|---|---|
| TF-IDF cosine | 0.929 | 0.810 | 0.947 | 0.946 |
| BM25 | 0.929 | 0.810 | 0.951 | 0.946 |
| Skill coverage | 0.929 | 0.762 | 0.903 | 0.964 |
| Combined (skills + TF-IDF) | **1.000** | 0.786 | 0.924 | **1.000** |
| Embedding (whole text) | **1.000** | **0.905** | **0.979** | **1.000** |
| Embedding (chunk max-sim) | **1.000** | 0.881 | 0.965 | **1.000** |
| Hybrid (BM25 + embedding) | 0.929 | 0.857 | 0.958 | 0.952 |

## Top-1 mistakes (first result was not a good fit)

- Recruiter view (JD -> resumes) | Skill coverage | query `frontend_engineer` -> top `fullstack_dev` (label 1)
- Recruiter view (JD -> resumes) | Skill coverage | query `ml_engineer` -> top `keyword_stuffer` (label 0)
- Recruiter view (JD -> resumes) | Skill coverage | query `retrieval_research_engineer` -> top `accountant` (label 0)
- Recruiter view (JD -> resumes) | Embedding (whole text) | query `data_science_intern` -> top `keyword_stuffer` (label 0)
- Recruiter view (JD -> resumes) | Embedding (chunk max-sim) | query `product_analyst` -> top `ds_student` (label 1)
- Recruiter view (JD -> resumes) | Hybrid (BM25 + embedding) | query `product_analyst` -> top `ds_student` (label 1)
- Job-seeker view (resume -> JDs) | TF-IDF cosine | query `teacher_to_analyst` -> top `ds_experimentation` (label 1)
- Job-seeker view (resume -> JDs) | BM25 | query `teacher_to_analyst` -> top `ds_experimentation` (label 1)
- Job-seeker view (resume -> JDs) | Skill coverage | query `teacher_to_analyst` -> top `accounting_intern` (label 0)
- Job-seeker view (resume -> JDs) | Hybrid (BM25 + embedding) | query `teacher_to_analyst` -> top `ds_experimentation` (label 1)
