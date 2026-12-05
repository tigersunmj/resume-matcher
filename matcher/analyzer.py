"""Analyze one resume against one job description.

Produces the three outputs promised in the proposal:
  1. an overall match score (0-100),
  2. skills/keywords from the posting that the resume is missing,
  3. which resume sections match the posting best.
"""

import re

import numpy as np

from .preprocess import split_sections, tokenize
from .scoring import BM25Scorer, TfidfScorer
from .skills import SKILLS, SOFT_SKILLS, extract_skills

# Weights for the overall score. Skill coverage is weighted more because it is
# what applicant tracking systems mostly check; TF-IDF similarity catches the rest.
W_SKILLS = 0.6
W_TEXT = 0.4
COSINE_CAP = 0.5  # a TF-IDF cosine of 0.5+ between a resume and a JD is already a very close match


def _jd_units(jd_text):
    """Split the JD into lines/sentences so TF-IDF has more than one document to learn IDF from."""
    parts = re.split(r"[\n.;•]+", jd_text)
    return [p for p in (s.strip() for s in parts) if len(p.split()) >= 2]


def _alias_tokens():
    toks = set()
    for aliases in SKILLS.values():
        for a in aliases:
            toks.update(tokenize(a, remove_stopwords=False))
    return toks


_ALIAS_TOKENS = _alias_tokens()


def missing_keywords(jd_text, resume_text, top_n=8):
    """Important JD words (by TF-IDF weight within the JD) that never appear in the resume
    and are not already covered by the skill dictionary."""
    units = _jd_units(jd_text) or [jd_text]
    tfidf = TfidfScorer().fit(units + [resume_text])
    vec = tfidf.vectorizer.transform([jd_text]).toarray().ravel()
    vocab = tfidf.vectorizer.get_feature_names_out()
    resume_tokens = set(tokenize(resume_text))
    out = []
    for idx in np.argsort(-vec):
        if vec[idx] <= 0 or len(out) >= top_n:
            break
        term = vocab[idx]
        words = term.split()
        if len(words) > 1:  # keep this list to single words; phrases are mostly covered by skills
            continue
        if term in resume_tokens or term in _ALIAS_TOKENS:
            continue
        out.append(term)
    return out


def semantic_matches(resume_text, jd_text, encoder):
    """For each JD requirement (line/sentence), the resume line closest in meaning."""
    from .embeddings import chunk
    reqs, lines = chunk(jd_text), chunk(resume_text)
    sims = encoder(reqs) @ encoder(lines).T
    out = []
    for i, req in enumerate(reqs):
        j = int(sims[i].argmax())
        out.append({"requirement": req, "best_line": lines[j], "similarity": round(float(sims[i, j]), 3)})
    score = float(sims.max(axis=1).mean())
    return round(score, 3), out


def analyze(resume_text, jd_text, encoder=None):
    """encoder: optional embedding function (see matcher.embeddings.get_encoder)."""
    sections = split_sections(resume_text)
    names = [n for n, _ in sections]
    texts = [t for _, t in sections]

    # --- 1. skill coverage ---
    jd_skills = extract_skills(jd_text)
    resume_skills = extract_skills(resume_text)
    jd_hard = jd_skills - SOFT_SKILLS
    matched = jd_skills & resume_skills
    missing = jd_skills - resume_skills
    basis = jd_hard if jd_hard else jd_skills
    coverage = len(basis & resume_skills) / len(basis) if basis else 0.0

    # --- 2. overall text similarity (TF-IDF cosine) ---
    # IDF is learned from the resume sections plus the JD's sentences.
    tfidf = TfidfScorer().fit(texts + _jd_units(jd_text) + [resume_text])
    tfidf.doc_matrix = tfidf.vectorizer.transform([resume_text])
    cosine = float(tfidf.score(jd_text)[0])

    overall = 100 * (W_SKILLS * coverage + W_TEXT * min(1.0, cosine / COSINE_CAP))
    if overall >= 70:
        verdict = "Strong match"
    elif overall >= 40:
        verdict = "Partial match"
    else:
        verdict = "Weak match"

    # --- 3. section ranking (BM25, JD as the query, sections as documents) ---
    bm25 = BM25Scorer().fit(texts)
    sec_scores = bm25.score(jd_text)
    total = sec_scores.sum()
    section_report = []
    for i in np.argsort(-sec_scores, kind="stable"):
        section_report.append({
            "section": names[i],
            "bm25": round(float(sec_scores[i]), 3),
            "share": round(float(sec_scores[i] / total * 100), 1) if total > 0 else 0.0,
            "skills": sorted(extract_skills(texts[i]) & jd_skills),
        })

    result = {
        "overall_score": round(overall, 1),
        "verdict": verdict,
        "skill_coverage": round(coverage, 3),
        "tfidf_cosine": round(cosine, 3),
        "jd_skills": sorted(jd_skills),
        "matched_skills": sorted(matched),
        "missing_skills": sorted(missing - SOFT_SKILLS),
        "missing_soft_skills": sorted(missing & SOFT_SKILLS),
        "missing_keywords": missing_keywords(jd_text, resume_text),
        "sections": section_report,
    }
    if encoder is not None:
        score, matches = semantic_matches(resume_text, jd_text, encoder)
        result["semantic_score"] = score
        result["semantic_matches"] = matches
    return result


def format_report(result):
    """Plain-text version of the analysis, for the command line."""
    lines = [
        f"Overall match: {result['overall_score']}/100 ({result['verdict']})",
        f"  skill coverage {result['skill_coverage']:.0%}, TF-IDF cosine {result['tfidf_cosine']:.3f}",
        "",
        f"Matched skills ({len(result['matched_skills'])}): {', '.join(result['matched_skills']) or '-'}",
        f"Missing skills ({len(result['missing_skills'])}): {', '.join(result['missing_skills']) or '-'}",
    ]
    if result["missing_soft_skills"]:
        lines.append(f"Missing soft skills: {', '.join(result['missing_soft_skills'])}")
    if result["missing_keywords"]:
        lines.append(f"Other JD keywords not in resume: {', '.join(result['missing_keywords'])}")
    lines += ["", "Sections ranked by relevance to the JD (BM25):"]
    for s in result["sections"]:
        if s["share"] == 0 and not s["skills"]:
            continue
        skills = f"  [{', '.join(s['skills'])}]" if s["skills"] else ""
        lines.append(f"  {s['section']:15s} {s['share']:5.1f}%{skills}")
    if "semantic_matches" in result:
        lines += ["", f"Semantic similarity (embeddings): {result['semantic_score']:.3f}",
                  "Closest resume line for each JD requirement:"]
        for m in result["semantic_matches"]:
            lines.append(f"  {m['similarity']:.2f}  {m['requirement'][:50]!r} -> {m['best_line'][:60]!r}")
    return "\n".join(lines)
