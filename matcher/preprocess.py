"""Text preprocessing: tokenization, stopword removal, and resume section splitting."""

import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Words that are common in resumes and job postings but say nothing about skills.
DOMAIN_STOPWORDS = {
    "experience", "experienced", "work", "worked", "working", "team", "teams",
    "strong", "ability", "able", "skills", "skill", "including", "include",
    "using", "used", "use", "years", "year", "role", "responsibilities",
    "required", "requirements", "preferred", "plus", "candidate", "candidates",
    "looking", "join", "company", "opportunity", "etc", "e.g", "i.e",
    "knowledge", "understanding", "familiarity", "familiar", "excellent", "good",
    "new", "related", "relevant", "across", "within", "well", "high", "highly",
    # generic action verbs that appear in almost every posting and resume
    "build", "built", "building", "develop", "developed", "developing", "design",
    "designed", "create", "created", "help", "helped", "support", "supported",
    "ensure", "drive", "deliver", "delivered", "make", "made", "provide", "seeking",
    "write", "wrote", "turn", "own", "partner", "plus",
}

STOPWORDS = set(ENGLISH_STOP_WORDS) | DOMAIN_STOPWORDS

# Keeps tech tokens such as "c++", "c#", "node.js", ".net", "scikit-learn" intact.
TOKEN_RE = re.compile(r"[a-z0-9.+#][a-z0-9+#._-]*")


def tokenize(text, remove_stopwords=True):
    """Lowercase the text and split it into tokens."""
    tokens = []
    text = re.sub(r"\ba/b\b", "ab-testing", text.lower())  # keep "A/B testing" as one skill
    for tok in TOKEN_RE.findall(text):
        tok = tok.strip("._-")  # drop sentence punctuation like "python."
        if not tok or tok.isdigit() or len(tok) == 1 and tok not in {"c", "r"}:
            continue
        if remove_stopwords and tok in STOPWORDS:
            continue
        tokens.append(tok)
    return tokens


# Common resume section headers, mapped to a canonical name.
SECTION_HEADERS = {
    "summary": "Summary", "profile": "Summary", "objective": "Summary", "about me": "Summary",
    "experience": "Experience", "work experience": "Experience",
    "professional experience": "Experience", "employment": "Experience",
    "employment history": "Experience", "internships": "Experience",
    "research experience": "Experience", "relevant experience": "Experience",
    "education": "Education",
    "skills": "Skills", "technical skills": "Skills", "core skills": "Skills",
    "skills & interests": "Skills", "skills and interests": "Skills",
    "projects": "Projects", "personal projects": "Projects", "academic projects": "Projects",
    "certifications": "Certifications", "certificates": "Certifications",
    "awards": "Awards", "honors": "Awards", "honors & awards": "Awards",
    "publications": "Publications", "leadership": "Leadership", "activities": "Leadership",
}


def _header_name(line):
    """Return the canonical section name if this line is a section header, else None."""
    cleaned = re.sub(r"[^a-z& ]", "", line.lower()).strip()
    if len(line.strip()) > 40:
        return None
    return SECTION_HEADERS.get(cleaned)


def split_sections(resume_text):
    """Split a resume into (section_name, section_text) pairs.

    Lines that match a known header start a new section. Text before the first
    header goes into a "Header" section. If no headers are found, the whole
    resume is returned as one section.
    """
    sections = []
    current_name, current_lines = "Header", []
    for line in resume_text.splitlines():
        name = _header_name(line)
        if name:
            if any(l.strip() for l in current_lines):
                sections.append((current_name, "\n".join(current_lines).strip()))
            current_name, current_lines = name, []
        else:
            current_lines.append(line)
    if any(l.strip() for l in current_lines):
        sections.append((current_name, "\n".join(current_lines).strip()))

    # Merge repeated section names (e.g. two "Experience" blocks).
    merged = {}
    for name, text in sections:
        merged[name] = merged[name] + "\n" + text if name in merged else text
    return list(merged.items()) or [("Resume", resume_text.strip())]
