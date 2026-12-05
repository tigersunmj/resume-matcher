"""Web interface: paste a resume and a job description, get the analysis.

Usage:
    python app.py            # then open http://127.0.0.1:5000
"""

import os

from flask import Flask, render_template, request

from matcher.analyzer import analyze
from matcher.evaluate import load_dataset

app = Flask(__name__)

# Example resumes and jobs from the evaluation dataset, for quick demos.
EXAMPLE_RESUMES, EXAMPLE_JOBS, _ = load_dataset()

try:  # embeddings are optional
    import sentence_transformers  # noqa: F401
    EMBEDDINGS_AVAILABLE = True
except ImportError:
    EMBEDDINGS_AVAILABLE = False

_encoder = None


def get_encoder():
    global _encoder
    if _encoder is None:
        from matcher.embeddings import get_encoder as load
        _encoder = load()
    return _encoder


@app.route("/", methods=["GET", "POST"])
def index():
    resume = request.form.get("resume", "")
    jd = request.form.get("jd", "")
    use_embed = EMBEDDINGS_AVAILABLE and request.form.get("embed") == "on"

    # "Load example" buttons fill the text boxes from the dataset.
    if request.form.get("load_resume") in EXAMPLE_RESUMES:
        resume = EXAMPLE_RESUMES[request.form["load_resume"]]
    if request.form.get("load_job") in EXAMPLE_JOBS:
        jd = EXAMPLE_JOBS[request.form["load_job"]]

    result, error = None, None
    if request.method == "POST" and request.form.get("action") == "analyze":
        if not resume.strip() or not jd.strip():
            error = "Please paste both a resume and a job description."
        else:
            result = analyze(resume, jd, encoder=get_encoder() if use_embed else None)

    return render_template(
        "index.html", resume=resume, jd=jd, result=result, error=error,
        use_embed=use_embed, embeddings_available=EMBEDDINGS_AVAILABLE,
        example_resumes=sorted(EXAMPLE_RESUMES), example_jobs=sorted(EXAMPLE_JOBS),
    )


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1", port=int(os.environ.get("PORT", 5000)))
