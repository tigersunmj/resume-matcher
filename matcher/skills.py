"""A small skill dictionary with aliases, and phrase matching against text.

Each canonical skill maps to the ways people write it, so "sklearn" in a resume
matches "scikit-learn" in a job description. Extend SKILLS to cover more fields.
"""

import re

SKILLS = {
    # Programming languages
    "Python": ["python"],
    "R": ["r", "rstudio"],
    "Java": ["java"],
    "C++": ["c++", "cpp"],
    "C": ["c"],
    "C#": ["c#", "csharp"],
    "JavaScript": ["javascript", "js", "es6"],
    "TypeScript": ["typescript"],
    "Go": ["go", "golang"],
    "Rust": ["rust"],
    "Scala": ["scala"],
    "MATLAB": ["matlab"],
    "SAS": ["sas"],
    "SQL": ["sql", "mysql", "postgresql", "postgres", "sqlite", "t-sql", "pl/sql"],
    "Bash": ["bash", "shell scripting", "shell"],
    "VBA": ["vba"],
    # Data / ML libraries
    "pandas": ["pandas"],
    "NumPy": ["numpy"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "TensorFlow": ["tensorflow"],
    "PyTorch": ["pytorch", "torch"],
    "Keras": ["keras"],
    "XGBoost": ["xgboost", "lightgbm", "gradient boosting"],
    "Spark": ["spark", "pyspark", "apache spark"],
    "Hadoop": ["hadoop"],
    "Airflow": ["airflow"],
    "dbt": ["dbt"],
    "Hugging Face": ["hugging face", "huggingface", "transformers library"],
    # Data / ML concepts
    "Machine Learning": ["machine learning", "ml"],
    "Deep Learning": ["deep learning", "neural network", "neural networks"],
    "NLP": ["nlp", "natural language processing", "text mining", "text analytics"],
    "Computer Vision": ["computer vision", "image recognition"],
    "LLMs": ["llm", "llms", "large language model", "large language models", "generative ai", "genai"],
    "Statistics": ["statistics", "statistical", "statistical analysis", "statistical modeling"],
    "A/B Testing": ["ab-testing", "ab testing", "experimentation", "experiment design"],
    "Regression": ["regression", "linear regression", "logistic regression"],
    "Time Series": ["time series", "forecasting"],
    "Data Visualization": ["data visualization", "visualization", "dashboards", "dashboard"],
    "Data Analysis": ["data analysis", "data analytics", "analytics"],
    "ETL": ["etl", "data pipeline", "data pipelines"],
    "Information Retrieval": ["information retrieval", "search engine", "bm25", "tf-idf"],
    "Elasticsearch": ["elasticsearch", "opensearch", "solr", "lucene"],
    "Recommender Systems": ["recommender system", "recommender systems", "recommendation system"],
    # BI / tools
    "Excel": ["excel", "spreadsheets", "spreadsheet"],
    "Tableau": ["tableau"],
    "Power BI": ["power bi", "powerbi"],
    "Git": ["git", "github", "gitlab", "version control"],
    "Jupyter": ["jupyter", "jupyter notebook"],
    "Linux": ["linux", "unix"],
    # Cloud / infra
    "AWS": ["aws", "amazon web services", "ec2", "s3", "sagemaker"],
    "GCP": ["gcp", "google cloud", "bigquery"],
    "Azure": ["azure"],
    "Docker": ["docker", "containers"],
    "Kubernetes": ["kubernetes", "k8s"],
    "CI/CD": ["ci/cd", "continuous integration", "jenkins", "github actions"],
    "Snowflake": ["snowflake"],
    "MongoDB": ["mongodb", "mongo", "nosql"],
    "Redis": ["redis"],
    "Kafka": ["kafka"],
    # Web / software
    "React": ["react", "react.js", "reactjs"],
    "Node.js": ["node.js", "nodejs", "node"],
    "HTML/CSS": ["html", "css", "html5"],
    "REST APIs": ["rest", "rest api", "rest apis", "restful", "api development"],
    "Django": ["django"],
    "Flask": ["flask"],
    "Spring": ["spring", "spring boot"],
    "Microservices": ["microservices"],
    "Data Structures & Algorithms": ["data structures", "algorithms"],
    "Object-Oriented Programming": ["object-oriented", "oop", "object oriented"],
    "Unit Testing": ["unit testing", "unit tests", "pytest", "junit"],
    "Agile": ["agile", "scrum"],
    # Finance / quant
    "Financial Modeling": ["financial modeling", "financial modelling", "dcf", "lbo", "valuation"],
    "Accounting": ["accounting", "gaap"],
    "Derivatives": ["derivatives", "options pricing", "option pricing", "options and futures",
                    "futures and options", "options", "futures"],
    "Risk Management": ["risk management", "risk modeling", "var"],
    "Portfolio Management": ["portfolio management", "portfolio construction", "asset allocation"],
    "Backtesting": ["backtesting", "backtest", "back-testing"],
    "Probability": ["probability", "stochastic", "stochastic calculus"],
    "Bloomberg": ["bloomberg"],
    # Soft skills (kept separate so they can be reported differently)
    "Communication": ["communication", "communicate", "presentation skills"],
    "Leadership": ["leadership", "led a team", "mentored"],
    "Project Management": ["project management"],
}

SOFT_SKILLS = {"Communication", "Leadership", "Project Management", "Agile"}

# Very short aliases that are also ordinary words; only matched in "skill-like" contexts.
_AMBIGUOUS = {"r", "c", "go", "rust", "spring", "node", "shell", "options", "futures",
              "rest", "var", "ml", "js", "mongo", "torch", "visualization", "containers"}


def _normalize(text):
    """Lowercase, turn punctuation into spaces (keeping + # . / - inside tokens),
    and pad with spaces so whole-phrase search works with ' alias '."""
    t = text.lower()
    t = re.sub(r"\ba/b\b", "ab-testing", t)
    t = re.sub(r"[^a-z0-9+#./\-]+", " ", t)
    t = re.sub(r"[./\-]+(\s|$)", " ", t)      # strip trailing punctuation: "python." -> "python"
    t = re.sub(r"(^|\s)[./\-]+", " ", t)
    return f" {' '.join(t.split())} "


def _skill_context(text):
    """Return the parts of the text that read like skill lists (comma/pipe separated
    lines or lines under a 'skills' heading), where ambiguous aliases are safe to match."""
    keep = []
    for line in text.splitlines():
        if line.count(",") >= 2 or "|" in line or re.search(r"skills|languages|tools|technolog|proficien|experience (with|in)|familiar with|knowledge of", line, re.I):
            keep.append(line)
    return _normalize("\n".join(keep))


def extract_skills(text):
    """Return the set of canonical skills mentioned in the text."""
    norm = _normalize(text)
    listy = _skill_context(text)
    found = set()
    for skill, aliases in SKILLS.items():
        for alias in aliases:
            a = _normalize(alias).strip()
            hay = listy if alias in _AMBIGUOUS else norm
            if f" {a} " in hay:
                found.add(skill)
                break
    return found
