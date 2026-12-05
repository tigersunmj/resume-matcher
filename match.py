"""Command line: compare a resume with a job description.

Usage:
    python match.py RESUME.txt JD.txt [--json]
"""

import argparse
import json

from matcher.analyzer import analyze, format_report


def main():
    p = argparse.ArgumentParser(description="Resume vs job description matcher")
    p.add_argument("resume", help="path to a plain-text resume")
    p.add_argument("jd", help="path to a plain-text job description")
    p.add_argument("--embed", action="store_true", help="also show embedding-based matches")
    p.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = p.parse_args()

    with open(args.resume, encoding="utf-8") as f:
        resume = f.read()
    with open(args.jd, encoding="utf-8") as f:
        jd = f.read()

    encoder = None
    if args.embed:
        from matcher.embeddings import get_encoder
        encoder = get_encoder()
    result = analyze(resume, jd, encoder=encoder)
    print(json.dumps(result, indent=2) if args.json else format_report(result))


if __name__ == "__main__":
    main()
