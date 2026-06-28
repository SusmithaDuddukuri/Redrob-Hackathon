import json
import joblib
from rank_bm25 import BM25Okapi
from tqdm import tqdm
import re

print("Loading candidates...")

candidates = []
with open("data/candidates.jsonl", "r", encoding="utf-8") as f:
    for line in tqdm(f):
        candidates.append(json.loads(line))

print("Loaded:", len(candidates))


def tokenize(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return text.split()


def build_text(c):
    p = c.get("profile", {})
    parts = []

    # Profile (high importance)
    parts.extend([
        (p.get("headline", "") + " ") * 3,
        (p.get("current_title", "") + " ") * 3,
        (p.get("summary", "") + " ") * 2,
        p.get("current_company", ""),
        p.get("current_industry", ""),
        p.get("location", ""),
    ])

    # Career History
    for job in c.get("career_history", []):
        parts.extend([
            (job.get("title", "") + " ") * 2,
            job.get("company", ""),
            job.get("industry", ""),
            job.get("description", "")
        ])

    # Skills
    for skill in c.get("skills", []):
        parts.extend([
            skill.get("name", ""),
            skill.get("proficiency", "")
        ])

    # Education
    for edu in c.get("education", []):
        parts.extend([
            edu.get("degree", ""),
            edu.get("field_of_study", ""),
            edu.get("institution", "")
        ])

    # Certifications
    for cert in c.get("certifications", []):
        if isinstance(cert, dict):
            parts.append(cert.get("name", ""))
        else:
            parts.append(str(cert))

    # Languages
    for lang in c.get("languages", []):
        parts.extend([
            lang.get("language", ""),
            lang.get("proficiency", "")
        ])

    return " ".join(parts).lower()

print("Building BM25 corpus...")

corpus = [tokenize(build_text(c)) for c in tqdm(candidates)]
bm25 = BM25Okapi(corpus)

joblib.dump(bm25, "models/bm25.pkl")
joblib.dump(candidates, "models/candidates.pkl")

print("BM25 saved")