import json
import numpy as np
import joblib
import re
import csv
from sentence_transformers import SentenceTransformer, CrossEncoder

print("Loading models...")

candidates = joblib.load("models/candidates.pkl")
behavior_scores = joblib.load("models/behavior_scores.pkl")
bm25 = joblib.load("models/bm25.pkl")

# ---------------------------------------------------
# TOKENIZER
# ---------------------------------------------------
def tokenize(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return text.split()


# ---------------------------------------------------
# BUILD CANDIDATE TEXT
# ---------------------------------------------------
def build_text(c):
    p = c.get("profile", {})
    parts = []

    # Profile
    parts.extend([
        (p.get("headline", "") + " ") * 3,
        (p.get("current_title", "") + " ") * 3,
        (p.get("summary", "") + " ") * 2,
        p.get("current_company", ""),
        p.get("current_industry", ""),
        p.get("location", "")
    ])

    # Career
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


# ---------------------------------------------------
# LOAD MODELS
# ---------------------------------------------------
model = SentenceTransformer("BAAI/bge-small-en-v1.5")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

jd = open("data/job_description.txt", "r", encoding="utf-8").read()

query_tokens = tokenize(jd)

print("BM25 scoring...")

bm25_scores = bm25.get_scores(query_tokens)

top_k = 3000
top_indices = np.argsort(bm25_scores)[::-1][:top_k]

texts = [build_text(candidates[i]) for i in top_indices]

print("Embedding scoring...")

doc_emb = model.encode(texts, normalize_embeddings=True)
query_emb = model.encode(jd, normalize_embeddings=True)

semantic_scores = np.dot(doc_emb, query_emb)

print("Reranking...")

pairs = [(jd, text) for text in texts]
cross_scores = np.array(reranker.predict(pairs))


# ---------------------------------------------------
# HELPERS
# ---------------------------------------------------
def norm(x):
    return (x - np.min(x)) / (np.max(x) - np.min(x) + 1e-9)


def experience_score(candidate):
    years = candidate.get("profile", {}).get("years_of_experience", 0)

    if 5 <= years <= 9:
        return 1.0
    elif 4 <= years < 5 or 9 < years <= 11:
        return 0.8
    elif 3 <= years < 4:
        return 0.6
    else:
        return 0.4


def location_score(candidate):
    location = candidate.get("profile", {}).get("location", "").lower()

    preferred = [
        "pune",
        "noida",
        "hyderabad",
        "mumbai",
        "delhi",
        "gurgaon",
        "gurugram",
        "ncr"
    ]

    return 1.0 if any(city in location for city in preferred) else 0.5


# ---------------------------------------------------
# NORMALIZE
# ---------------------------------------------------
semantic_scores = norm(semantic_scores)
bm25_scores = norm(bm25_scores[top_indices])
cross_scores = norm(cross_scores)
beh_scores = norm(np.array([behavior_scores[i] for i in top_indices]))

exp_scores = np.array([
    experience_score(candidates[i]) for i in top_indices
])

loc_scores = np.array([
    location_score(candidates[i]) for i in top_indices
])


# ---------------------------------------------------
# FINAL SCORE
# ---------------------------------------------------
final_scores = (
    0.30 * semantic_scores +
    0.20 * bm25_scores +
    0.20 * cross_scores +
    0.20 * beh_scores +
    0.05 * exp_scores +
    0.05 * loc_scores
)

final_ranking = sorted(
    zip(top_indices, final_scores),
    key=lambda x: x[1],
    reverse=True
)

print("\nTOP 20\n")

for idx, score in final_ranking[:20]:
    c = candidates[idx]
    print(c["candidate_id"], c["profile"]["headline"], round(float(score), 4))


# ---------------------------------------------------
# SAVE OUTPUT
# ---------------------------------------------------
print("\nSaving output...")

results = []

for rank, (idx, score) in enumerate(final_ranking[:100], start=1):

    c = candidates[idx]
    reasons = []

    # ----------------------------
    # Semantic Match
    # ----------------------------
    sem = semantic_scores[list(top_indices).index(idx)]

    if sem >= 0.85:
        reasons.append("Excellent semantic match with job description")
    elif sem >= 0.70:
        reasons.append("Strong semantic similarity")

    # ----------------------------
    # BM25 Match
    # ----------------------------
    bm = bm25_scores[list(top_indices).index(idx)]

    if bm >= 0.80:
        reasons.append("High keyword relevance")

    # ----------------------------
    # Cross Encoder
    # ----------------------------
    ce = cross_scores[list(top_indices).index(idx)]

    if ce >= 0.80:
        reasons.append("Contextually relevant profile")

    # ----------------------------
    # Experience
    # ----------------------------
    years = c.get("profile", {}).get("years_of_experience", 0)

    if years >= 5:
        reasons.append(f"{years} years of experience")

    # ----------------------------
    # Skills
    # ----------------------------
    skill_count = len(c.get("skills", []))

    if skill_count >= 10:
        reasons.append(f"{skill_count} listed technical skills")

    # ----------------------------
    # Behaviour
    # ----------------------------
    if behavior_scores[idx] > np.mean(behavior_scores):
        reasons.append("Strong recruiter engagement")

    # ----------------------------
    # Location
    # ----------------------------
    location = c.get("profile", {}).get("location", "")

    if location:
        reasons.append(f"Located in {location}")

    # ----------------------------
    # Default
    # ----------------------------
    if not reasons:
        reasons.append("Strong overall profile relevance")

    results.append({
        "candidate_id": c["candidate_id"],
        "rank": rank,
        "score": round(float(score), 6),
        "reasoning": "; ".join(reasons[:4])
    })

# Save JSON
with open("outputs/final_ranking.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

# Save CSV (submission file)
with open("outputs/submission.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)

    writer.writerow(["candidate_id", "rank", "score", "reasoning"])

    for row in results:
        writer.writerow([
            row["candidate_id"],
            row["rank"],
            row["score"],
            row["reasoning"]
        ])

print("Done.")
print("Saved:")
print("  outputs/final_ranking.json")
print("  outputs/submission.csv")