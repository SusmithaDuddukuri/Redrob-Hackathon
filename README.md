# 🚀 Redrob Hackathon - AI Candidate Ranking System

## 📌 Project Overview
This project is an AI-powered hybrid ranking system for candidate-job matching. It combines BM25 retrieval, transformer embeddings, cross-encoder reranking, and behavioral scoring to produce a highly accurate ranked list of candidates for a given job description.

The system is designed for large-scale hiring relevance ranking and outputs the final submission in **XLSX format**.

---

## 🧠 Approach

The ranking pipeline uses multiple signals:

- BM25 → keyword-based retrieval
- Sentence Transformers (BGE) → semantic similarity scoring
- Cross Encoder → deep reranking of JD-candidate pairs
- Behavioral Score → recruiter engagement + activity signals
- Experience Score → optimal experience preference
- Location Score → preferred hiring location boost

Final score = weighted combination of all signals.

---

## ⚙️ Key Features

- Hybrid Retrieval (BM25 + Semantic + Cross Encoder)
- Behavioral Signal Scoring (engagement, activity, recruiter signals)
- Experience-aware ranking boost
- Location-aware ranking boost
- Transformer embeddings (BAAI/bge-small-en-v1.5)
- Cross-encoder reranking (ms-marco-MiniLM-L-6-v2)
- Explainable ranking with reasoning field
- XLSX-ready final submission output

---

## 📂 Project Structure

Redrob-Hackathon/
│
├── project/
│   ├── src/
│   │   ├── bm25_retrieval.py
│   │   ├── score_candidates.py
│   │   ├── search_hybrid.py   # MAIN PIPELINE
│   │   ├── validate_submission.py
│   │   ├── submission_xlsx.py
│   │
│   ├── data/
│   │   ├── job_description.txt
│   │   ├── candidates.jsonl
│   │
│   ├── models/
│   │   ├── bm25.pkl
│   │   ├── candidates.pkl
│   │   ├── behavior_scores.pkl
│   │
│   ├── outputs/
│   │   ├── submission.csv
│   │   ├── submission.xlsx   (FINAL SUBMISSION)
│
│   ├── requirements.txt
│   ├── README.md
│   ├── .gitignore

---

## ⚙️ Installation & Setup

```bash
git clone https://github.com/SusmithaDuddukuri/Redrob-Hackathon
cd Redrob-Hackathon/project
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

---

## ▶️ How to Run

Run the pipeline in the following order:

python src/bm25_retrieval.py
python src/score_candidates.py
python src/search_hybrid.py
python src/validate_submission.py
python src/submission_xlsx.py

---

## 📊 Output Format

The final submission file is:
outputs/submission.xlsx

CSV is intermediate, XLSX is final submission file

It contains:

candidate_id | rank | score | reasoning

Example:
CAND_001234 | 1 | 0.9123 | Strong semantic match, high experience fit, relevant skills

---

## 🧠 Reasoning Field Explanation

Each candidate includes a reasoning field based on:

- Semantic similarity with job description
- Keyword overlap from BM25
- Experience level match
- Technical skill richness
- Behavioral engagement signals
- Location preference match

---

## 📌 Summary
This system combines classical retrieval methods with modern transformer-based ranking models to generate accurate and explainable candidate-job matching results.