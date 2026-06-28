import joblib

print("Loading candidates...")

candidates = joblib.load("models/candidates.pkl")


def score_behavior(c):
    s = c.get("redrob_signals", {})

    score = 0.0

    # Availability
    if s.get("open_to_work_flag"):
        score += 10

    # Recruiter engagement
    score += 20 * s.get("recruiter_response_rate", 0)
    score += 12 * s.get("interview_completion_rate", 0)

    oar = s.get("offer_acceptance_rate", -1)
    if oar != -1:
        score += 10 * oar

    # GitHub activity
    score += s.get("github_activity_score", 0) / 10

    # Profile quality
    score += s.get("profile_completeness_score", 0) / 10

    # Recruiter interest
    score += min(5, s.get("saved_by_recruiters_30d", 0))
    score += min(5, s.get("profile_views_received_30d", 0) / 20)
    score += min(5, s.get("search_appearance_30d", 0) / 100)

    # Community reputation
    score += min(5, s.get("endorsements_received", 0) / 20)
    score += min(5, s.get("connection_count", 0) / 200)

    # Faster notice period
    notice = s.get("notice_period_days", 90)

    if notice <= 30:
        score += 5
    elif notice <= 60:
        score += 3

    # Relocation willingness
    if s.get("willing_to_relocate"):
        score += 3

    # Verified profile
    if s.get("verified_email"):
        score += 2

    if s.get("verified_phone"):
        score += 2

    if s.get("linkedin_connected"):
        score += 2
    
    return score


print("Scoring behavior...")

scores = [score_behavior(c) for c in candidates]

joblib.dump(scores, "models/behavior_scores.pkl")

print("Saved behavior scores")