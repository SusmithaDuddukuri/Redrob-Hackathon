import pandas as pd

# Load your validated CSV
df = pd.read_csv("outputs/submission.csv")

# Ensure correct column order
df = df[["candidate_id", "rank", "score", "reasoning"]]

# Save as XLSX (FINAL SUBMISSION FILE)
df.to_excel("outputs/submission.xlsx", index=False)

print("XLSX file created successfully!")