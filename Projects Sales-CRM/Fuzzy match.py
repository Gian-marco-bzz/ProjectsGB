import pandas as pd
from rapidfuzz import process, fuzz
import re

file_path = r"C:\Users\GBazzani\Downloads\Account Name Matching AOP vs CIME.xlsx"

df_cime = pd.read_excel(file_path, sheet_name="Cime")
df_aop = pd.read_excel(file_path, sheet_name="AOP")

# ----------------------------
# STEP 1: Define stopwords (KEY FIX)
# ----------------------------
STOPWORDS = {
    "ltd", "limited", "inc", "corp", "corporation", "group",
    "company", "co", "industries", "industry", "solutions",
    "services", "sa", "spa", "gmbh", "srl", "plc",
    "Refrigerations", "Foods","Filters","Metal","Engineering",
    "Chemicals","Automotive","Mining","Pharmaceuticals",
    "Textiles","Food","India"
}

# Normalize stopwords once
STOPWORDS = {w.lower() for w in STOPWORDS}

# ----------------------------
# STEP 2: Clean + remove noise words
# ----------------------------

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z0-9 ]', ' ', text)  # replace with space instead of removing

    words = text.split()
    words = [w for w in words if w not in STOPWORDS]

    return " ".join(words)


df_cime["clean_name"] = df_cime.iloc[:, 0].apply(clean_text)
df_aop["clean_name"] = df_aop.iloc[:, 0].apply(clean_text)

# ----------------------------
# STEP 3: Matching function (more strict)
# ----------------------------
def get_best_match(name, df_aop, threshold=85):   # increased threshold
    choices = df_aop["clean_name"].tolist()

    match = process.extractOne(name, choices, scorer=fuzz.token_set_ratio)

    if match:
        best_clean, score, index = match

        if score >= threshold:
            return df_aop.iloc[index, 0]   # always original AOP value

    return None

# ----------------------------
# STEP 4: Apply matching
# ----------------------------
df_cime["Matched AOP Name"] = df_cime["clean_name"].apply(
    lambda x: get_best_match(x, df_aop)
)

# ----------------------------
# STEP 5: Save
# ----------------------------
with pd.ExcelWriter(file_path, engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
    df_cime.drop(columns=["clean_name"]).to_excel(writer, sheet_name="Cime", index=False)
    df_aop.drop(columns=["clean_name"]).to_excel(writer, sheet_name="AOP", index=False)

print("✅ Matching completed with improved precision.")
