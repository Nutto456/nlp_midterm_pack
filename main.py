import os, re, string, sys, argparse
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------
# CLI args
# ----------------------------
ap = argparse.ArgumentParser(description="NLP Midterm Script: read .txt -> regex -> preprocess -> TF-IDF -> similarity -> bar chart")
ap.add_argument("--data_dir", default="midterm_data", help="Folder containing .txt files")
ap.add_argument("--use_stopwords", action="store_true", help="Use NLTK English stopwords + lemmatization (needs NLTK data)")
ap.add_argument("--anchor", type=int, default=0, help="Index of document to compare against for bar chart")
args = ap.parse_args()

DATA_DIR = args.data_dir

# ----------------------------
# 1) Load .txt files
# ----------------------------
files = [f for f in os.listdir(DATA_DIR) if f.lower().endswith(".txt")]
if not files:
    print(f"⚠️ No .txt files found in folder: {DATA_DIR}")
    sys.exit(0)

def read_text(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

names, docs = [], []
for fn in sorted(files):
    names.append(fn)
    docs.append(read_text(os.path.join(DATA_DIR, fn)))

# ----------------------------
# 2) Regex extraction
# ----------------------------
EMAIL_RE = r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
PHONE_RE = r"(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{2,4}\)?[-.\s]?)?\d{3,4}[-.\s]?\d{4}"
DATE_RE  = r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2})\b"
NUM_RE   = r"\b\d+\b"
URL_RE   = r"https?://[^\s]+"

regex_rows = []
for name, text in zip(names, docs):
    emails = re.findall(EMAIL_RE, text)
    phones = re.findall(PHONE_RE, text)
    dates  = re.findall(DATE_RE,  text)
    nums   = re.findall(NUM_RE,   text)
    urls   = re.findall(URL_RE,   text)
    regex_rows.append({
        "file": name,
        "n_emails": len(emails),
        "n_phones": len(phones),
        "n_dates": len(dates),
        "n_numbers": len(nums),
        "n_urls": len(urls),
        "emails_sample": emails[:3],
        "phones_sample": phones[:3],
        "dates_sample": dates[:3],
        "urls_sample": urls[:3],
    })
regex_df = pd.DataFrame(regex_rows)
print("\n[Regex Summary]")
print(regex_df.to_string(index=False))

# ----------------------------
# 3) Preprocess
# ----------------------------
PUNCT_TABLE = str.maketrans("", "", string.punctuation)

def quick_clean(s: str) -> str:
    s = s.lower()
    s = s.translate(PUNCT_TABLE)
    s = re.sub(r"\d+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

clean_docs = [quick_clean(t) for t in docs]

# Optional: English stopwords + lemmatization (if enabled)
if args.use_stopwords:
    try:
        import nltk
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer
        SW = set(stopwords.words("english"))
        lem = WordNetLemmatizer()

        def better_clean(s: str) -> str:
            s = quick_clean(s)
            tokens = [w for w in s.split() if w.isalpha() and w not in SW]
            tokens = [lem.lemmatize(w) for w in tokens]
            return " ".join(tokens)

        clean_docs = [better_clean(t) for t in docs]
    except Exception as e:
        print("⚠️ Failed to use stopwords/lemmatization. Falling back to quick_clean(). Error:", e)

# ----------------------------
# 4) TF-IDF + Cosine Similarity
# ----------------------------
# For mixed TH/EN content, default word analyzer works okay for exam.
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(clean_docs)
cos_sim = cosine_similarity(X)
sim_df = pd.DataFrame(cos_sim, index=names, columns=names)
print("\n[Cosine Similarity Matrix]")
print(sim_df.round(3).to_string())

# ----------------------------
# 5) Top keywords + Bar chart
# ----------------------------
terms = np.array(vectorizer.get_feature_names_out())

def top_k_terms_for_doc(rowvec, k=10):
    row = rowvec.toarray().ravel()
    idx = row.argsort()[::-1][:k]
    return list(zip(terms[idx], np.round(row[idx], 4)))

print("\n[Top Keywords per Document]")
for i, name in enumerate(names):
    print(f"- {name}: {top_k_terms_for_doc(X[i], k=8)}")

# Save a bar chart comparing 'anchor' doc to others
base = max(0, min(args.anchor, len(names)-1))
scores = cos_sim[base]
plt.figure(figsize=(8,4))
plt.bar(range(len(names)), scores, tick_label=[n[:18] for n in names])
plt.title(f"Cosine similarity vs {names[base]}")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
os.makedirs("outputs", exist_ok=True)
fig_path = os.path.join("outputs", f"similarity_vs_{base}.png")
plt.savefig(fig_path, dpi=150)
print(f"\n[Saved] Bar chart -> {fig_path}")