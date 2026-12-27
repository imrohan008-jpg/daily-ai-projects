"""Day 5: Search engine with TF-IDF and LSA "embeddings".
REAL data: 20 Newsgroups posts (public, built into scikit-learn).
Task: given a query post, find the 10 most similar posts in a search index.
A result is "relevant" if it is from the same newsgroup topic (our label).
We compare three retrievers by precision@10 on HELD-OUT queries:
  0. random      : baseline, picks any 10 docs
  1. word counts : cosine similarity on raw word counts (common words dominate)
  2. TF-IDF      : down-weights common words, up-weights rare informative ones
  3. LSA         : TF-IDF compressed with SVD into 100 dense dimensions
                   (an "embedding": similar meanings land near each other)
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

rng = np.random.default_rng(0)
cats = ["sci.med", "rec.autos", "comp.graphics", "talk.politics.guns", "sci.space"]
strip = ("headers", "footers", "quotes")      # remove email metadata (no cheating)
index_docs = fetch_20newsgroups(subset="train", categories=cats, remove=strip)
query_docs = fetch_20newsgroups(subset="test", categories=cats, remove=strip)
# Queries must be the unseen test posts; the index holds only train posts.
X_text, y_index = index_docs.data, index_docs.target
Q_text, y_query = query_docs.data[:500], query_docs.target[:500]
print("index size:", len(X_text), "queries:", len(Q_text))

def precision_at_k(sim, k=10):
    """sim: (queries x index) similarity matrix. Returns mean precision@k."""
    top = np.argsort(-sim, axis=1)[:, :k]            # indices of k best matches
    hits = (y_index[top] == y_query[:, None])        # True where topic matches
    return hits.mean()

def evaluate(vec, svd=None):
    """Fit on the index, embed index + queries, rank by cosine similarity."""
    A = vec.fit_transform(X_text)
    B = vec.transform(Q_text)
    if svd is not None:                               # compress to dense vectors
        A = svd.fit_transform(A)
        B = svd.transform(B)
    A, B = normalize(A), normalize(B)                 # unit length => dot = cosine
    sim = B @ A.T
    sim = sim.toarray() if hasattr(sim, "toarray") else sim
    return precision_at_k(sim)

results = {}
# Baseline 0: random similarity scores
results["Random"] = precision_at_k(rng.random((len(Q_text), len(X_text))))
results["Word counts"] = evaluate(CountVectorizer(stop_words=None, min_df=2))
results["TF-IDF"] = evaluate(TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2))
results["LSA (100-d)"] = evaluate(TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2),
                                  TruncatedSVD(100, random_state=0))
for name, p in results.items():
    print(f"{name:12s} precision@10 = {p:.3f}")

# Show one real query and its top results with the best retriever
vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2)
A = vec.fit_transform(X_text)
q = "My car makes a grinding noise when I brake, should I replace the rotors?"
s = (vec.transform([q]) @ A.T).toarray()[0]
print("\nQuery:", q)
for i in np.argsort(-s)[:3]:
    print(f"  [{index_docs.target_names[y_index[i]]}] score {s[i]:.2f}: "
          + " ".join(X_text[i].split())[:90])

plt.figure(figsize=(6, 4))
plt.bar(results.keys(), results.values(), color=["gray", "#d9a", "#5a9", "#37c"])
plt.ylabel("precision@10 (held-out queries)")
plt.title("Search quality, 20 Newsgroups (real text, 5 topics)")
plt.tight_layout(); plt.savefig("chart.png", dpi=120)
