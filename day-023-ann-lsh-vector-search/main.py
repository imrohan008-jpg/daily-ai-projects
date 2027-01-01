"""Day 23: Vector search at scale - approximate nearest neighbors with LSH (from scratch).

Real vector databases (FAISS, Pinecone, pgvector) do NOT compare a query to every vector.
They use an index that checks only a small candidate set. Here we build the simplest
one: Locality-Sensitive Hashing with random hyperplanes.

DATA: REAL 20 Newsgroups posts (sklearn), turned into 64-d embeddings with TF-IDF + SVD (LSA).
Metric: recall@10 = how many of the TRUE 10 nearest neighbors (brute force) we find.
Baseline: checking a random subset of the same size as LSH's candidates.
"""
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

rng = np.random.default_rng(0)

# ---- 1. Build embeddings -------------------------------------------------
data = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"))
texts = [t for t in data.data if len(t) > 200][:12000]
X = TfidfVectorizer(stop_words="english", min_df=3, max_features=30000).fit_transform(texts)
E = TruncatedSVD(64, random_state=0).fit_transform(X)
E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9   # unit length: dot product = cosine
N = len(E)
queries_idx = rng.choice(N, 200, replace=False)
print("vectors:", E.shape)

# ---- 2. Ground truth: exact brute-force top-10 (slow but perfect) ---------
K = 10
t0 = time.time()
truth = []
for q in queries_idx:
    sims = E @ E[q]
    sims[q] = -9                       # a doc is not its own neighbor
    truth.append(set(np.argpartition(-sims, K)[:K]))
brute_ms = (time.time() - t0) / len(queries_idx) * 1000

# ---- 3. LSH index ----------------------------------------------------------
class LSH:
    """n_tables hash tables; each hashes a vector to n_bits bits.
    Bit = which side of a random hyperplane the vector is on. Similar vectors
    (small angle) land on the same side for most planes -> same bucket."""
    def __init__(self, dim, n_bits, n_tables):
        self.planes = rng.standard_normal((n_tables, n_bits, dim))
        self.tables = [dict() for _ in range(n_tables)]
        self.pow2 = 1 << np.arange(n_bits)
    def _keys(self, V):                # V: (m, dim) -> (n_tables, m) integer bucket ids
        bits = (np.einsum("tbd,md->tmb", self.planes, V) > 0)
        return bits @ self.pow2
    def add(self, V):
        for t, keys in enumerate(self._keys(V)):
            for i, k in enumerate(keys):
                self.tables[t].setdefault(int(k), []).append(i)
    def candidates(self, v):
        keys = self._keys(v[None, :])[:, 0]
        cand = set()
        for t, k in enumerate(keys):
            cand.update(self.tables[t].get(int(k), []))
        return cand

def evaluate(n_bits, n_tables):
    idx = LSH(E.shape[1], n_bits, n_tables)
    idx.add(E)
    rec, frac, rec_rand = [], [], []
    t0 = time.time()
    for q, tr in zip(queries_idx, truth):
        cand = idx.candidates(E[q]); cand.discard(q)
        c = np.array(sorted(cand))
        if len(c) == 0:
            rec.append(0); frac.append(0); rec_rand.append(0); continue
        top = c[np.argsort(-(E[c] @ E[q]))[:K]]          # re-rank only the candidates
        rec.append(len(set(top) & tr) / K)
        frac.append(len(c) / N)
        # baseline: same number of candidates, picked at random
        rc = rng.choice(N, len(c), replace=False)
        rtop = rc[np.argsort(-(E[rc] @ E[q]))[:K]]
        rec_rand.append(len(set(rtop) & tr) / K)
    ms = (time.time() - t0) / len(queries_idx) * 1000
    return np.mean(rec), np.mean(frac), np.mean(rec_rand), ms

# ---- 4. Sweep settings: more tables = more recall but more candidates -----
results = []
for bits in (8, 12):
    for tables in (1, 4, 8, 16, 32):
        r, f, rr, ms = evaluate(bits, tables)
        results.append((bits, tables, r, f, rr, ms))
        print(f"bits={bits:2d} tables={tables:2d} recall@10={r:.3f} checked={f*100:5.1f}% "
              f"random-same-budget={rr:.3f} ms/query={ms:.2f}")
print(f"brute force: recall 1.000, checks 100%, {brute_ms:.2f} ms/query")

# ---- 5. Chart: recall vs fraction of the data checked ----------------------
plt.figure(figsize=(7, 4.5))
for bits, mark in ((8, "o"), (12, "s")):
    rs = [x for x in results if x[0] == bits]
    plt.plot([x[3] * 100 for x in rs], [x[2] for x in rs], marker=mark, label=f"LSH {bits} bits")
    for x in rs:
        plt.annotate(f"{x[1]}t", (x[3] * 100, x[2]), fontsize=7)
fr = np.linspace(0.01, 1, 50)
plt.plot(fr * 100, fr, "k--", label="random subset (baseline)")
plt.xlabel("% of vectors checked per query"); plt.ylabel("recall@10 vs exact search")
plt.title("LSH vector search on REAL 20 Newsgroups embeddings"); plt.legend(); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig("chart.png", dpi=130)
