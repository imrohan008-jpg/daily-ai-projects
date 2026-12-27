"""Day 16: a tiny language model (n-gram) with next-word autocomplete.

REAL data: 20 Newsgroups posts (sklearn downloads them; free).
Concept: a language model assigns a probability to the next word given the
previous words. Big LLMs do the same job with a transformer instead of counts.
We measure it with PERPLEXITY (lower = less 'surprised') and with top-3
next-word accuracy (is the true word in our 3 suggestions?).
Baselines: unigram (ignores context) vs bigram vs trigram with backoff.
"""
import re, math
from collections import Counter, defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_20newsgroups

rng = np.random.RandomState(0)

# 1. Load text, keep a few topics, strip headers/quotes so we model body text.
data = fetch_20newsgroups(subset="all", categories=["sci.space", "rec.autos", "sci.med"],
                          remove=("headers", "footers", "quotes"))
docs = [d for d in data.data if len(d.split()) > 30]
order = rng.permutation(len(docs))
split = int(0.8 * len(docs))
train_docs = [docs[i] for i in order[:split]]
test_docs = [docs[i] for i in order[split:]]          # held-out posts

def sentences(doc_list):
    """Lowercase, split into sentences, tokenize into words."""
    out = []
    for d in doc_list:
        for s in re.split(r"[.!?\n]+", d.lower()):
            w = re.findall(r"[a-z']+", s)
            if len(w) >= 3:
                out.append(["<s>", "<s>"] + w + ["</s>"])
    return out

train, test = sentences(train_docs), sentences(test_docs)

# 2. Vocabulary: words seen >=3 times in training; everything else is <unk>.
counts = Counter(w for s in train for w in s)
vocab = {w for w, c in counts.items() if c >= 3} | {"<unk>"}
def clean(s): return [w if w in vocab else "<unk>" for w in s]
train, test = [clean(s) for s in train], [clean(s) for s in test]
V = len(vocab)

# 3. Count unigrams, bigrams, trigrams.
uni, bi, tri = Counter(), defaultdict(Counter), defaultdict(Counter)
for s in train:
    for i in range(2, len(s)):
        uni[s[i]] += 1
        bi[s[i-1]][s[i]] += 1
        tri[(s[i-2], s[i-1])][s[i]] += 1
N = sum(uni.values())
bi_tot = {k: sum(c.values()) for k, c in bi.items()}    # cache context totals (speed)
tri_tot = {k: sum(c.values()) for k, c in tri.items()}

# 4. Probability models. Add-k smoothing avoids zero probability for unseen words.
def p_uni(w): return (uni[w] + 1) / (N + V)
def p_bi(prev, w, k=0.05):
    c = bi.get(prev, {}); return (c.get(w, 0) + k) / (bi_tot.get(prev, 0) + k * V)
def p_tri(p2, p1, w, lam=(0.1, 0.3, 0.6)):
    # Interpolation: mix all three so rare contexts fall back on simpler models.
    c = tri.get((p2, p1)); t = c.get(w, 0) / tri_tot[(p2, p1)] if c else 0.0
    return lam[0] * p_uni(w) + lam[1] * p_bi(p1, w) + lam[2] * (t if c else p_bi(p1, w))

models = {
    "uniform (random)": lambda a, b, w: 1.0 / V,
    "unigram": lambda a, b, w: p_uni(w),
    "bigram": lambda a, b, w: p_bi(b, w),
    "trigram (interp.)": p_tri,
}

def perplexity(f):
    """exp(average negative log-prob per word) on held-out sentences."""
    nll, n = 0.0, 0
    for s in test:
        for i in range(2, len(s)):
            nll -= math.log(f(s[i-2], s[i-1], s[i])); n += 1
    return math.exp(nll / n)

# 5. Autocomplete: top-3 suggestions for the next word, checked on held-out text.
cands = [w for w, _ in uni.most_common(2000)]        # candidate words (speed)
def top3_acc(f, limit=4000):
    hit = n = 0
    for s in test:
        for i in range(2, len(s)):
            if n >= limit: break
            if s[i] in ("<unk>",): continue
            best = sorted(cands, key=lambda w: -f(s[i-2], s[i-1], w))[:3]
            hit += s[i] in best; n += 1
    return hit / n

names = list(models)
ppl = [perplexity(models[m]) for m in names]
acc = [top3_acc(models[m]) for m in names]
for m, p, a in zip(names, ppl, acc):
    print(f"{m:20s} perplexity {p:9.1f}   top-3 next-word acc {a:.3f}")

# 6. Generate a sentence with the trigram model (sampling) just to see it.
def generate(seed_words=("<s>", "<s>"), n=12):
    out = list(seed_words)
    for _ in range(n):
        c = tri.get((out[-2], out[-1])) or bi[out[-1]]
        if not c: break
        w = rng.choice(list(c), p=np.array(list(c.values())) / sum(c.values()))
        if w == "</s>": break
        out.append(w)
    return " ".join(out[2:])
print("sample:", generate())

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].bar(names, ppl, color="#4c72b0"); ax[0].set_yscale("log")
ax[0].set_title("Held-out perplexity (lower better)"); ax[0].tick_params(axis="x", rotation=20)
ax[1].bar(names, acc, color="#55a868"); ax[1].set_title("Top-3 next-word accuracy (held-out)")
ax[1].tick_params(axis="x", rotation=20)
plt.suptitle("N-gram language model on real newsgroup text"); plt.tight_layout()
plt.savefig("chart.png", dpi=110)
