"""Day 13: A tiny tool-using AI agent with a LEARNED tool router.
DATA: SYNTHETIC questions generated from templates (not real user data).

Idea: an agent = (1) a router that decides WHICH tool to call,
(2) tools that do the work, (3) a loop that runs the tool and answers.
Here the router is a TF-IDF + logistic regression classifier we train.
Tools: calculator (math), lookup (a small fact table), none (chit-chat).
Baseline: always pick the most common tool.
"""
import random, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

random.seed(0); np.random.seed(0)

# ---- 1. Tools --------------------------------------------------------
FACTS = {"acme": {"price": 40, "stock": 120, "rating": 4.5},
         "zeno": {"price": 95, "stock": 15, "rating": 3.9},
         "orbit": {"price": 60, "stock": 0, "rating": 4.8}}

def calculator(q):
    # Pull the numbers out of the question and apply the operation word.
    nums = [float(x) for x in re.findall(r"\d+\.?\d*", q)]
    a, b = nums[0], nums[1]
    if "plus" in q or "add" in q or "sum" in q: return a + b
    if "times" in q or "multiply" in q or "product" in q: return a * b
    if "minus" in q or "subtract" in q or "difference" in q: return a - b
    return a / b                                   # "divided by"

def lookup(q):
    item = next(i for i in FACTS if i in q)
    field = next(f for f in ["price", "stock", "rating"] if f in q)
    return FACTS[item][field]

def chat(q): return "Happy to help!"

TOOLS = {"calculator": calculator, "lookup": lookup, "none": chat}

# ---- 2. Synthetic training questions with correct tool labels --------
def make_question():
    kind = random.choice(["calculator", "lookup", "none"])
    if kind == "calculator":
        a, b = random.randint(2, 99), random.randint(2, 99)
        op = random.choice(["plus", "times", "minus", "divided by"])
        t = random.choice(["What is {a} {op} {b}?", "Can you work out {a} {op} {b} for me?",
                           "quick one: {a} {op} {b}", "please compute {a} {op} {b}"])
        return t.format(a=a, b=b, op=op), kind
    if kind == "lookup":
        i, f = random.choice(list(FACTS)), random.choice(["price", "stock", "rating"])
        t = random.choice(["What is the {f} of {i}?", "tell me {i} {f}",
                           "How much {f} does {i} have?", "I need the {f} for {i}, please"])
        return t.format(i=i, f=f), kind
    t = random.choice(["Hello there!", "thanks, that was great", "Good morning",
                       "Can you help me?", "who are you?", "have a nice day", "ok cool"])
    return t, kind

data = [make_question() for _ in range(1500)]
X = [q for q, _ in data]; y = np.array([k for _, k in data])
Xtr, Xte, ytr, yte = X[:1000], X[1000:], y[:1000], y[1000:]  # held-out test

# ---- 3. Train the router --------------------------------------------
vec = TfidfVectorizer(ngram_range=(1, 2))
router = LogisticRegression(max_iter=1000).fit(vec.fit_transform(Xtr), ytr)
pred = router.predict(vec.transform(Xte))

# Baseline: always choose the most common training tool.
common = max(set(ytr), key=list(ytr).count)
base_acc = np.mean(yte == common)
print(f"baseline (always '{common}') router accuracy: {base_acc:.3f}")
print(f"learned router accuracy on held-out:         {np.mean(pred == yte):.3f}")

# ---- 4. The agent loop: route -> call tool -> answer ----------------
def agent(q):
    tool = router.predict(vec.transform([q]))[0]
    tool = str(tool)
    return tool, TOOLS[tool](q)

# End-to-end score: the answer must equal the TRUE tool's answer.
def true_answer(q, kind): return TOOLS[kind](q)
ok = 0
for q, kind in zip(Xte, yte):
    tool, ans = agent(q)
    try: ok += (ans == true_answer(q, kind))
    except Exception: pass
print(f"end-to-end correct answers: {ok/len(Xte):.3f}")

# Baseline agent that always uses the common tool and errors when unfit.
ok_b = 0
for q, kind in zip(Xte, yte):
    try: ok_b += (TOOLS[common](q) == true_answer(q, kind))
    except Exception: pass
print(f"baseline end-to-end:        {ok_b/len(Xte):.3f}")

# Try it live (also unseen phrasings):
for q in ["What is 12 times 7?", "price of zeno", "hello!", "7 divided by 4"]:
    print(q, "->", agent(q))

# Errors, if any, tell you what to fix next:
for q, p, t in zip(Xte, pred, yte):
    if p != t: print("MISS:", q, "| predicted", p, "| true", t)

# ---- 5. Chart: router + end-to-end accuracy vs baseline ---------------
router_acc = np.mean(pred == yte)
fig, ax = plt.subplots(figsize=(7, 4))
labels = ["Router accuracy", "End-to-end correct answers"]
xs = np.arange(2)
ax.bar(xs - 0.2, [base_acc, ok_b / len(Xte)], 0.4, label=f"Baseline (always '{common}')", color="#bbbbbb")
ax.bar(xs + 0.2, [router_acc, ok / len(Xte)], 0.4, label="Learned router (TF-IDF + LogReg)", color="#4c72b0")
ax.set_xticks(xs); ax.set_xticklabels(labels); ax.set_ylim(0, 1.3); ax.set_ylabel("Share of held-out questions")
ax.set_title("Tool-routing agent on 500 held-out SYNTHETIC questions")
ax.legend(loc="upper center", ncol=2, fontsize=8); plt.tight_layout(); plt.savefig("chart.png", dpi=110)
print("Saved chart.png")
