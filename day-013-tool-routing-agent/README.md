# Day 013 — Tool-Using Agent with a Learned Router

> **All data in this project is SYNTHETIC.** The questions are generated from templates in `main.py`. Real user phrasing is messier, so real-world accuracy would be lower.

## What it does
I built a tiny "agent": a router reads a question and decides which tool to call (calculator, a product fact lookup, or plain chat), the tool runs, and the agent returns the answer.

## Data
1,500 synthetic questions (math, product lookups for price/stock/rating, and small talk), each labeled with the correct tool. 1,000 for training, 500 held out.

## Approach
- Router: TF-IDF (words and word pairs) + logistic regression
- Tools: a calculator that parses numbers and the operation word, a lookup table of product facts, and a chat reply
- Baseline: always call the most common tool
- Metrics: router accuracy and end-to-end correct answers

## Results (500 held-out questions)
| Approach | Router accuracy | End-to-end correct |
|---|---|---|
| Baseline: always "none" | 0.306 | 0.306 |
| **Learned router** | **1.000** | **1.000** |

It also handled a few phrasings it wasn't trained on ("price of zeno" → lookup → 95; "7 divided by 4" → calculator → 1.75). The perfect score mostly reflects how regular the templates are, not real-world robustness.

![chart](chart.png)

## What I learned
- An "agent" is a router + tools + a loop; the routing decision is just a classification problem.
- End-to-end accuracy (is the final answer right?) is the metric that matters, not just the routing step.
- A perfect score on template data is a warning sign: the next step would be testing on real, messy questions.

## Where this is used in industry
Customer-support bots, voice products like Siri and Alexa, and enterprise chat tools route each request to the right system (search, database, calculator, booking) before answering.

## How to run
```bash
pip install numpy matplotlib scikit-learn
python main.py      # prints metrics and sample answers, writes chart.png
```
