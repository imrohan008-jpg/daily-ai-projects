# Day 016 — N-gram Language Model with Autocomplete

> **REAL data:** the public 20 Newsgroups dataset (sci.space, rec.autos, sci.med), downloaded automatically by scikit-learn. Not synthetic.

## What it does
I built a language model that assigns a probability to the next word given the previous words, and used it for top-3 next-word autocomplete. Large language models do the same job with a neural network instead of counts.

## Data
Posts from 3 newsgroups with headers, footers, and quotes removed; posts under 30 words dropped. 80% of posts for training, 20% held out. Words seen fewer than 3 times become `<unk>`.

## Approach
- Uniform (random) baseline, unigram (ignores context), bigram (previous word), trigram (previous two words)
- Add-k smoothing so unseen words never get zero probability
- Trigram uses interpolation: a weighted mix of trigram, bigram, and unigram so rare contexts fall back to simpler models
- Metrics: perplexity on held-out text (lower = less surprised) and top-3 next-word accuracy (first 4,000 held-out positions, 2,000 most common words as candidates)

## Results (held-out posts)
| Model | Perplexity | Top-3 next-word accuracy |
|---|---|---|
| Uniform (random) | 9,467.0 | 0.166* |
| Unigram (baseline) | 502.6 | 0.166 |
| Bigram | 477.2 | 0.273 |
| **Trigram (interpolated)** | **299.0** | **0.281** |

*The uniform model ties every candidate, so its top 3 fall back to the most common words and match the unigram's accuracy.

Using two words of context cut perplexity 41% vs the unigram baseline and raised autocomplete hits from 16.6% to 28.1%.

![chart](chart.png)

## What I learned
- Perplexity is the standard way to score a language model; it's just the exponential of average surprise.
- Context helps a lot, but counts run out fast: most three-word sequences are never seen, which is why smoothing and backoff matter.
- That data-sparsity problem is exactly why modern models switched to neural networks that generalize across similar words.
- I sped up the scorer ~6× by caching each context's total count instead of re-summing it every call.

## Where this is used in industry
Phone keyboard suggestions, search-box autocomplete, speech recognition, and spell-checkers; perplexity is still how large language models are evaluated.

## How to run
```bash
pip install numpy matplotlib scikit-learn
python main.py      # downloads 20 Newsgroups on first run (~20 s run), writes chart.png
```
