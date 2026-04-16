# Experiment Results

## Dataset

- Dataset: MINDsmall
- Train behaviors: 156,965
- Dev behaviors: 73,152
- Train news: 51,282
- Dev news: 42,416
- Evaluation task: impression-level reranking on MINDsmall dev
- Metrics: AUC, MRR, nDCG@5, nDCG@10

## Baseline Results

| Model | Impressions | AUC | MRR | nDCG@5 | nDCG@10 | Time(s) | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Random | 73,152 | 0.5019 | 0.2463 | 0.2241 | 0.2868 | 16.97 | Deterministic random baseline |
| Popularity | 73,152 | 0.5365 | 0.2634 | 0.2415 | 0.3040 | 13.56 | Smoothed item CTR from train impressions |
| CategoryPreference | 73,152 | 0.5542 | 0.2697 | 0.2543 | 0.3151 | 16.15 | User historical category preference |
| BM25 | 73,152 | 0.5494 | 0.2899 | 0.2669 | 0.3283 | 167.72 | Recent 10 clicked news, title + abstract |
| EmbeddingMean | 73,152 | 0.6385 | 0.3538 | 0.3356 | 0.3961 | 995.86 | Mean pooling over recent 10 clicked news embeddings |
| RecencyWeightedMean | 73,152 | 0.6343 | 0.3505 | 0.3319 | 0.3927 | 1270.89 | Exponential recency weighting, alpha = 0.85 |
| HistoryMaxSim | 73,152 | 0.6312 | 0.3441 | 0.3261 | 0.3877 | 9234.15 | Max similarity between candidate and recent history item embeddings |
| RecencyWeightedMaxSim | 73,152 | 0.6111 | 0.3286 | 0.3095 | 0.3711 | 11201.91 | Recency-weighted max similarity, alpha = 0.85 |

## Observations

1. EmbeddingMean is currently the strongest non-LLM baseline across all ranking metrics.
2. OpenAI item embeddings significantly outperform BM25, suggesting that semantic matching captures more useful news relevance than lexical matching alone.
3. Naive recency weighting does not improve performance in this setup. It may over-emphasize recent but noisy or one-off clicks.
4. MaxSim-style multi-interest matching is slower and weaker than mean pooling. It can amplify accidental high similarity with a single noisy historical click.
5. RecencyWeightedMaxSim performs worst among embedding variants, suggesting that combining single-item max matching with recency weighting may compound noise.

## Implication For LLM Profile Experiments

The next LLM profile experiment should not simply make recent clicks more important or take the strongest match to any single historical click. Instead, the LLM should be used to:

- identify stable recurring interests;
- identify short-term emerging interests;
- mark one-off or noisy clicks;
- assign interest weights based on semantic consistency and recency;
- generate a human-readable, structured user profile before embedding-based matching.

This motivates the next stage:

```text
user clicked news text
-> LLM structured profile
-> profile embedding / interest embeddings
-> cosine similarity with cached item embeddings
-> impression-level evaluation
```

## Planned Online Update Simulation

This is recorded as a future experiment, not implemented yet.

```text
For each user, process impressions in chronological order:
  1. rank candidates using current user embedding
  2. evaluate ranking with clicked labels
  3. update user embedding only after evaluation using clicked items
  4. use the updated state for the next impression
```

Candidate update rules:

- OnlineEMA:
  `u_t = normalize(decay * u_{t-1} + (1 - decay) * clicked_vector)`
- OnlineRecentBuffer:
  maintain a fixed-size recent clicked item buffer and recompute user embedding from it
- Future hybrid:
  trigger LLM profile refresh when drift is high or after every K new clicks

Important constraint:

```text
predict t -> evaluate t -> update with clicks from t
```

This avoids leaking current impression labels into current ranking.
