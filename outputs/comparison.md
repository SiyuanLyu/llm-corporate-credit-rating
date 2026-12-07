# Head-to-head comparison (leave-one-out CV, same firms)

Firms: 34 (13 bankruptcy cases, 21 matched controls). LLM leg: ran on 34 samples; evidence quotes verified against source: 63/68.

| Model | AUC | KS |
|---|---|---|
| Ratio logistic (financials only) | 0.681 | 0.476 |
| Negative-word lexicon (text, simple) | 0.535 | 0.176 |
| MD&A embeddings (text, ML) | 0.659 | 0.330 |
| LLM zero-shot rating (10-K reader) | 0.593 | 0.359 |
| LLM zero-shot rating (RAG passages) | 0.581 | 0.234 |
| Fusion: ratios + embeddings | 0.582 | 0.476 |

Research question: does text beat / add to ratios on this sample?
Read the fusion row against the ratio row - and remember the
sample is small, so treat any gap < ~0.05 AUC as suggestive,
not conclusive. Expanding the corpus is Step 0's --scale TODO.
