# Baseline results — 2026-11-13

Corpus: 34 firm-year samples from SEC EDGAR — 13 verified Chapter 11
cases (Item 1.03 8-K on file; sample document = last 10-K filed before
the event) and 21 controls matched on SIC industry and filing year,
deduplicated on (CIK, filing year).

| Model | LOOCV AUC | KS |
|---|---|---|
| Ratio logistic (Altman-style features, XBRL facts) | 0.681 | 0.476 |
| Negative-word lexicon (Loughran-McDonald style) | 0.535 | 0.176 |
| MD&A embeddings (MiniLM) + logistic | 0.659 | 0.330 |
| Fusion: ratios + embeddings | 0.582 | 0.476 |
| LLM zero-shot rating (fixed excerpts, GPT-4o-mini) | 0.593* | 0.359 |
| LLM zero-shot rating (RAG passages, GPT-4o-mini) | 0.581* | 0.234 |

*LLM legs are zero-shot (nothing is fitted on the sample), so their AUC
is computed directly from the issued 1-year PD estimates, not by LOOCV.
Run in December 2026 from the saved versioned prompts: 68 calls, total
cost about $0.04. Evidence quotes verified verbatim against the source
filings: 63 of 68, with the 5 failures flagged automatically.

## Honest reading of these numbers
- At n=34, NOTHING here is conclusive. Ratios and embeddings are in the
  same band (0.66–0.68); the lexicon is barely above chance; fusion is
  WORSE than ratios alone — textbook small-sample overfitting, and a
  useful reminder that "add more features" is not free.
- The sample is deliberately hard: controls come from the same
  industries and years, and a pre-bankruptcy 10-K is a late-stage
  document. Published studies with thousands of firms find text adds
  signal; whether it does here is exactly what the scale-up tests.
- The LLM legs land between the lexicon and the embeddings: a zero-shot
  LLM does not beat the ratio benchmark on this sample. Its PD estimates
  are coarse (many firms at exactly 0.25) and uncalibrated, which caps
  discrimination; its evidence discipline was stronger than its ranking.
- Case quality is high (every event is the firm's own Item 1.03
  disclosure); control quality is mixed (a few matches are tiny or
  unrelated firms that share an SIC code — see corpus_index.csv).

