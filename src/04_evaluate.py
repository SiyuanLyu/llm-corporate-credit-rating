"""
Step 4 - Head-to-head evaluation and the fusion question
========================================================
Merges the legs' out-of-sample (LOOCV) predictions and answers the
project's single research question: does TEXT add signal BEYOND the
financial ratios?

- comparison table (ratios / lexicon / embeddings / LLM if run / fusion)
- fusion: logistic regression on [ratio score, text score] - if the text
  coefficient is positive and fusion AUC > ratio AUC, text has
  incremental value on this sample (small-n caveats apply).

Outputs: outputs/comparison.md
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def ks_statistic(y, p):
    order = np.argsort(p)[::-1]
    ys = np.asarray(y)[order]
    return float(np.max(np.abs(np.cumsum(ys) / ys.sum()
                               - np.cumsum(1 - ys) / (1 - ys).sum())))


def main() -> None:
    ratio = pd.read_csv(OUT / "ratio_predictions.csv")[["sample_id", "cik", "label", "pred_ratio"]]
    text = pd.read_csv(OUT / "text_predictions.csv")[["sample_id", "pred_text", "pred_lexicon"]]
    df = ratio.merge(text, on="sample_id", how="inner")
    assert len(df) == len(ratio) == len(text), "sample_id merge mismatch"
    y = df["label"].to_numpy()

    rows = []
    for name, col in [("Ratio logistic (financials only)", "pred_ratio"),
                      ("Negative-word lexicon (text, simple)", "pred_lexicon"),
                      ("MD&A embeddings (text, ML)", "pred_text")]:
        rows.append((name, roc_auc_score(y, df[col]), ks_statistic(y, df[col])))

    # LLM legs, if they have actually run. Ratings are keyed by sample_id
    # (cik_filing_year): the same firm can appear twice with different
    # filing years, so keying by cik alone would conflate samples.
    def llm_leg(path):
        if not path.exists():
            return None
        entries = [e for e in json.loads(path.read_text())
                   if e.get("status") == "ok"]
        if not entries:
            return None
        by_sample = {f"{e['cik']}_{e['filing_year']}": e for e in entries}
        sub = df[df["sample_id"].isin(by_sample)]
        p = np.array([by_sample[s]["rating"]["pd_1y"] for s in sub["sample_id"]])
        ev = [v for e in entries
              for v in e["rating"].get("evidence_verified", [])]
        return (roc_auc_score(sub["label"], p),
                ks_statistic(sub["label"].to_numpy(), p),
                len(entries), (sum(ev), len(ev)))

    llm_note = "not run (no API key yet)"
    main_leg = llm_leg(OUT / "llm_ratings.json")
    if main_leg:
        auc_, ks_, n_, (ev_ok, ev_n) = main_leg
        rows.append(("LLM zero-shot rating (10-K reader)", auc_, ks_))
        llm_note = f"ran on {n_} samples"
        if ev_n:
            llm_note += (f"; evidence quotes verified against source: "
                         f"{ev_ok}/{ev_n}")
    rag_leg = llm_leg(OUT / "llm_ratings_rag.json")
    if rag_leg:
        rows.append(("LLM zero-shot rating (RAG passages)",
                     rag_leg[0], rag_leg[1]))

    # Fusion: ratios + text
    X = df[["pred_ratio", "pred_text"]].to_numpy()
    preds = np.zeros(len(y))
    for tr, te in LeaveOneOut().split(X):
        pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        pipe.fit(X[tr], y[tr])
        preds[te] = pipe.predict_proba(X[te])[:, 1]
    rows.append(("Fusion: ratios + embeddings", roc_auc_score(y, preds),
                 ks_statistic(y, preds)))

    lines = ["# Head-to-head comparison (leave-one-out CV, same firms)",
             "",
             f"Firms: {len(y)} ({int(y.sum())} bankruptcy cases, "
             f"{int((1 - y).sum())} matched controls). LLM leg: {llm_note}.",
             "",
             "| Model | AUC | KS |", "|---|---|---|"]
    lines += [f"| {n} | {a:.3f} | {k:.3f} |" for n, a, k in rows]
    lines += ["",
              "Research question: does text beat / add to ratios on this sample?",
              "Read the fusion row against the ratio row - and remember the",
              "sample is small, so treat any gap < ~0.05 AUC as suggestive,",
              "not conclusive. Expanding the corpus is Step 0's --scale TODO.",
              ""]
    (OUT / "comparison.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
