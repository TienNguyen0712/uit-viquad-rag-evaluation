# Evaluating Retrieval for Vietnamese RAG on UIT-ViQuAD 2.0

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-FFD21E)](https://huggingface.co/docs/transformers)
[![Sentence Transformers](https://img.shields.io/badge/sentence--transformers-0A66C2)](https://www.sbert.net/)
[![Dataset](https://img.shields.io/badge/Dataset-UIT--ViQuAD%202.0-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/taidng/UIT-ViQuAD2.0)
[![Language](https://img.shields.io/badge/Language-Vietnamese-DA251D)](#1-data)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TienNguyen0712/uit-viquad-rag-evaluation/blob/main/notebooks/01_understanding_data.ipynb)

![nDCG@10](https://img.shields.io/badge/nDCG%4010-0.947-2ea44f)
![Recall@1](https://img.shields.io/badge/Recall%401-0.893-2ea44f)
![Recall@10](https://img.shields.io/badge/Recall%4010-0.990-2ea44f)
![Pipeline](https://img.shields.io/badge/pipeline-BM25%20%2B%20bge--m3%20%E2%86%92%20RRF%20%E2%86%92%20rerank-blue)

A controlled evaluation of the **retrieval layer** of a Vietnamese RAG system, from a from-scratch BM25 through dense retrieval and Reciprocal Rank Fusion to cross-encoder reranking. All parameters are chosen on a dev split. The test split is scored once and reported with bootstrap confidence intervals and paired significance tests.

## Key results

| System | Recall@1 | Recall@10 | MRR@10 | nDCG@10 [95% CI] |
|---|---|---|---|---|
| BM25 (syllable) | 0.701 | 0.919 | 0.777 | 0.812 [0.770, 0.864] |
| Dense (bge-m3) | 0.661 | 0.921 | 0.751 | 0.792 [0.762, 0.831] |
| RRF (BM25 + bge-m3) | 0.759 | 0.962 | 0.836 | 0.868 [0.842, 0.899] |
| **RRF + rerank (bge-reranker-v2-m3)** | **0.893** | **0.990** | **0.932** | **0.947 [0.931, 0.962]** |

*2,102 test questions from 15 articles; 95% CIs from a bootstrap over articles (2,000 resamples).*

![nDCG@10 on test](figures/ndcg_test.png)

- **BM25 is a very strong baseline.** On its own, dense retrieval (bge-m3) does not beat it: ΔnDCG@10 = −0.020, CI [−0.059, +0.021].
- **The two retrievers complement each other.** In the top 10, 116 questions are found only by BM25 and 119 only by dense. Fusing them with RRF adds +0.056 nDCG@10 over BM25 (p < 0.001).
- **Reranking gives the largest gain.** Recall@1 rises from 0.759 to 0.893: 320 questions fixed at rank 1, 39 broken. The price is a slowdown of a few hundred times (roughly 1–2 s per question on a T4).
- **Most remaining errors are near misses.** Of the 226 questions wrong at rank 1, the gold passage sits at rank 2 for 132. Recall@3 ≈ 0.971.

## Pipeline

```mermaid
flowchart LR
    Q[Question] --> B[BM25<br/>syllable tokens]
    Q --> D[Dense<br/>bge-m3]
    B -->|top-100| R[RRF<br/>k=5, w=0.5]
    D -->|top-100| R
    R -->|top-50| C[Cross-encoder<br/>bge-reranker-v2-m3]
    C --> O[Ranked passages]
```

## 1. Data

**UIT-ViQuAD 2.0** is a Vietnamese reading-comprehension dataset of human-written questions over Wikipedia passages, built by the University of Information Technology, VNU-HCM.
Sources: [Hugging Face](https://huggingface.co/datasets/taidng/UIT-ViQuAD2.0) · [arXiv](https://arxiv.org/abs/2203.11400)

Conversion to a retrieval task in BEIR format (`prepare_data.py`):

- The corpus contains every unique context from **all splits** (train and validation): **5,317 passages**, about 177 syllables on average. Passages from articles with no evaluation questions act as distractors.
- Keeps the **2,653 answerable questions** and drops the 1,161 unanswerable ones (`is_impossible`).
- `qrels`: each question has exactly one relevant passage, the one its author was reading.
- **Dev/test split by article** (`title`), so questions from the same article never land on both sides: dev has 551 questions from 4 articles, test has 2,102 questions from 15 articles.


The data is not committed to this repository. Download it with `prepare_data.py` and follow the dataset authors' terms of use (research purposes only).

## 2. Method and findings

| Notebook | What it does | Findings |
|---|---|---|
| `01_understanding_data` | Data exploration; dev/test split by article | Questions share many words with their gold passage, so BM25 should do well |
| `02_bm25` | From-scratch BM25 (Lucene-style IDF, inverted index); syllable vs word tokenization (pyvi); grid over `k1`, `b` on dev | Syllables beat word segmentation: 117 vs 76 questions found by only one of them, McNemar p ≈ 0.004, and indexing is ~18× faster (1.3 s vs 22.8 s). Tuning (`k1 = 1.2`, `b = 1.0`, full length normalization) barely helps: test nDCG@10 0.8090 → 0.8118 (+0.003). |
| `03_dense` | multilingual-e5-small and bge-m3; normalized embeddings, top-k with `argpartition` | bge-m3 matches BM25 at Recall@10 but loses at rank 1. Dropping e5's `query:`/`passage:` prefixes costs only 0.008 nDCG@10. |
| `04_hybrid_rerank` | RRF (grid over `k`, `w` on dev); cross-encoder reranking of the top-N | Small `k` works best, because rank 1 is a strong signal. A small reranker (mMiniLM) makes results worse at depth 50: the reranker must be stronger than the first stage. |
| `05_analysis` | Final table, article-level bootstrap, paired tests, error analysis | See below |

### Paired tests (nDCG@10, article-level bootstrap; Bonferroni threshold 0.0125)

| Comparison | ΔnDCG@10 | 95% CI | p | Rank-1 wins / losses |
|---|---|---|---|---|
| Dense vs BM25 | −0.020 | [−0.059, +0.021] | 0.33 | 264 / 347 |
| RRF vs BM25 | +0.056 | [+0.034, +0.077] | < 0.001 | 202 / 80 |
| RRF vs Dense | +0.075 | [+0.053, +0.097] | < 0.001 | 310 / 105 |
| Rerank vs RRF | +0.079 | [+0.060, +0.092] | < 0.001 | 320 / 39 |

Article-level CIs are 3–4× wider than question-level ones. Questions from the same article are not independent, so the 2,102 test questions really form only 15 clusters.

### Error analysis (final system, 226 questions wrong at rank 1)

- In 57.5% of them, the rank-1 passage comes from the same article as the gold passage. The gold passage is at rank 2 for 132 questions and at rank 2–3 for 166; only 22 fall outside the top 10.
- In a manual review of 50 questions: … `missing_qrels` (the rank-1 passage also contains the answer), … near miss, … ambiguous question, … requires reasoning, … other.

## 3. Cost

| System | Cost per question | GPU |
|---|---|---|
| BM25 | ~11 ms (pure Python) | No |
| Dense e5-small / bge-m3 | 0.6 ms / 5.1 ms (T4; corpus encoding 31 s / 278 s) | Yes, for encoding |
| RRF | negligible | No |
| Rerank top-50 | 2.0 ms (T4, fp16) | Yes |

## 4. Limitations

- Each question has only one relevant passage in the qrels, so scores **underestimate** true quality (see `missing_qrels`).
- Dev contains only 4 articles: BM25 and dense swap places between dev and test, so parameter selection on dev is noisy.
- Questions were written while looking at the passage, so they overlap lexically more than real user queries. BM25's advantage here may not carry over to real traffic.
- Only retrieval is evaluated, not LLM-generated answers.

## 5. Reproduce

```bash
pip install -r requirements.txt
python prepare_data.py
```

Then run `notebooks/01` through `05` in order. Each notebook writes its runs to `results/`, and later notebooks only read them. Notebook 03 and the reranking part of 04 need a GPU (Colab T4); the rest run on CPU.

```
├── prepare_data.py
├── notebooks/          # 01_understanding_data → 05_analysis
├── results/            # run *.json, final table, labeled error sample (*.npy ignored)
├── figures/
└── data/               # not committed, except splits.json
```

## Citation

```bibtex
@inproceedings{nguyen-etal-2020-vietnamese,
    title = "A {V}ietnamese Dataset for Evaluating Machine Reading Comprehension",
    author = "Nguyen, Kiet and Nguyen, Vu and Nguyen, Anh and Nguyen, Ngan",
    booktitle = "Proceedings of the 28th International Conference on Computational Linguistics",
    year = "2020",
    url = "https://aclanthology.org/2020.coling-main.233",
    pages = "2595--2605"
}

@article{Nguyen_2022,
    title = {VLSP 2021-ViMRC Challenge: Vietnamese Machine Reading Comprehension},
    author = {Nguyen, Kiet and Tran, Son Quoc and Nguyen, Luan Thanh and Huynh, Tin Van and Luu, Son Thanh and Nguyen, Ngan Luu-Thuy},
    journal = {VNU Journal of Science: Computer Science and Communication Engineering},
    volume = {38}, number = {2}, year = {2022},
    doi = {10.25073/2588-1086/vnucsce.340}
}
```
