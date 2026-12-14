# Definition-anchored prototypes

Code for the master thesis *Definition-Anchored Prototypes for Coding Rare Open-Ended Survey Answers: A Case Study on Young Adults, AI Trust and Misinformation* (Jalila Farida Sahib, M.Sc. Big Data and Artificial Intelligence, SRH University Berlin, 2027).

The method codes open-ended survey answers when a code has only a few labelled examples. The prototype of a code mixes the mean embedding of its coded answers with the embedding of its written definition:

```
p_k = λ_k · mean_k + (1 − λ_k) · d_k,    λ_k = n_k / (n_k + τ)
```

τ is estimated from the training data with Bühlmann's (1967) credibility formula, pooled over all codes. When every code has only one example, τ = 1. The score of an answer is its cosine similarity to the prototype minus its similarity to the mean of the training answers without the code.

## Contents

| Folder | What it holds |
|---|---|
| `src/minilm.py` | Sentence embeddings (all-MiniLM-L6-v2); rebuilt helper with the same interface |
| `src/common.py` | Data loading, prototype, leave-one-out τ search, split generator (seed 7) |
| `src/run_buhl.py` | Bühlmann estimate of τ and the τ sensitivity curve |
| `src/run_abl.py` | Ablation study (Table 5.3) |
| `src/run_emb.py` | Robustness check with spaCy word vectors (Section 5.6) |
| `src/analyse.py`, `src/build_tables.py` | Statistical tests (corrected t-test, Friedman, Nemenyi, Wilcoxon-Holm) and result tables |
| `llm/` | Local LLM baseline (Qwen2.5-1.5B-Instruct, Section 5.9, Appendix C.7) |
| `figures/make_new_figures.py` | Figure 4.1 (experiment flow) |
| `figures/make_fig_5_3.py` | Figure 5.3 (definition informativeness, ten datasets and 24 case-study codes) |
| `definitions/` | Code definitions used for the case study and the ANES datasets |

## Data

The data are **not** included.

- **Case study:** the answers of the 134 participants are not public, to protect the participants. The code definitions are in `definitions/case_study_code_definitions.json` (taken from Hynes et al., in press, without participant quotes).
- **ANES 2008:** open-ended coding data from the American National Election Studies, as prepared by Meidinger and Aßenmacher (2021).
- **Physics survey:** Holmes et al. (2025), *Sources of uncertainty in quantum and classical measurement dataset*, Zenodo, https://doi.org/10.5281/zenodo.16912394.

The scripts were run in a scratch environment and still contain its absolute file paths (for example `/home/claude/proto/dataset.json`). Change the paths in `src/common.py` and in the `sys.path` lines to your own copies of the data before running.

## Note on the τ rule

The τ rule was chosen after comparing several rules on the ten development datasets, and it was fixed on 25 November 2026 before the two tests on new data. `src/run_buhl.py` contains the final rule (τ = 1 when every code has one example). An earlier version used τ = 4 in that case. The thesis reports results on the ten datasets as development results.

## Settings

Embedding model `all-MiniLM-L6-v2` (sentence-transformers), vectors scaled to unit length. Seed 7 for all splits. 150 random splits per code (50 for the three large ANES datasets, 60 for Physics PM). Logistic regression uses balanced class weights. All results are reported in Chapter 5 and Appendix C of the thesis.

