# Spoiler Detection

This project classifies movie reviews as spoilers or non-spoilers using the
IMDB review dataset. It includes a simple baseline, a BiLSTM strong baseline,
and transformer extensions using RoBERTa and Olmicro. Models are evaluated
with precision, recall, F1, and ROC-AUC.

## Getting started

Install the dependencies with `pip install -r requirements.txt`. The project
uses JSONL review data under `Reviews/`.

- `simple-baseline.py` — simple reference model
- `strong_baseline.py` — BiLSTM classifier
- `transformer_baseline.py` — RoBERTa and Olmicro fine-tuning
- `score.py` — shared evaluation metrics