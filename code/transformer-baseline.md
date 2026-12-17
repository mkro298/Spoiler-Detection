# Pretrained Transformer Extensions

`transformer_baseline.py` fine-tunes two Hugging Face checkpoints for the
same review-level task as the BiLSTM: predict `is_spoiler` from `review_text`.
It uses the same default training and test splits and the same
`score.evaluate()` metrics (precision, recall, F1, and ROC-AUC).

The models are selected with `--model roberta` or `--model olmicro`. RoBERTa
uses its sequence-classification head. Olmicro uses a binary classification
head over the last non-padding token representation when a native
classification head is unavailable. The script uses class-weighted cross 
entropy, matching the BiLSTM's attempt to account for the train/test 
spoiler-rate imbalance.

## Install and run

Install `requirements.txt` in the project's normal environment. Its
Transformers `<5` constraint is intentional: it stays compatible with
`sentence-transformers==2.2.2`. Run RoBERTa there:

```bash
pip install -r requirements.txt

python transformer_baseline.py --model roberta \
  --save-dir models/roberta-spoiler \
  --predictions-out roberta_predictions.jsonl
```

Olmicro needs a newer model implementation than that legacy
environment provides. Use a separate virtual environment for it so its
Transformers 5.x requirements do not replace the project's Transformers 4.x
installation. Install PyTorch and the model-specific Transformers release in
that environment, then run the same script from the repository:

```bash
python -m venv .venv-transformers5
source .venv-transformers5/bin/activate
pip install 'torch==2.11.0' 'transformers>=5.12,<5.16' 'flash-linear-attention==0.5.2'
python transformer_baseline.py --model olmicro --trust-remote-code \
  --save-dir models/olmicro-spoiler --predictions-out olmicro_predictions.jsonl
deactivate
```

## Results

The following runs used a maximum input length of 256 tokens, two epochs,
batch size 16, and gradient accumulation of 1. `MAX_TRAIN_EXAMPLES = 0`
means no training-example cap was applied.

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| RoBERTa* | 0.416 | 0.689 | 0.518 | 0.849 |
| Olmicro 275M | 0.443 | 0.622 | 0.517 | 0.843 |

Both transformer runs achieved similar F1 and ROC-AUC. RoBERTa had higher
recall and ROC-AUC, while Olmicro had higher precision. Relative to the
BiLSTM result in `strong-baseline.md` (F1 0.358, ROC-AUC 0.680), both
transformers score higher on these metrics. This comparison assumes the runs
used the same train and test splits and evaluation procedure; document the
data split and hardware used in the final report.