# Model Output and Evaluation

The `Results/` directory contains per-review prediction files for the RoBERTa
and Olmicro runs. Each JSONL row has a predicted spoiler probability (`score`)
and the gold label (`is_spoiler`).

From the repository root, evaluate a prediction file with:

```bash
python code/score.py --predictions output/Results/roberta_20261217_053847_predictions.jsonl
python code/score.py --predictions output/Results/olmicro_20261217_070308_predictions.jsonl
```

The evaluator reports precision, recall, F1, and ROC-AUC. Precision, recall,
and F1 use a default score threshold of 0.5. To choose a different threshold,
pass `--threshold`, for example `--threshold 0.4`.

Example scores from the saved runs:

```text
RoBERTa:
precision: 0.4156
recall:    0.6890
f1:        0.5185
roc_auc:   0.8486

Olmicro:
precision: 0.4426
recall:    0.6216
f1:        0.5170
roc_auc:   0.8426
```
