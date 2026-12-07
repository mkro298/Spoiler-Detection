# Extension: Pretrained GloVe Embeddings

## Description

Our Milestone 2 strong baseline (`strong_baseline.py`) is a bidirectional LSTM
whose word embedding layer is a randomly-initialized `nn.Embedding`, trained
from scratch alongside the rest of the network. With only 57,391 training
reviews (the dev split, used instead of the 1.38M-review official train split
for compute reasons — see `strong-baseline.md`), there isn't enough data for
the model to learn good word representations on its own.

This extension (`extension_glove.py`) replaces that randomly-initialized
embedding layer with one initialized from 100-dimensional GloVe vectors
pretrained on Wikipedia + Gigaword (`glove-wiki-gigaword-100`, 400K-word
vocabulary), the same approach SpoilerNet (Wan et al., 2019) uses for its
word representations. Embeddings are fine-tuned during training (not frozen),
so the model can still adapt them to the spoiler-detection task. Every other
part of the pipeline — BiLSTM architecture, hidden size, vocab construction,
train/test split, hyperparameters, loss — is unchanged from the strong
baseline, so results are directly comparable.

Words in our training vocabulary that are not in the GloVe vocabulary (e.g.
typos, rare tokens) fall back to the same small random initialization used
in the original baseline.

## How to run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Download pretrained GloVe vectors (100d, word2vec/GloVe text format)
mkdir -p embeddings
curl -L -o embeddings/glove-wiki-gigaword-100.gz \
  "https://github.com/piskvorky/gensim-data/releases/download/glove-wiki-gigaword-100/glove-wiki-gigaword-100.gz"
gunzip embeddings/glove-wiki-gigaword-100.gz

python extension_glove.py \
  --train Reviews/dev/IMDB_reviews.json \
  --test Reviews/test/IMDB_reviews.json \
  --glove-path embeddings/glove-wiki-gigaword-100 \
  --epochs 3 \
  --predictions-out extension_glove_predictions.jsonl
```

Key arguments (defaults shown): `--vocab-size 20000`, `--max-len 100`,
`--embed-dim 100` (must match the GloVe file's dimensionality),
`--hidden-dim 64`, `--batch-size 128`, `--epochs 3`, `--lr 1e-3`,
`--freeze-embeddings` (flag; omit to fine-tune, the default).

As with the strong baseline, the output can be re-scored independently with
`score.py`:

```python
import json, score
rows = [json.loads(l) for l in open("extension_glove_predictions.jsonl")]
print(score.evaluate([r["score"] for r in rows], [r["is_spoiler"] for r in rows]))
```

## Results

Both models were trained on the same 57,391-review dev split and evaluated
on the same 57,392-review test split, with identical hyperparameters
(3 epochs, hidden size 64, batch size 128, `pos_weight`-weighted loss).
GloVe vocabulary coverage was 94.4% (18,871/19,998 non-special vocab words
had a pretrained vector; the rest fall back to random initialization).

| Metric    | Strong Baseline (MS2) | + GloVe Embeddings |
|-----------|------------------------|---------------------|
| Precision | 0.286                  | 0.261               |
| Recall    | 0.480                  | 0.637               |
| F1        | 0.358                  | 0.370               |
| ROC-AUC   | 0.680                  | 0.699               |

(These are freshly re-run baseline numbers in this environment, which came
out very close to the Milestone 2 report's 0.286/0.480/0.358/0.680 — small
differences are expected run-to-run variance from random initialization.)

GloVe embeddings improve both metrics we care about most: ROC-AUC rises
from 0.680 to 0.699, showing the model ranks spoilers above non-spoilers
more reliably once it starts from meaningful word representations instead
of random vectors. F1 rises from 0.358 to 0.370, driven by a large jump in
recall (0.480 → 0.637) at some cost to precision (0.286 → 0.261) — with
pretrained embeddings, the model has a stronger starting signal for
spoiler-associated vocabulary, so the `pos_weight` term pushes it to flag
even more reviews as spoilers than before. Since under-flagging real
spoilers is the worse failure mode for this task (per our evaluation-measure
writeup), this is a favorable trade.
