"""Extension to the BiLSTM strong baseline: initialize the embedding layer
from pretrained GloVe vectors instead of training embeddings from scratch.

Everything else (BiLSTM architecture, vocab construction, train/test split,
hyperparameters) is identical to strong_baseline.py, so results are directly
comparable to the Milestone 2 strong baseline. See extension.md for details.
"""
import argparse
import json
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, ".")
import score as scoring
from strong_baseline import (
    PAD,
    UNK,
    ReviewDataset,
    build_vocab,
    collate,
    encode,
    load_reviews,
    predict_scores,
    run_epoch,
    tokenize,
)
from torch.utils.data import DataLoader


def load_glove(path):
    vectors = {}
    with open(path, encoding="utf-8") as f:
        first_line = f.readline()
        parts = first_line.rstrip().split(" ")
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            pass  # header line (word2vec-format file), skip it
        else:
            word, *values = parts
            vectors[word] = np.asarray(values, dtype=np.float32)
        for line in f:
            parts = line.rstrip().split(" ")
            word, *values = parts
            vectors[word] = np.asarray(values, dtype=np.float32)
    return vectors


def build_embedding_matrix(vocab, glove, embed_dim, seed):
    rng = np.random.default_rng(seed)
    matrix = rng.normal(scale=0.1, size=(len(vocab) + 2, embed_dim)).astype(np.float32)
    matrix[PAD] = 0.0
    hits = 0
    for word, idx in vocab.items():
        vector = glove.get(word)
        if vector is not None:
            matrix[idx] = vector
            hits += 1
    coverage = hits / len(vocab) if vocab else 0.0
    return torch.tensor(matrix), coverage


class GloVeBiLSTMClassifier(nn.Module):
    def __init__(self, pretrained_embeddings, hidden_dim, freeze_embeddings):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(
            pretrained_embeddings, freeze=freeze_embeddings, padding_idx=PAD
        )
        embed_dim = pretrained_embeddings.shape[1]
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x, lengths):
        embedded = self.embedding(x)
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (hidden, _) = self.lstm(packed)
        final = torch.cat([hidden[0], hidden[1]], dim=1)
        return self.classifier(self.dropout(final)).squeeze(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default="Reviews/dev/IMDB_reviews.json")
    parser.add_argument("--test", default="Reviews/test/IMDB_reviews.json")
    parser.add_argument("--glove-path", default="embeddings/glove-wiki-gigaword-100",
                         help="path to GloVe vectors in word2vec/GloVe text format")
    parser.add_argument("--max-train-examples", type=int, default=None)
    parser.add_argument("--vocab-size", type=int, default=20000)
    parser.add_argument("--max-len", type=int, default=100)
    parser.add_argument("--embed-dim", type=int, default=100,
                         help="must match the dimensionality of --glove-path")
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-threads", type=int, default=10)
    parser.add_argument("--freeze-embeddings", action="store_true",
                         help="keep GloVe vectors fixed instead of fine-tuning them")
    parser.add_argument("--predictions-out", default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.num_threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading train data from {args.train} ...")
    train_texts, train_labels = load_reviews(args.train)
    if args.max_train_examples:
        train_texts = train_texts[: args.max_train_examples]
        train_labels = train_labels[: args.max_train_examples]
    print(f"Loading test data from {args.test} ...")
    test_texts, test_labels = load_reviews(args.test)

    print(f"{len(train_texts)} train examples, {len(test_texts)} test examples")
    print(f"Train spoiler rate: {sum(train_labels) / len(train_labels):.3f}")
    print(f"Test spoiler rate: {sum(test_labels) / len(test_labels):.3f}")

    train_tokens = [tokenize(t) for t in train_texts]
    test_tokens = [tokenize(t) for t in test_texts]

    vocab = build_vocab(train_tokens, args.vocab_size)
    print(f"Vocab size: {len(vocab) + 2}")

    print(f"Loading GloVe vectors from {args.glove_path} ...")
    glove = load_glove(args.glove_path)
    embedding_matrix, coverage = build_embedding_matrix(vocab, glove, args.embed_dim, args.seed)
    print(f"GloVe vocab coverage: {coverage:.3f} ({int(coverage * len(vocab))}/{len(vocab)} words)")

    train_encoded = [encode(toks, vocab, args.max_len) for toks in train_tokens]
    test_encoded = [encode(toks, vocab, args.max_len) for toks in test_tokens]

    train_loader = DataLoader(
        ReviewDataset(train_encoded, train_labels),
        batch_size=args.batch_size, shuffle=True, collate_fn=collate,
    )
    test_loader = DataLoader(
        ReviewDataset(test_encoded, test_labels),
        batch_size=args.batch_size, shuffle=False, collate_fn=collate,
    )

    model = GloVeBiLSTMClassifier(
        embedding_matrix, args.hidden_dim, args.freeze_embeddings
    ).to(device)
    pos_weight = torch.tensor([(len(train_labels) - sum(train_labels)) / max(sum(train_labels), 1)])
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, optimizer, criterion, device, train=True)
        print(f"epoch {epoch}/{args.epochs} - train loss {train_loss:.4f}")

    scores = predict_scores(model, test_loader, device)
    metrics = scoring.evaluate(scores, test_labels)
    print("Test metrics:", json.dumps(metrics, indent=2))

    if args.predictions_out:
        with open(args.predictions_out, "w") as f:
            for score_value, label in zip(scores, test_labels):
                f.write(json.dumps({"score": score_value, "is_spoiler": label}) + "\n")
        print(f"Wrote per-example scores to {args.predictions_out}")


if __name__ == "__main__":
    main()
