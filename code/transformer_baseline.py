"""Fine-tune pretrained Hugging Face models for review spoiler detection.

The script uses the project's review JSONL format and score.evaluate() so its
results can be compared with strong_baseline.py. See transformer-baseline.md.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import code.score as scoring


MODELS = {
    "roberta": "FacebookAI/roberta-base",
    "olmicro": "allenai/olmicro-275m-base",
}


def load_reviews(path):
    texts, labels = [], []
    with open(path, encoding="utf-8") as source:
        for line in source:
            if line.strip():
                row = json.loads(line)
                texts.append(row["review_text"])
                labels.append(int(row["is_spoiler"]))
    return texts, labels


class ReviewDataset(Dataset):
    def __init__(self, texts, labels):
        self.texts = texts
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.texts[index], self.labels[index]


def make_collator(tokenizer, max_length):
    def collate(rows):
        texts, labels = zip(*rows)
        batch = tokenizer(
            list(texts), truncation=True, max_length=max_length,
            padding=True, return_tensors="pt",
        )
        batch["labels"] = torch.tensor(labels, dtype=torch.long)
        return batch
    return collate


def build_model(model_id, trust_remote_code):
    """Load a sequence classifier; decoder-only checkpoints use their LM head."""
    from transformers import AutoConfig, AutoModelForSequenceClassification

    config = AutoConfig.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    config.num_labels = 2
    config.problem_type = "single_label_classification"
    try:
        return AutoModelForSequenceClassification.from_pretrained(
            model_id, config=config, trust_remote_code=trust_remote_code,
            ignore_mismatched_sizes=True,
        )
    except (ValueError, KeyError, TypeError) as error:
        # Some newer generative / multimodal checkpoints have no classification
        # wrapper. Reuse their pretrained language model and add a small head.
        from transformers import AutoModelForCausalLM
        try:
            backbone = AutoModelForCausalLM.from_pretrained(
                model_id, trust_remote_code=trust_remote_code,
                output_hidden_states=True,
            )
            hidden_size = getattr(config, "hidden_size", None)
            if hidden_size is None and hasattr(config, "text_config"):
                hidden_size = config.text_config.hidden_size
        except Exception as causal_error:
            try:
                from transformers import AutoModelForMultimodalLM
                backbone = AutoModelForMultimodalLM.from_pretrained(
                    model_id, trust_remote_code=trust_remote_code,
                    output_hidden_states=True,
                )
                hidden_size = config.text_config.hidden_size
            except Exception as fallback_error:
                raise RuntimeError(
                    f"Could not load {model_id} as a sequence classifier, causal LM, "
                    "or multimodal LM. Install the model card's required dependencies."
                ) from fallback_error
        if not hidden_size:
            raise RuntimeError(
                f"Could not determine the hidden size for {model_id}."
            )
        return CausalReviewClassifier(backbone, hidden_size)


class CausalReviewClassifier(torch.nn.Module):
    """Binary classifier on the last non-padding token representation."""
    def __init__(self, backbone, hidden_size):
        super().__init__()
        self.backbone = backbone
        self.dropout = torch.nn.Dropout(0.1)
        self.classifier = torch.nn.Linear(hidden_size, 2)
        self.config = backbone.config
        self.config.num_labels = 2

    def gradient_checkpointing_enable(self, **kwargs):
        if hasattr(self.backbone, "gradient_checkpointing_enable"):
            self.backbone.gradient_checkpointing_enable(**kwargs)

    def save_pretrained(self, directory):
        Path(directory).mkdir(parents=True, exist_ok=True)
        self.backbone.save_pretrained(Path(directory) / "backbone")
        torch.save(self.classifier.state_dict(), Path(directory) / "classifier.pt")

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        output = self.backbone(
            input_ids=input_ids, attention_mask=attention_mask,
            output_hidden_states=True, **kwargs,
        )
        hidden = output.hidden_states[-1]
        if attention_mask is None:
            pooled = hidden[:, -1]
        else:
            last = attention_mask.sum(dim=1).clamp(min=1) - 1
            pooled = hidden[torch.arange(hidden.size(0), device=hidden.device), last]
        # Some pretrained checkpoints (including Olmicro) load in BF16 while
        # this newly initialized task head defaults to FP32.
        pooled = pooled.to(dtype=self.classifier.weight.dtype)
        logits = self.classifier(self.dropout(pooled))
        loss = None
        if labels is not None:
            loss = torch.nn.functional.cross_entropy(logits, labels)
        return type("ClassifierOutput", (), {"loss": loss, "logits": logits})()


def evaluate_model(model, loader, device):
    model.eval()
    probabilities, labels = [], []
    with torch.no_grad():
        for batch in loader:
            gold = batch.pop("labels").tolist()
            batch = {key: value.to(device) for key, value in batch.items()}
            logits = model(**batch).logits
            probabilities.extend(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist())
            labels.extend(gold)
    return probabilities, labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--train", default="Reviews/dev/IMDB_reviews.json")
    parser.add_argument("--test", default="Reviews/test/IMDB_reviews.json")
    parser.add_argument("--max-train-examples", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto",
                        help="auto uses CUDA when available, otherwise CPU; use MPS explicitly")
    parser.add_argument("--trust-remote-code", action="store_true",
                        help="allow model repository Python code (needed by Olmicro)")
    parser.add_argument("--save-dir", default=None)
    parser.add_argument("--predictions-out", default=None)
    parser.add_argument("--results-out", default="transformer_results.jsonl",
                        help="append this run's parameters and metrics as one JSONL row")
    args = parser.parse_args()

    import transformers
    if args.model == "olmicro":
        version = tuple(
            int(part) for part in transformers.__version__.split(".")[:2]
            if part.isdigit()
        )
        if version < (5, 12):
            parser.error(
                f"{MODELS[args.model]} requires a Transformers 5.x environment "
                f"(found {transformers.__version__}). Activate the separate "
                ".venv-transformers5 environment; the project environment is "
                "pinned below Transformers 5 for sentence-transformers 2.2.2."
            )
    if args.model == "olmicro" and not args.trust_remote_code:
        parser.error("Olmicro requires --trust-remote-code")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda was requested, but CUDA is unavailable")
    if device.type == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        parser.error("--device mps was requested, but MPS is unavailable")
    model_id = MODELS[args.model]
    from transformers import AutoTokenizer

    print(f"Loading {model_id}; device={device}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_id, trust_remote_code=args.trust_remote_code
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    train_texts, train_labels = load_reviews(args.train)
    if args.max_train_examples:
        train_texts, train_labels = train_texts[:args.max_train_examples], train_labels[:args.max_train_examples]
    test_texts, test_labels = load_reviews(args.test)
    print(f"{len(train_texts)} train examples, {len(test_texts)} test examples")
    train_data = ReviewDataset(train_texts, train_labels)
    test_data = ReviewDataset(test_texts, test_labels)
    collate = make_collator(tokenizer, args.max_length)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    model = build_model(model_id, args.trust_remote_code).to(device)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    negatives = len(train_labels) - sum(train_labels)
    positives = sum(train_labels)
    weights = torch.tensor([1.0, negatives / max(positives, 1)], device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    optimizer.zero_grad(set_to_none=True)
    print(
        f"Starting fine-tuning: {args.epochs} epochs, {len(train_loader)} batches/epoch, "
        f"effective batch size {args.batch_size * args.gradient_accumulation_steps}; "
        f"device={device}; CPU runs may take a long time.",
        flush=True,
    )
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            labels = batch.pop("labels").to(device)
            batch = {key: value.to(device) for key, value in batch.items()}
            logits = model(**batch).logits
            loss = torch.nn.functional.cross_entropy(logits.float(), labels, weight=weights)
            (loss / args.gradient_accumulation_steps).backward()
            if step % args.gradient_accumulation_steps == 0 or step == len(train_loader):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            running_loss += loss.item() * labels.size(0)
            if step % 100 == 0 or step == len(train_loader):
                print(
                    f"epoch {epoch}/{args.epochs} - batch {step}/{len(train_loader)} "
                    f"- mean loss {running_loss / (step * args.batch_size):.4f}",
                    flush=True,
                )
        print(f"epoch {epoch}/{args.epochs} - train loss {running_loss / len(train_data):.4f}")

    scores, gold = evaluate_model(model, test_loader, device)
    metrics = scoring.evaluate(scores, gold)
    print("Test metrics:", json.dumps(metrics, indent=2))
    result = {
        "model": args.model,
        "model_id": model_id,
        "train_path": args.train,
        "test_path": args.test,
        "train_examples": len(train_texts),
        "test_examples": len(test_texts),
        "train_spoiler_rate": sum(train_labels) / len(train_labels),
        "test_spoiler_rate": sum(gold) / len(gold),
        "max_train_examples": args.max_train_examples,
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "seed": args.seed,
        "device": str(device),
        "metrics": metrics,
        "predictions_out": args.predictions_out,
        "save_dir": args.save_dir,
    }
    if args.results_out:
        results_path = Path(args.results_out)
        results_path.parent.mkdir(parents=True, exist_ok=True)
        with results_path.open("a", encoding="utf-8") as output:
            output.write(json.dumps(result) + "\n")
        print(f"Appended run results to {results_path}")
    if args.save_dir:
        Path(args.save_dir).mkdir(parents=True, exist_ok=True)
        model.save_pretrained(args.save_dir)
        tokenizer.save_pretrained(args.save_dir)
    if args.predictions_out:
        with open(args.predictions_out, "w", encoding="utf-8") as output:
            for value, label in zip(scores, gold):
                output.write(json.dumps({"score": value, "is_spoiler": label}) + "\n")


if __name__ == "__main__":
    main()
