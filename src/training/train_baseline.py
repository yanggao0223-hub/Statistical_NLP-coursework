from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

# Make `src/` importable when running this file directly.
CURRENT_FILE = Path(__file__).resolve()
SRC_ROOT = CURRENT_FILE.parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from data.pair_dataset import BC5CDRPairDataset, PairBatchCollator, add_marker_tokens
from eval.metrics import classification_metrics, select_best_threshold, sigmoid
from models.pubmedbert_pair_classifier import TransformerPairClassifier

try:
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "transformers is required for baseline training. Install it with `pip install transformers`."
    ) from exc


@dataclass
class TrainConfig:
    train_path: str
    dev_path: str
    test_path: str
    output_dir: str
    model_name: str = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"
    max_length: int = 512
    train_batch_size: int = 8
    eval_batch_size: int = 16
    epochs: int = 5
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    dropout: float = 0.1
    seed: int = 42
    patience: int = 2
    use_pos_weight: bool = False
    max_train_examples: int | None = None
    max_dev_examples: int | None = None
    max_test_examples: int | None = None
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_json(obj: Dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def build_dataloaders(config: TrainConfig, tokenizer):
    train_ds = BC5CDRPairDataset(config.train_path, label_mode="supervised", max_examples=config.max_train_examples)
    dev_ds = BC5CDRPairDataset(config.dev_path, label_mode="supervised", max_examples=config.max_dev_examples)
    test_ds = BC5CDRPairDataset(config.test_path, label_mode="supervised", max_examples=config.max_test_examples)

    collator = PairBatchCollator(tokenizer=tokenizer, max_length=config.max_length)
    train_loader = DataLoader(train_ds, batch_size=config.train_batch_size, shuffle=True, collate_fn=collator)
    dev_loader = DataLoader(dev_ds, batch_size=config.eval_batch_size, shuffle=False, collate_fn=collator)
    test_loader = DataLoader(test_ds, batch_size=config.eval_batch_size, shuffle=False, collate_fn=collator)
    return train_ds, dev_ds, test_ds, train_loader, dev_loader, test_loader


def build_optimizer(model: torch.nn.Module, config: TrainConfig) -> torch.optim.Optimizer:
    no_decay = ["bias", "LayerNorm.weight"]
    param_groups = [
        {
            "params": [
                p for n, p in model.named_parameters() if p.requires_grad and not any(nd in n for nd in no_decay)
            ],
            "weight_decay": config.weight_decay,
        },
        {
            "params": [
                p for n, p in model.named_parameters() if p.requires_grad and any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]
    return torch.optim.AdamW(param_groups, lr=config.learning_rate)


def make_loss_fn(train_ds: BC5CDRPairDataset, config: TrainConfig, device: torch.device):
    if not config.use_pos_weight:
        return torch.nn.BCEWithLogitsLoss()
    n_total = len(train_ds)
    n_pos = max(1, int(round(train_ds.positive_fraction() * n_total)))
    n_neg = max(1, n_total - n_pos)
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)
    return torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)


def train_one_epoch(model, loader, optimizer, scheduler, loss_fn, device, max_grad_norm: float) -> float:
    model.train()
    total_loss = 0.0
    for batch in loader:
        labels = batch.pop("labels").to(device)
        batch.pop("doc_ids")
        batch.pop("records")
        batch = {k: v.to(device) for k, v in batch.items()}

        optimizer.zero_grad(set_to_none=True)
        logits = model(**batch)["logits"]
        loss = loss_fn(logits, labels)
        loss.backward()
        clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total_loss += float(loss.item())
    return total_loss / max(1, len(loader))


@torch.no_grad()
def collect_predictions(model, loader, device: torch.device) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
    model.eval()
    all_logits: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    records: List[Dict] = []
    for batch in loader:
        labels = batch.pop("labels").numpy()
        doc_ids = batch.pop("doc_ids")
        batch_records = batch.pop("records")
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(**batch)["logits"].detach().cpu().numpy()
        all_logits.append(logits)
        all_labels.append(labels)
        for doc_id, record, logit, label in zip(doc_ids, batch_records, logits, labels):
            records.append(
                {
                    "doc_id": doc_id,
                    "chemical_id": record["chemical_id"],
                    "disease_id": record["disease_id"],
                    "label": int(label),
                    "logit": float(logit),
                    "prob": float(sigmoid(np.array([logit]))[0]),
                }
            )
    logits_np = np.concatenate(all_logits) if all_logits else np.array([], dtype=np.float32)
    labels_np = np.concatenate(all_labels) if all_labels else np.array([], dtype=np.float32)
    return logits_np, labels_np, records


def evaluate_split(model, loader, device: torch.device, threshold: float | None = None):
    logits, labels, records = collect_predictions(model, loader, device)
    probs = sigmoid(logits)
    if threshold is None:
        threshold, metrics = select_best_threshold(labels.astype(np.int64), probs)
    else:
        metrics = classification_metrics(labels.astype(np.int64), probs, threshold=threshold)
    return metrics, threshold, records


def run_training(config: TrainConfig) -> Dict:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(asdict(config), output_dir / "train_config.json")
    set_seed(config.seed)
    device = torch.device(config.device)

    tokenizer = AutoTokenizer.from_pretrained(config.model_name, use_fast=True)
    add_marker_tokens(tokenizer)

    train_ds, dev_ds, test_ds, train_loader, dev_loader, test_loader = build_dataloaders(config, tokenizer)

    model = TransformerPairClassifier(model_name=config.model_name, dropout=config.dropout)
    model.resize_token_embeddings(len(tokenizer))
    model.to(device)

    optimizer = build_optimizer(model, config)
    total_steps = max(1, len(train_loader) * config.epochs)
    warmup_steps = math.ceil(total_steps * config.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    loss_fn = make_loss_fn(train_ds, config, device)

    best_dev_f1 = -1.0
    best_epoch = -1
    best_threshold = 0.5
    history: List[Dict] = []
    patience_counter = 0

    for epoch in range(1, config.epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            loss_fn=loss_fn,
            device=device,
            max_grad_norm=config.max_grad_norm,
        )
        dev_metrics, selected_threshold, dev_records = evaluate_split(model, dev_loader, device=device, threshold=None)
        epoch_summary = {
            "epoch": epoch,
            "train_loss": train_loss,
            "dev_metrics": dev_metrics,
        }
        history.append(epoch_summary)
        print(json.dumps(epoch_summary, ensure_ascii=False))

        if dev_metrics["f1"] > best_dev_f1:
            best_dev_f1 = dev_metrics["f1"]
            best_epoch = epoch
            best_threshold = selected_threshold
            patience_counter = 0
            torch.save(model.state_dict(), output_dir / "best_model.pt")
            save_json({"best_threshold": best_threshold, "best_epoch": best_epoch}, output_dir / "best_dev_selection.json")
            save_json({"predictions": dev_records}, output_dir / "dev_predictions_best.json")
        else:
            patience_counter += 1
            if patience_counter >= config.patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    model.load_state_dict(torch.load(output_dir / "best_model.pt", map_location=device))
    model.to(device)

    final_dev_metrics, _, dev_records = evaluate_split(model, dev_loader, device=device, threshold=best_threshold)
    final_test_metrics, _, test_records = evaluate_split(model, test_loader, device=device, threshold=best_threshold)

    summary = {
        "dataset": {
            "train_examples": len(train_ds),
            "dev_examples": len(dev_ds),
            "test_examples": len(test_ds),
            "train_positive_fraction": train_ds.positive_fraction(),
            "dev_positive_fraction": dev_ds.positive_fraction(),
            "test_positive_fraction": test_ds.positive_fraction(),
        },
        "best_epoch": best_epoch,
        "best_threshold": best_threshold,
        "final_dev_metrics": final_dev_metrics,
        "final_test_metrics": final_test_metrics,
        "history": history,
    }
    save_json(summary, output_dir / "metrics_summary.json")
    save_json({"predictions": dev_records}, output_dir / "dev_predictions.json")
    save_json({"predictions": test_records}, output_dir / "test_predictions.json")
    tokenizer.save_pretrained(output_dir / "tokenizer")
    return summary


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train a PubMedBERT/BioLinkBERT supervised baseline on BC5CDR pairs.")
    parser.add_argument("--train-path", type=str, required=True)
    parser.add_argument("--dev-path", type=str, required=True)
    parser.add_argument("--test-path", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--model-name", type=str, default="microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--train-batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--use-pos-weight", action="store_true")
    parser.add_argument("--max-train-examples", type=int, default=None)
    parser.add_argument("--max-dev-examples", type=int, default=None)
    parser.add_argument("--max-test-examples", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    return TrainConfig(
        train_path=args.train_path,
        dev_path=args.dev_path,
        test_path=args.test_path,
        output_dir=args.output_dir,
        model_name=args.model_name,
        max_length=args.max_length,
        train_batch_size=args.train_batch_size,
        eval_batch_size=args.eval_batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        max_grad_norm=args.max_grad_norm,
        dropout=args.dropout,
        seed=args.seed,
        patience=args.patience,
        use_pos_weight=args.use_pos_weight,
        max_train_examples=args.max_train_examples,
        max_dev_examples=args.max_dev_examples,
        max_test_examples=args.max_test_examples,
        device=args.device,
    )


if __name__ == "__main__":
    config = parse_args()
    summary = run_training(config)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
