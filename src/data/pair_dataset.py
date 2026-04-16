from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import torch
from torch.utils.data import Dataset

from data.entity_marker import build_model_text, CHEM_END, CHEM_START, DIS_END, DIS_START


SPECIAL_TOKENS = [CHEM_START, CHEM_END, DIS_START, DIS_END]


@dataclass
class PairExample:
    doc_id: str
    prompt: str
    marked_text: str
    label: float
    record: Dict


class BC5CDRPairDataset(Dataset):
    def __init__(
        self,
        path: str | Path,
        label_mode: str = "supervised",
        max_examples: Optional[int] = None,
    ) -> None:
        self.path = Path(path)
        self.label_mode = label_mode
        self.records = self._load_jsonl(self.path, max_examples=max_examples)
        self.examples = [self._record_to_example(record) for record in self.records]

    @staticmethod
    def _load_jsonl(path: Path, max_examples: Optional[int] = None) -> List[Dict]:
        records: List[Dict] = []
        with path.open("r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if max_examples is not None and i >= max_examples:
                    break
                records.append(json.loads(line))
        return records

    def _record_to_example(self, record: Dict) -> PairExample:
        prompt, marked_text = build_model_text(record)
        label = self._resolve_label(record)
        return PairExample(
            doc_id=record["doc_id"],
            prompt=prompt,
            marked_text=marked_text,
            label=label,
            record=record,
        )

    def _resolve_label(self, record: Dict) -> float:
        if self.label_mode == "supervised":
            return float(record["is_gold_cid"])
        if self.label_mode == "pu":
            # Positive examples keep label 1.0, unlabeled remain 0.0 here.
            # The training loop/loss can reinterpret these later.
            return float(record["is_gold_cid"])
        raise ValueError(f"Unsupported label_mode: {self.label_mode}")

    def positive_fraction(self) -> float:
        if not self.examples:
            return 0.0
        return sum(ex.label for ex in self.examples) / len(self.examples)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> PairExample:
        return self.examples[index]


class PairBatchCollator:
    def __init__(self, tokenizer, max_length: int = 512) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch: Iterable[PairExample]) -> Dict[str, torch.Tensor | List[Dict] | List[str]]:
        batch = list(batch)
        prompts = [example.prompt for example in batch]
        documents = [example.marked_text for example in batch]
        labels = torch.tensor([example.label for example in batch], dtype=torch.float32)
        encodings = self.tokenizer(
            prompts,
            documents,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encodings["labels"] = labels
        encodings["doc_ids"] = [example.doc_id for example in batch]
        encodings["records"] = [example.record for example in batch]
        return encodings


def add_marker_tokens(tokenizer) -> int:
    return tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
