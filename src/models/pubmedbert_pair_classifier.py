from __future__ import annotations

from typing import Dict

import torch
from torch import nn

try:
    from transformers import AutoModel
except ImportError as exc:  # pragma: no cover
    AutoModel = None
    _TRANSFORMERS_IMPORT_ERROR = exc
else:
    _TRANSFORMERS_IMPORT_ERROR = None


class TransformerPairClassifier(nn.Module):
    def __init__(self, model_name: str, dropout: float = 0.1) -> None:
        super().__init__()
        if AutoModel is None:  # pragma: no cover
            raise ImportError(
                "transformers is required for TransformerPairClassifier. "
                "Install it with `pip install transformers` before training."
            ) from _TRANSFORMERS_IMPORT_ERROR
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, 1)

    def resize_token_embeddings(self, new_num_tokens: int) -> None:
        self.encoder.resize_token_embeddings(new_num_tokens)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, token_type_ids: torch.Tensor | None = None) -> Dict[str, torch.Tensor]:
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
        )
        cls_repr = outputs.last_hidden_state[:, 0]
        logits = self.classifier(self.dropout(cls_repr)).squeeze(-1)
        return {"logits": logits}
