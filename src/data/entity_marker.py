from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

CHEM_START = "[CHEM]"
CHEM_END = "[/CHEM]"
DIS_START = "[DIS]"
DIS_END = "[/DIS]"


def _collect_target_spans(record: Dict) -> List[Tuple[int, int, str, str]]:
    """Return sorted non-overlapping target spans.

    Each tuple is (start, end, open_marker, close_marker).
    We mark *all* mentions of the target chemical and disease entities.
    """
    spans: List[Tuple[int, int, str, str]] = []
    for mention in record.get("chemical_mentions", []):
        spans.append((int(mention["start"]), int(mention["end"]), CHEM_START, CHEM_END))
    for mention in record.get("disease_mentions", []):
        spans.append((int(mention["start"]), int(mention["end"]), DIS_START, DIS_END))
    spans.sort(key=lambda x: (x[0], x[1]))

    deduped: List[Tuple[int, int, str, str]] = []
    for span in spans:
        if deduped and span[:2] == deduped[-1][:2] and span[2:] == deduped[-1][2:]:
            continue
        deduped.append(span)

    cleaned: List[Tuple[int, int, str, str]] = []
    last_end = -1
    for start, end, open_marker, close_marker in deduped:
        if start < last_end:
            # Overlap is not expected in BC5CDR target pairs. We skip later-overlapping spans.
            continue
        cleaned.append((start, end, open_marker, close_marker))
        last_end = end
    return cleaned


def insert_entity_markers(text: str, record: Dict) -> str:
    """Insert target-pair markers into raw document text.

    Example output:
        ... [CHEM] aspirin [/CHEM] ... [DIS] gastric ulcer [/DIS] ...
    """
    spans = _collect_target_spans(record)
    if not spans:
        return text

    output = text
    for start, end, open_marker, close_marker in reversed(spans):
        output = output[:start] + f" {open_marker} " + output[start:end] + f" {close_marker} " + output[end:]
    return " ".join(output.split())


def build_pair_prompt(record: Dict) -> str:
    """Short prompt that explicitly names the target pair."""
    chem = record.get("chemical_text", "")
    dis = record.get("disease_text", "")
    return f"chemical: {chem} disease: {dis}"


def build_model_text(record: Dict) -> Tuple[str, str]:
    """Return (prompt, marked_document) for tokenizer(text, text_pair=...)."""
    prompt = build_pair_prompt(record)
    marked_document = insert_entity_markers(record["document_text"], record)
    return prompt, marked_document
