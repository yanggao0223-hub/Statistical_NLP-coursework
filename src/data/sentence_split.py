from __future__ import annotations

import re
from typing import Dict, List, Optional

# Common abbreviations that should not usually end a sentence.
ABBREVIATIONS = {
    "e.g.", "i.e.", "vs.", "dr.", "mr.", "mrs.", "prof.", "fig.", "ref.",
    "et al.", "st.", "no.", "approx.", "inc.", "jr.", "sr.",
    # Biomedical / units / Latin-ish short forms that appear often in abstracts.
    "i.v.", "i.p.", "s.c.", "p.o.", "vol.", "mg.", "kg.", "mm.", "cm.",
}

try:
    import spacy

    _NLP = spacy.blank("en")
    if "sentencizer" not in _NLP.pipe_names:
        _NLP.add_pipe("sentencizer")
except Exception:  # pragma: no cover - fallback when spacy is unavailable.
    _NLP = None


def _regex_sentence_spans(text: str) -> List[Dict]:
    """
    Lightweight fallback sentence splitter that keeps character offsets.
    Splits mostly on [.?!] followed by whitespace and an uppercase letter.
    """
    spans: List[Dict] = []
    start = 0
    i = 0
    n = len(text)

    while i < n:
        ch = text[i]
        if ch in ".!?":
            prefix = text[max(0, i - 10): i + 1].lower()
            if any(prefix.endswith(abbr) for abbr in ABBREVIATIONS):
                i += 1
                continue

            j = i + 1
            while j < n and text[j].isspace():
                j += 1

            next_char = text[j] if j < n else ""
            if j >= n or next_char.isupper() or next_char.isdigit() or next_char == "(":
                sent_text = text[start:j].strip()
                if sent_text:
                    clean_start = start
                    while clean_start < j and text[clean_start].isspace():
                        clean_start += 1
                    clean_end = j
                    while clean_end > clean_start and text[clean_end - 1].isspace():
                        clean_end -= 1
                    spans.append(
                        {
                            "sentence_id": len(spans),
                            "start": clean_start,
                            "end": clean_end,
                            "text": text[clean_start:clean_end],
                        }
                    )
                start = j
                i = j
                continue
        i += 1

    if start < n:
        clean_start = start
        while clean_start < n and text[clean_start].isspace():
            clean_start += 1
        clean_end = n
        while clean_end > clean_start and text[clean_end - 1].isspace():
            clean_end -= 1
        if clean_start < clean_end:
            spans.append(
                {
                    "sentence_id": len(spans),
                    "start": clean_start,
                    "end": clean_end,
                    "text": text[clean_start:clean_end],
                }
            )

    return spans


def sentence_spans(text: str, backend: str = "auto") -> List[Dict]:
    if backend not in {"auto", "spacy", "regex"}:
        raise ValueError("backend must be one of: auto, spacy, regex")

    if backend in {"auto", "spacy"} and _NLP is not None:
        doc = _NLP(text)
        spans = []
        for sent in doc.sents:
            spans.append(
                {
                    "sentence_id": len(spans),
                    "start": sent.start_char,
                    "end": sent.end_char,
                    "text": sent.text,
                }
            )
        if spans:
            return spans
        if backend == "spacy":
            return []

    return _regex_sentence_spans(text)


def find_sentence_id(char_start: int, char_end: int, spans: List[Dict]) -> Optional[int]:
    for sent in spans:
        if char_start >= sent["start"] and char_end <= sent["end"]:
            return sent["sentence_id"]

    # Fallback: if a mention touches a boundary oddly, attach it to the sentence
    # with the largest overlap.
    best_sentence_id = None
    best_overlap = -1
    for sent in spans:
        overlap = max(0, min(char_end, sent["end"]) - max(char_start, sent["start"]))
        if overlap > best_overlap:
            best_overlap = overlap
            best_sentence_id = sent["sentence_id"]
    return best_sentence_id
