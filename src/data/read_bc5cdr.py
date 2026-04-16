from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


@dataclass
class Mention:
    doc_id: str
    start: int
    end: int
    text: str
    entity_type: str
    raw_concept_id: str
    concept_ids: List[str] = field(default_factory=list)


@dataclass
class Relation:
    doc_id: str
    relation_type: str
    chemical_id: str
    disease_id: str


@dataclass
class BC5CDRDocument:
    doc_id: str
    title: str
    abstract: str
    text: str
    mentions: List[Mention]
    relations: List[Relation]

    def to_dict(self) -> Dict:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "abstract": self.abstract,
            "text": self.text,
            "mentions": [asdict(m) for m in self.mentions],
            "relations": [asdict(r) for r in self.relations],
        }


def split_concept_ids(raw_concept_id: str) -> List[str]:
    """
    Split a raw MeSH concept field into one or more concept ids.

    Examples:
        D009270 -> ["D009270"]
        D014786|D006311 -> ["D014786", "D006311"]
        -1 -> []
    """
    raw_concept_id = raw_concept_id.strip()
    if raw_concept_id == "-1" or not raw_concept_id:
        return []
    return [part.strip() for part in raw_concept_id.split("|") if part.strip()]


def _parse_pubtator_block(block_lines: Sequence[str]) -> BC5CDRDocument:
    title = ""
    abstract = ""
    mentions: List[Mention] = []
    relations: List[Relation] = []
    doc_id: Optional[str] = None

    for raw_line in block_lines:
        line = raw_line.rstrip("\n")
        if not line:
            continue

        if "|t|" in line:
            doc_id, title = line.split("|t|", 1)
            continue

        if "|a|" in line:
            abstract_doc_id, abstract = line.split("|a|", 1)
            if doc_id is None:
                doc_id = abstract_doc_id
            elif abstract_doc_id != doc_id:
                raise ValueError(f"Mismatched doc ids inside block: {doc_id} vs {abstract_doc_id}")
            continue

        parts = line.split("\t")
        if len(parts) == 4 and parts[1] == "CID":
            relation_doc_id, relation_type, chemical_id, disease_id = parts
            if doc_id is None:
                doc_id = relation_doc_id
            elif relation_doc_id != doc_id:
                raise ValueError(f"Mismatched relation doc id: {doc_id} vs {relation_doc_id}")
            relations.append(
                Relation(
                    doc_id=relation_doc_id,
                    relation_type=relation_type,
                    chemical_id=chemical_id,
                    disease_id=disease_id,
                )
            )
            continue

        if len(parts) >= 6:
            mention_doc_id, start, end, text, entity_type, raw_concept_id = parts[:6]
            if doc_id is None:
                doc_id = mention_doc_id
            elif mention_doc_id != doc_id:
                raise ValueError(f"Mismatched mention doc id: {doc_id} vs {mention_doc_id}")
            mentions.append(
                Mention(
                    doc_id=mention_doc_id,
                    start=int(start),
                    end=int(end),
                    text=text,
                    entity_type=entity_type,
                    raw_concept_id=raw_concept_id,
                    concept_ids=split_concept_ids(raw_concept_id),
                )
            )
            continue

        raise ValueError(f"Unexpected PubTator line format: {line}")

    if doc_id is None:
        raise ValueError("Empty PubTator block encountered.")

    full_text = title if not abstract else f"{title} {abstract}"
    return BC5CDRDocument(
        doc_id=doc_id,
        title=title,
        abstract=abstract,
        text=full_text,
        mentions=mentions,
        relations=relations,
    )


def load_pubtator_file(path: str | Path) -> List[BC5CDRDocument]:
    """Load one BC5CDR PubTator split into document objects."""
    path = Path(path)
    documents: List[BC5CDRDocument] = []
    block: List[str] = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip() == "":
                if block:
                    documents.append(_parse_pubtator_block(block))
                    block = []
                continue
            block.append(line)

    if block:
        documents.append(_parse_pubtator_block(block))

    return documents


def default_split_paths(corpus_root: str | Path) -> Dict[str, Path]:
    corpus_root = Path(corpus_root)
    return {
        "train": corpus_root / "CDR_TrainingSet.PubTator.txt",
        "dev": corpus_root / "CDR_DevelopmentSet.PubTator.txt",
        "test": corpus_root / "CDR_TestSet.PubTator.txt",
    }


def load_bc5cdr_corpus(corpus_root: str | Path) -> Dict[str, List[BC5CDRDocument]]:
    split_paths = default_split_paths(corpus_root)
    return {split: load_pubtator_file(path) for split, path in split_paths.items()}


def save_documents_jsonl(documents: Iterable[BC5CDRDocument], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for doc in documents:
            f.write(json.dumps(doc.to_dict(), ensure_ascii=False) + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Read BC5CDR PubTator files and export them as JSONL.")
    parser.add_argument("--corpus-root", type=str, required=True, help="Directory containing the three PubTator split files.")
    parser.add_argument("--output-dir", type=str, required=True, help="Where to save train/dev/test JSONL files.")
    args = parser.parse_args()

    corpus = load_bc5cdr_corpus(args.corpus_root)
    output_dir = Path(args.output_dir)
    for split, docs in corpus.items():
        save_documents_jsonl(docs, output_dir / f"{split}_documents.jsonl")
        print(f"Saved {split}: {len(docs)} documents -> {output_dir / f'{split}_documents.jsonl'}")
