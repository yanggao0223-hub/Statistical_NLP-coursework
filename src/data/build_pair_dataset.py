from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Dict, Iterable, List, Optional, Tuple

from read_bc5cdr import BC5CDRDocument, Mention, load_bc5cdr_corpus
from sentence_split import find_sentence_id, sentence_spans


def assign_sentence_ids(doc: BC5CDRDocument, backend: str = "auto") -> Tuple[List[Dict], List[Dict]]:
    spans = sentence_spans(doc.text, backend=backend)
    mention_dicts: List[Dict] = []
    for mention in doc.mentions:
        mention_dicts.append(
            {
                "doc_id": mention.doc_id,
                "start": mention.start,
                "end": mention.end,
                "text": mention.text,
                "entity_type": mention.entity_type,
                "raw_concept_id": mention.raw_concept_id,
                "concept_ids": list(mention.concept_ids),
                "sentence_id": find_sentence_id(mention.start, mention.end, spans),
            }
        )
    return spans, mention_dicts


def aggregate_entities(mention_dicts: List[Dict], entity_type: str, skip_unlinked: bool = True) -> Dict[str, Dict]:
    grouped: Dict[str, Dict] = {}
    for mention in mention_dicts:
        if mention["entity_type"] != entity_type:
            continue
        concept_ids = mention["concept_ids"]
        if skip_unlinked and not concept_ids:
            continue
        if not concept_ids:
            # Keep a document-unique placeholder if the caller wants unlinked mentions.
            concept_ids = [f"UNLINKED::{mention['start']}::{mention['end']}"]

        for concept_id in concept_ids:
            if concept_id not in grouped:
                grouped[concept_id] = {
                    "entity_id": concept_id,
                    "entity_type": entity_type,
                    "canonical_name": mention["text"],
                    "surface_forms": [],
                    "mentions": [],
                }
            grouped[concept_id]["surface_forms"].append(mention["text"])
            grouped[concept_id]["mentions"].append(
                {
                    "start": mention["start"],
                    "end": mention["end"],
                    "text": mention["text"],
                    "sentence_id": mention["sentence_id"],
                    "raw_concept_id": mention["raw_concept_id"],
                }
            )

    for entity in grouped.values():
        entity["surface_forms"] = sorted(set(entity["surface_forms"]))
        entity["mentions"] = sorted(entity["mentions"], key=lambda x: (x["start"], x["end"]))
    return grouped


def compute_sentence_distance(chemical_entity: Dict, disease_entity: Dict) -> Optional[int]:
    chem_sent_ids = [m["sentence_id"] for m in chemical_entity["mentions"] if m["sentence_id"] is not None]
    dis_sent_ids = [m["sentence_id"] for m in disease_entity["mentions"] if m["sentence_id"] is not None]
    if not chem_sent_ids or not dis_sent_ids:
        return None
    return min(abs(c - d) for c in chem_sent_ids for d in dis_sent_ids)


def build_pair_records(
    doc: BC5CDRDocument,
    sentence_backend: str = "auto",
    sentence_limit: Optional[int] = None,
    skip_unlinked: bool = True,
) -> List[Dict]:
    sent_spans, mention_dicts = assign_sentence_ids(doc, backend=sentence_backend)
    chemicals = aggregate_entities(mention_dicts, entity_type="Chemical", skip_unlinked=skip_unlinked)
    diseases = aggregate_entities(mention_dicts, entity_type="Disease", skip_unlinked=skip_unlinked)
    gold_pairs = {(rel.chemical_id, rel.disease_id) for rel in doc.relations if rel.relation_type == "CID"}

    records: List[Dict] = []
    for chemical_id, chemical_entity in sorted(chemicals.items()):
        for disease_id, disease_entity in sorted(diseases.items()):
            sentence_distance = compute_sentence_distance(chemical_entity, disease_entity)
            if sentence_limit is not None and sentence_distance is not None and sentence_distance > sentence_limit:
                continue
            is_positive = int((chemical_id, disease_id) in gold_pairs)
            records.append(
                {
                    "doc_id": doc.doc_id,
                    "title": doc.title,
                    "abstract": doc.abstract,
                    "document_text": doc.text,
                    "sentence_spans": sent_spans,
                    "chemical_id": chemical_id,
                    "chemical_text": chemical_entity["canonical_name"],
                    "chemical_surface_forms": chemical_entity["surface_forms"],
                    "disease_id": disease_id,
                    "disease_text": disease_entity["canonical_name"],
                    "disease_surface_forms": disease_entity["surface_forms"],
                    "chemical_mentions": chemical_entity["mentions"],
                    "disease_mentions": disease_entity["mentions"],
                    "sentence_distance": sentence_distance,
                    "is_gold_cid": is_positive,
                    "label_semantics": "P" if is_positive else "U",
                }
            )
    return records


def save_jsonl(records: Iterable[Dict], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def split_statistics(pair_records: List[Dict]) -> Dict:
    docs = defaultdict(list)
    for record in pair_records:
        docs[record["doc_id"]].append(record)

    pair_counts = [len(v) for v in docs.values()]
    pos_pairs = sum(record["is_gold_cid"] for record in pair_records)
    all_pairs = len(pair_records)
    chem_counts = []
    dis_counts = []

    for doc_records in docs.values():
        chem_counts.append(len({r["chemical_id"] for r in doc_records}))
        dis_counts.append(len({r["disease_id"] for r in doc_records}))

    return {
        "num_docs": len(docs),
        "num_pairs": all_pairs,
        "num_positive_pairs": pos_pairs,
        "positive_pair_rate": round(pos_pairs / all_pairs, 6) if all_pairs else 0.0,
        "avg_pairs_per_doc": round(mean(pair_counts), 3) if pair_counts else 0.0,
        "avg_chemicals_per_doc": round(mean(chem_counts), 3) if chem_counts else 0.0,
        "avg_diseases_per_doc": round(mean(dis_counts), 3) if dis_counts else 0.0,
    }


def build_corpus_pair_dataset(
    corpus_root: str | Path,
    output_dir: str | Path,
    sentence_backend: str = "auto",
    sentence_limit: Optional[int] = None,
    skip_unlinked: bool = True,
) -> Dict[str, Dict]:
    corpus = load_bc5cdr_corpus(corpus_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stats_by_split: Dict[str, Dict] = {}
    for split, docs in corpus.items():
        split_records: List[Dict] = []
        for doc in docs:
            split_records.extend(
                build_pair_records(
                    doc,
                    sentence_backend=sentence_backend,
                    sentence_limit=sentence_limit,
                    skip_unlinked=skip_unlinked,
                )
            )
        filename = f"{split}_pairs.jsonl" if sentence_limit is None else f"{split}_pairs_sentle{sentence_limit}.jsonl"
        save_jsonl(split_records, output_dir / filename)
        stats_by_split[split] = split_statistics(split_records)

    stats_path = output_dir / (
        "pair_stats.json" if sentence_limit is None else f"pair_stats_sentle{sentence_limit}.json"
    )
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats_by_split, f, indent=2, ensure_ascii=False)
    return stats_by_split


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build BC5CDR chemical-disease pair datasets.")
    parser.add_argument("--corpus-root", type=str, required=True, help="Directory containing BC5CDR PubTator split files.")
    parser.add_argument("--output-dir", type=str, required=True, help="Where to save pair-level JSONL files.")
    parser.add_argument(
        "--sentence-backend",
        type=str,
        default="auto",
        choices=["auto", "spacy", "regex"],
        help="Sentence splitting backend.",
    )
    parser.add_argument(
        "--sentence-limit",
        type=int,
        default=None,
        help="Optional max sentence distance. Example: 3 keeps only pairs with min sentence distance <= 3.",
    )
    parser.add_argument(
        "--keep-unlinked",
        action="store_true",
        help="Keep mentions with raw concept id -1 as document-unique placeholder entities.",
    )
    args = parser.parse_args()

    stats = build_corpus_pair_dataset(
        corpus_root=args.corpus_root,
        output_dir=args.output_dir,
        sentence_backend=args.sentence_backend,
        sentence_limit=args.sentence_limit,
        skip_unlinked=not args.keep_unlinked,
    )

    print(json.dumps(stats, indent=2, ensure_ascii=False))
